package serve

import (
	"context"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func storedSwitches(t *testing.T, store session.Store, sessionID string) ([]session.Message, []core.ModelSwapMarker) {
	t.Helper()
	rows, err := store.GetMessages(context.Background(), sessionID, 0, 0)
	must.NoErr(t, err)
	var markers []core.ModelSwapMarker
	for _, row := range rows {
		if marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok {
			markers = append(markers, marker)
		}
	}
	return rows, markers
}

// recoveredSwitches is what a browser that reloads mid-run is shown.
func recoveredSwitches(run *responseRun) []core.ModelSwapMarker {
	run.mu.Lock()
	defer run.mu.Unlock()
	var markers []core.ModelSwapMarker
	for _, msg := range run.recoveryMessages {
		if msg.ModelSwap != nil {
			markers = append(markers, *msg.ModelSwap)
		}
	}
	return markers
}

// Text deltas have their own append path; it must end the "switching" status
// too, or a reload mid-answer shows the switch as still under way.
func TestTextOutputEndsSwitchProgressForReloads(t *testing.T) {
	run := newResponseRun("resp_switch", "session", "", "new-model", 0, func() {})
	must.NoErr(t, run.appendEvent("response.model_swap.progress", map[string]any{"stage": "naive_start"}))
	if len(run.recoveryEvents) != 1 {
		t.Fatalf("recovery events before output = %+v", run.recoveryEvents)
	}
	must.NoErr(t, run.appendTextDeltaSegmentEvent(0, 0, "hello"))
	if len(run.recoveryEvents) != 0 {
		t.Fatalf("recovery events after output = %+v", run.recoveryEvents)
	}
}

// The switch must be in the transcript while the target is still answering, so
// that a reload at any point shows it. It used to be stored only once the whole
// turn had finished.
func TestModelSwitchIsRecordedBeforeTargetAnswers(t *testing.T) {
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	started := make(chan struct{})
	f.candidate.provider = &cancelledSwapProvider{MockProvider: mockprovider.NewMockProvider("new"), started: started}
	f.candidate.engine = engine.NewEngine(f.candidate.provider, nil)
	f.start(t)
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("target was not called")
	}
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 1 || markers[0].Status != "started" || markers[0].FromModel != "old-model" || markers[0].ToModel != "new-model" {
		t.Fatalf("stored switches before any output = %+v", markers)
	}
	if n := len(rows); rows[n-2].TextContent != "switch and start" || rows[n-1].Role != core.RoleEvent {
		t.Fatalf("switch does not follow its trigger: %+v", rows)
	}
	live := recoveredSwitches(f.run)
	if len(live) != 1 || live[0].BoundaryID == "" || live[0].BoundaryID != markers[0].BoundaryID {
		t.Fatalf("recovery switches = %+v, want the stored boundary %q", live, markers[0].BoundaryID)
	}

	f.stop(t)
	_, markers = storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 1 || markers[0].Status != "cancelled" {
		t.Fatalf("switches after stopping before an answer = %+v", markers)
	}
}

func TestModelSwitchOutcomeUpdatesItsRow(t *testing.T) {
	f := startStoppableSwap(t, 0)
	before, _ := storedSwitches(t, f.store, f.sessionID)
	f.stop(t)
	after := f.requireKeptTarget(t, "naive")
	for i := range before {
		if before[i].ID != after[i].ID || before[i].TurnIndex != after[i].TurnIndex {
			t.Fatalf("settling the switch rewrote row %d", i)
		}
	}
	if live := recoveredSwitches(f.run); len(live) != 1 || live[0].Status != "succeeded" {
		t.Fatalf("live switches = %+v, want one that succeeded", live)
	}
}

// A handover retry starts a new context for the target. It used to reset the
// stored transcript, erasing the conversation and every earlier switch.
func TestHandoverKeepsConversationAndEarlierSwitches(t *testing.T) {
	ctx := context.Background()
	f := newSwapFixture(t, 1, func() core.Provider { return mockprovider.NewMockProvider("old").AddTextResponse("handover doc") })
	f.target.finish = true
	earlier := core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: "first-model", ToModel: "old-model", Status: "succeeded"})
	must.NoErr(t, f.store.AddMessage(ctx, f.sessionID, session.NewMessage(f.sessionID, earlier, -1)))
	before, _ := storedSwitches(t, f.store, f.sessionID)
	f.start(t)
	f.waitSettled(t)
	if status := f.run.snapshot()["status"]; status != "completed" {
		t.Fatalf("run status = %v", status)
	}

	rows, markers := storedSwitches(t, f.store, f.sessionID)
	for i := range before {
		if rows[i].ID != before[i].ID {
			t.Fatalf("handover replaced earlier row %d", i)
		}
	}
	if len(markers) != 2 || markers[0].FromModel != "first-model" || markers[1].Strategy != "handover" || markers[1].Status != "succeeded" {
		t.Fatalf("switches = %+v", markers)
	}
	visible := map[string]int{}
	for _, row := range rows {
		if !row.CompactionTail {
			visible[row.TextContent]++
		}
	}
	if visible["switch and start"] != 1 || visible["partial target answer"] != 1 {
		t.Fatalf("trigger and reply must each show once: %v", visible)
	}

	sess, err := f.store.Get(ctx, f.sessionID)
	must.NoErr(t, err)
	active, err := session.LoadActiveMessages(ctx, f.store, sess)
	must.NoErr(t, err)
	var context []string
	for _, row := range active {
		if row.Role != core.RoleEvent {
			context = append(context, row.TextContent)
		}
	}
	if len(context) != 4 || context[2] != "switch and start" || context[3] != "partial target answer" {
		t.Fatalf("target context = %q, want briefing, acknowledgement, trigger and reply only", context)
	}

	// The next turn continues on the handover context and keeps the archive.
	continuation, _ := f.run.snapshot()["continuation_response_id"].(string)
	code, response := doResponsesFirstParty(t, f.srv, `{"input":"follow up","client_message_id":"follow-up","previous_response_id":"`+continuation+`"}`)
	if code != 200 {
		t.Fatalf("follow-up: %d %#v", code, response)
	}
	after, _ := storedSwitches(t, f.store, f.sessionID)
	if len(after) != len(rows)+2 {
		t.Fatalf("follow-up left %d rows, want %d", len(after), len(rows)+2)
	}
}

// A failed handover leaves the previous model with its full context.
func TestFailedHandoverKeepsPreviousContext(t *testing.T) {
	ctx := context.Background()
	f := newSwapFixture(t, 1, func() core.Provider { return mockprovider.NewMockProvider("old").AddTextResponse("handover doc") })
	f.target.rejects = 100
	f.start(t)
	f.waitSettled(t)
	_, markers := storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 1 || markers[0].Status != "failed" {
		t.Fatalf("switches = %+v, want one that failed", markers)
	}
	sess, err := f.store.Get(ctx, f.sessionID)
	must.NoErr(t, err)
	active, err := session.LoadActiveMessages(ctx, f.store, sess)
	must.NoErr(t, err)
	if active[0].TextContent != "original question" {
		t.Fatalf("previous model lost its context: %+v", active)
	}
	if live := recoveredSwitches(f.run); len(live) != 1 || live[0].Status != "failed" {
		t.Fatalf("live switches = %+v, want one that failed", live)
	}
}

func TestEffortOnlyChangeIsRecorded(t *testing.T) {
	ctx := context.Background()
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	f.source.AddTextResponse("answer").AddTextResponse("again")
	run := func(text string) {
		must.NoErr(t, must.ErrOf(f.previous.Run(withResponseEffortChange(ctx, f.sessionID, "high"), true, false, []core.Message{core.UserText(text)}, core.Request{SessionID: f.sessionID, ReasoningEffort: "high"})))
	}
	run("think harder")
	run("unchanged")
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 1 || markers[0].FromModel != "old-model" || markers[0].ToModel != "old-model" || markers[0].ToEffort != "high" || markers[0].Status != "succeeded" {
		t.Fatalf("switches = %+v, want one effort change", markers)
	}
	if rows[2].TextContent != "think harder" || rows[3].Role != core.RoleEvent || rows[4].TextContent != "answer" {
		t.Fatalf("effort change is out of place: %+v", rows)
	}
}
