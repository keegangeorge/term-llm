package serve

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/llm"
	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func handoverSource() core.Provider {
	return mockprovider.NewMockProvider("old").AddTextResponse("handover doc")
}

func visibleSwitchTextCount(rows []session.Message, text string) int {
	count := 0
	for _, row := range rows {
		if !row.CompactionTail && row.TextContent == text {
			count++
		}
	}
	return count
}

type switchDeadlineProvider struct{ core.Provider }

func (p switchDeadlineProvider) Stream(context.Context, core.Request) (core.Stream, error) {
	return nil, fmt.Errorf("provider inference budget expired: %w", context.DeadlineExceeded)
}

func TestModelSwitchProviderDeadlineFailsRun(t *testing.T) {
	for _, stage := range []string{"target", "briefing"} {
		t.Run(stage, func(t *testing.T) {
			var rejects int32
			if stage == "briefing" {
				rejects = 1
			}
			f := newSwapFixture(t, rejects, func() core.Provider { return switchDeadlineProvider{mockprovider.NewMockProvider("old")} })
			if stage == "target" {
				f.candidate.provider = switchDeadlineProvider{mockprovider.NewMockProvider("new")}
				f.candidate.engine = engine.NewEngine(f.candidate.provider, nil)
			}
			f.start(t)
			f.waitSettled(t)
			_, markers := storedSwitches(t, f.store, f.sessionID)
			if status := f.run.snapshot()["status"]; status != "failed" || len(markers) != 1 || markers[0].Status != core.ModelSwapFailed {
				t.Fatalf("provider deadline left status=%v, switches=%+v; want failed run and switch", status, markers)
			}
		})
	}
}

type partialSwitchFailureProvider struct{ *stoppableSwapProvider }

func (p partialSwitchFailureProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	if p.calls.Load() < p.rejects {
		return p.stoppableSwapProvider.Stream(ctx, req)
	}
	return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
		if err := send.Send(core.Event{Type: core.EventTextDelta, Text: "partial target answer"}); err != nil {
			return err
		}
		return errors.New("lost connection after output")
	}), nil
}

func TestModelSwitchFailureKeepsPreviousRuntimeAndContext(t *testing.T) {
	for _, tc := range []struct {
		name    string
		rejects int32
	}{
		{"target-refusal", 0},
		{"naive-stream-error", 0},
		{"briefing-generation-error", 1},
		{"handover-retry-refusal", 2},
		{"handover-stream-error", 1},
		{"naive-session-update-error", 0},
		{"handover-session-update-error", 1},
		{"briefing-insert-error", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			helper := handoverSource
			if tc.name == "briefing-generation-error" {
				helper = func() core.Provider {
					return mockprovider.NewMockProvider("old").AddError(errors.New("briefing unavailable"))
				}
			}
			f := newSwapFixture(t, tc.rejects, helper)
			switch tc.name {
			case "target-refusal":
				f.candidate.provider = mockprovider.NewMockProvider("new").AddError(errors.New("403 forbidden"))
			case "naive-stream-error", "handover-stream-error":
				f.candidate.provider = partialSwitchFailureProvider{f.target}
			case "naive-session-update-error", "handover-session-update-error":
				f.target.finish = true
				db := openSwitchTestDB(t, f.store)
				must.NoErr(t, must.ErrOf(db.Exec(`CREATE TRIGGER reject_target_session BEFORE UPDATE OF provider_key ON sessions WHEN NEW.provider_key='new' BEGIN SELECT RAISE(ABORT,'injected model commit failure'); END`)))
			case "briefing-insert-error":
				f.target.finish = true
				db := openSwitchTestDB(t, f.store)
				must.NoErr(t, must.ErrOf(db.Exec(`CREATE TRIGGER reject_briefing BEFORE INSERT ON messages WHEN NEW.role='user' AND NEW.text_content LIKE '%handover doc%' BEGIN SELECT RAISE(ABORT,'injected briefing write failure'); END`)))
			}
			f.candidate.engine = engine.NewEngine(f.candidate.provider, nil)
			f.source.AddTextResponse("response from previous model")
			f.start(t)
			f.waitSettled(t)
			if status := f.run.snapshot()["status"]; status != "failed" {
				t.Fatalf("run status = %v, want failed", status)
			}
			if rt, ok := f.manager.Get(f.sessionID); !ok || rt != f.previous {
				t.Fatal("previous runtime was not retained")
			}
			meta, err := f.store.Get(ctx, f.sessionID)
			must.NoErr(t, err)
			if meta.ProviderKey != "old" || meta.Model != "old-model" || session.HasCompactionBoundary(meta) {
				t.Errorf("failed switch changed provider/model/context: %s/%s boundary=%d", meta.ProviderKey, meta.Model, meta.CompactionSeq)
			}
			rows, markers := storedSwitches(t, f.store, f.sessionID)
			live := recoveredSwitches(f.run)
			if len(markers) != 1 || markers[0].Status != core.ModelSwapFailed || len(live) != 1 || live[0].Status != core.ModelSwapFailed {
				t.Errorf("stored and recovered switches should show failure: stored=%+v recovered=%+v", markers, live)
			}
			if count := visibleSwitchTextCount(rows, "switch and start"); count != 1 {
				t.Errorf("failed switch left %d visible prompts, want 1", count)
			}
			code, response := doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"input":"follow up","client_message_id":"follow-up","previous_response_id":%q}`, f.run.snapshot()["continuation_response_id"]))
			if code != 200 || responseOutputText(t, response) != "response from previous model" {
				t.Fatalf("follow-up = %d %+v", code, response)
			}
			requests := f.source.RecordedRequests()
			if len(requests) != 1 || !requestContainsText(requests[0], "original question") || !requestContainsText(requests[0], "original answer") {
				t.Errorf("previous provider lost its original context: %+v", requests)
			}
		})
	}
}

func TestHandoverKeepsPrefilledAssistantInputOnce(t *testing.T) {
	f := newSwapFixture(t, 1, handoverSource)
	f.target.finish = true
	f.srv.registerResponseID(f.previous, "prior-response", f.sessionID)
	code, response := doResponses(t, f.srv, `{"input":[{"type":"message","role":"user","content":"trigger"},{"type":"message","role":"assistant","content":"prefilled answer"}],"previous_response_id":"prior-response","provider":"new","model":"new-model","model_swap":{"mode":"auto","fallback":"handover"}}`)
	if code != 200 {
		t.Fatalf("handover = %d %+v", code, response)
	}
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 1 || markers[0].Strategy != "handover" || markers[0].Status != core.ModelSwapSucceeded {
		t.Fatalf("switches = %+v, want successful handover", markers)
	}
	if n := len(rows); n < 4 || rows[n-4].TextContent != "trigger" || rows[n-3].TextContent != "prefilled answer" || rows[n-2].Role != core.RoleEvent || visibleSwitchTextCount(rows, "trigger") != 1 || visibleSwitchTextCount(rows, "prefilled answer") != 1 {
		t.Fatalf("entire input should appear once before the marker: %+v", rows)
	}
}

func TestHandoverKeepsTriggerAcrossFollowUps(t *testing.T) {
	for _, name := range []string{"batched-input-with-system-prompt", "fresh-input-after-failed-turn"} {
		t.Run(name, func(t *testing.T) {
			f := newSwapFixture(t, 1, handoverSource)
			f.candidate.systemPrompt = "target system instructions"
			f.target.finish = true
			if name == "fresh-input-after-failed-turn" {
				f.target.MockProvider = mockprovider.NewMockProvider("new").AddError(errors.New("provider refused continuation")).AddTextResponse("healthy follow-up")
			}
			f.start(t)
			f.waitSettled(t)
			if f.run.snapshot()["status"] != "completed" {
				t.Fatal(f.run.snapshot())
			}
			before, markers := storedSwitches(t, f.store, f.sessionID)
			if len(markers) != 1 || markers[0].Status != core.ModelSwapSucceeded || markers[0].Strategy != "handover" || visibleSwitchTextCount(before, "switch and start") != 1 {
				t.Fatalf("invalid handover transcript: switches=%+v rows=%+v", markers, before)
			}
			var followUps []string
			if name == "batched-input-with-system-prompt" {
				followUps = []string{"first follow-up", "second follow-up"}
				code, response := doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"input":[{"type":"message","role":"user","content":"first follow-up","client_message_id":"batch-first"},{"type":"message","role":"user","content":"second follow-up","client_message_id":"batch-second"}],"client_message_id":"batch-second","previous_response_id":%q}`, f.run.snapshot()["continuation_response_id"]))
				if code != 200 || responseOutputText(t, response) != "resumed on target" {
					t.Fatalf("batched follow-up = %d %+v", code, response)
				}
			} else {
				followUps = []string{"fresh follow-up"}
				request := core.Request{SessionID: f.sessionID, Model: "new-model"}
				if _, err := f.candidate.Run(t.Context(), true, false, []core.Message{core.UserText("anonymous input")}, request); err == nil {
					t.Fatal("scripted follow-up failure did not fire")
				}
				must.NoErr(t, must.ErrOf(f.candidate.Run(t.Context(), true, false, []core.Message{core.UserText(followUps[0])}, request)))
			}
			after, markers := storedSwitches(t, f.store, f.sessionID)
			if len(markers) != 1 || visibleSwitchTextCount(after, "switch and start") != 1 {
				t.Fatalf("follow-up rewrote handover opening: switches=%+v rows=%+v", markers, after)
			}
			for _, text := range followUps {
				if n := visibleSwitchTextCount(after, text); n != 1 {
					t.Errorf("follow-up %q appears %d times, want 1", text, n)
				}
			}
		})
	}
}

type leaseExpiringSwitchStore struct {
	*session.SQLiteStore
	db        *sql.DB
	commitErr error
}

func (s *leaseExpiringSwitchStore) UpdateStreamingMessageWithTranscriptRev(ctx context.Context, id string, row *session.Message, final bool) (int64, error) {
	mark, ok := core.ParseModelSwapMarker(row.ToLLMMessage())
	if !ok || mark.Status != core.ModelSwapSucceeded {
		return s.SQLiteStore.UpdateStreamingMessageWithTranscriptRev(ctx, id, row, final)
	}
	fence, ok := session.ResponseRunFenceFromContext(ctx)
	if !ok {
		return 0, errors.New("test: missing response run fence")
	}
	if _, err := s.db.ExecContext(ctx, `UPDATE serve_response_lifecycle SET lease_expires_at=0 WHERE response_id=?`, fence.ResponseID); err != nil {
		return 0, err
	}
	rev, err := s.SQLiteStore.UpdateStreamingMessageWithTranscriptRev(ctx, id, row, final)
	s.commitErr = err
	return rev, err
}

func TestHandoverCommitCannotAdvanceAfterLeaseLoss(t *testing.T) {
	f := newSwapFixture(t, 1, handoverSource)
	f.target.finish = true
	fault := &leaseExpiringSwitchStore{SQLiteStore: f.store, db: openSwitchTestDB(t, f.store)}
	f.srv.store = fault
	f.start(t)
	f.waitSettled(t)
	if !errors.Is(fault.commitErr, session.ErrResponseRunLeaseLost) {
		t.Fatalf("handover commit returned %v, want lease lost", fault.commitErr)
	}
	meta, err := f.store.Get(t.Context(), f.sessionID)
	must.NoErr(t, err)
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if session.HasCompactionBoundary(meta) || meta.Model != "old-model" || len(markers) != 1 || markers[0].Status == core.ModelSwapSucceeded || visibleSwitchTextCount(rows, "switch and start") != 1 {
		t.Fatalf("stale owner changed model or context: model=%q boundary=%d switches=%+v rows=%+v", meta.Model, meta.CompactionSeq, markers, rows)
	}
}

func TestAutomaticCompactionKeepsSwitchOutcomeInArchive(t *testing.T) {
	llm.RegisterConfigLimits([]llm.ConfigModelLimit{{Provider: "new", Model: "new-model", InputLimit: 1000}})
	t.Cleanup(func() { llm.RegisterConfigLimits(nil) })
	f := newSwapFixture(t, 0, handoverSource)
	for _, msg := range []core.Message{core.UserText(strings.Repeat("long old context ", 1200)), core.AssistantText("historical answer")} {
		must.NoErr(t, f.store.AddMessage(t.Context(), f.sessionID, session.NewMessage(f.sessionID, msg, -1)))
	}
	p := &serveRuntimeCompactionProvider{}
	f.candidate.provider, f.candidate.engine, f.candidate.autoCompact = p, engine.NewEngine(p, nil), true
	startSwitchTurn(t, f, []core.Message{core.UserText("switch and start")}, core.Request{Tools: []core.ToolSpec{{Name: "dummy", Schema: map[string]any{"type": "object"}}}}, startResponseRunOptions{uiSession: true})
	f.waitSettled(t)
	meta, err := f.store.Get(t.Context(), f.sessionID)
	must.NoErr(t, err)
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if !session.HasCompactionBoundary(meta) || len(markers) != 1 || markers[0].Status != core.ModelSwapSucceeded || meta.Model != "new-model" {
		t.Fatalf("automatic compaction lost the switch: boundary=%d model=%q markers=%+v", meta.CompactionSeq, meta.Model, markers)
	}
	for _, row := range rows {
		if _, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok && (row.CompactionTail || row.Sequence >= meta.CompactionSeq) {
			t.Fatalf("switch should be visible in the archive, not active context: %+v", row)
		}
	}
}

func TestRepeatedHandoversSurviveManualCompaction(t *testing.T) {
	ctx := t.Context()
	f := newSwapFixture(t, 1, handoverSource)
	f.target.finish = true
	f.start(t)
	f.waitSettled(t)
	before, first := storedSwitches(t, f.store, f.sessionID)
	if len(first) != 1 || first[0].Strategy != "handover" || first[0].Status != core.ModelSwapSucceeded {
		t.Fatalf("first handover: %+v", first)
	}
	target := &stoppableSwapProvider{MockProvider: mockprovider.NewMockProvider("third").AddTextResponse("manual compaction summary"), rejects: 1, finish: true}
	candidate := &serveRuntime{provider: target, providerKey: "third", defaultModel: "third-model", engine: engine.NewEngine(target, nil), store: f.store}
	f.srv.runtimeFactory = func(_ context.Context, r serveRuntimeRequest) (*serveRuntime, error) {
		if r.Provider == "third" {
			return candidate, nil
		}
		helper := mockprovider.NewMockProvider(r.Provider).AddTextResponse("second briefing")
		return &serveRuntime{provider: helper, providerKey: r.Provider, defaultModel: r.Model, engine: engine.NewEngine(helper, nil)}, nil
	}
	input := []core.Message{core.UserText("switch to third")}
	input[0].ClientMessageID = "switch-two"
	exec, err := f.srv.beginResponseModelSwap(ctx, f.sessionID, responseModelSwapPlan{enabled: true, fallbackHandover: true, previousProvider: "new", previousModel: "new-model", requestedProvider: "third", requestedModel: "third-model"}, input)
	must.NoErr(t, err)
	t.Cleanup(exec.markRolledBack)
	f.run, err = f.srv.startResponseRun(candidate, true, false, input, core.Request{SessionID: f.sessionID, Model: "third-model"}, f.sessionID, startResponseRunOptions{uiSession: true, modelSwap: exec})
	must.NoErr(t, err)
	f.waitSettled(t)
	beforeCompaction, err := f.store.Get(ctx, f.sessionID)
	must.NoErr(t, err)
	prep, err := candidate.prepareCompaction(ctx, f.sessionID)
	must.NoErr(t, err)
	defer prep.release()
	must.NoErr(t, must.ErrOf(prep.execute(ctx)))
	meta, err := f.store.Get(ctx, f.sessionID)
	must.NoErr(t, err)
	after, markers := storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 2 || markers[0] != first[0] || markers[1].Status != core.ModelSwapSucceeded || markers[1].Strategy != "handover" || markers[0].BoundaryID == markers[1].BoundaryID || meta.CompactionSeq <= beforeCompaction.CompactionSeq {
		t.Fatalf("manual compaction did not archive both handovers: boundary %d → %d, switches=%+v", beforeCompaction.CompactionSeq, meta.CompactionSeq, markers)
	}
	for i := range before {
		if before[i].ID != after[i].ID || before[i].CompactionTail != after[i].CompactionTail {
			t.Fatalf("first handover row changed: %+v → %+v", before[i], after[i])
		}
	}
	for _, row := range after {
		if row.Role == core.RoleEvent && row.CompactionTail {
			t.Fatalf("manual compaction hid a switch: %+v", row)
		}
	}
}

func TestStoppedHandoverKeepsBriefingContext(t *testing.T) {
	for _, event := range []core.EventType{core.EventTextDelta, core.EventReasoningDelta} {
		t.Run(string(event), func(t *testing.T) {
			f := newSwapFixture(t, 1, handoverSource)
			f.target.first = &core.Event{Type: event, ReasoningKind: core.ReasoningKindSummary, Text: "target started answering"}
			f.start(t)
			wireEvent := "response.output_text.delta"
			if event == core.EventReasoningDelta {
				wireEvent = "response.reasoning.delta"
			}
			waitForResponseRunEvent(t, f.run, wireEvent)
			f.stop(t)
			rows := f.requireKeptTarget(t, "handover")
			meta, err := f.store.Get(t.Context(), f.sessionID)
			must.NoErr(t, err)
			active, err := session.LoadActiveMessages(t.Context(), f.store, meta)
			must.NoErr(t, err)
			if !session.HasCompactionBoundary(meta) || visibleSwitchTextCount(rows, "switch and start") != 1 || len(active) == 0 || !strings.Contains(active[0].TextContent, "handover doc") || sessionMessagesContainText(active, "original question") {
				t.Fatalf("stopped handover retained the wrong context: active=%+v full=%+v", active, rows)
			}
		})
	}
}

type blockedHandoverRetryProvider struct {
	*stoppableSwapProvider
	entered chan struct{}
}

func (p blockedHandoverRetryProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	if p.calls.Load() == 0 {
		return p.stoppableSwapProvider.Stream(ctx, req)
	}
	close(p.entered)
	<-ctx.Done()
	return nil, ctx.Err()
}

func TestHandoverInterruptedBeforeRetryOutputKeepsPreviousContext(t *testing.T) {
	for _, tc := range []struct{ name, outcome string }{{"stop", core.ModelSwapCancelled}, {"host-timeout", core.ModelSwapFailed}} {
		t.Run(tc.name, func(t *testing.T) {
			f := newSwapFixture(t, 1, handoverSource)
			target := blockedHandoverRetryProvider{f.target, make(chan struct{})}
			f.candidate.provider, f.candidate.engine = target, engine.NewEngine(target, nil)
			parent, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			startSwitchTurn(t, f, []core.Message{core.UserText("switch and start")}, core.Request{}, startResponseRunOptions{uiSession: true, parentContext: parent})
			awaitSwitchSignal(t, target.entered, "handover retry")
			if tc.name == "host-timeout" {
				cancel(errResponseRunTimeout)
				f.waitSettled(t)
			} else {
				f.stop(t)
			}
			current, _ := f.manager.Get(f.sessionID)
			meta, err := f.store.Get(t.Context(), f.sessionID)
			must.NoErr(t, err)
			rows, markers := storedSwitches(t, f.store, f.sessionID)
			status := f.run.snapshot()["status"]
			if status != tc.outcome || current != f.previous || meta.Model != "old-model" || session.HasCompactionBoundary(meta) || len(rows) != 4 || len(markers) != 1 || markers[0].Status != tc.outcome || markers[0].Strategy != "handover" {
				t.Fatalf("interrupted handover: status=%v old runtime=%t model=%q boundary=%d rows=%+v switches=%+v", status, current == f.previous, meta.Model, meta.CompactionSeq, rows, markers)
			}
		})
	}
}

// A tab opened while the target prepares its answer sees only the recovery
// snapshot, which must say that this is a handover.
func TestReloadDuringHandoverShowsStrategy(t *testing.T) {
	f := newSwapFixture(t, 1, handoverSource)
	var pending []core.ModelSwapMarker
	target := beforeRetryProvider{f.target, func(ctx context.Context) { pending = recoveredSwitches(responseRunFromContext(ctx)) }}
	f.candidate.provider = target
	f.candidate.engine = engine.NewEngine(target, nil)
	f.target.finish = true
	f.start(t)
	f.waitSettled(t)
	if len(pending) != 1 || pending[0].Status != core.ModelSwapStarted || pending[0].Strategy != "handover" {
		t.Fatalf("switches recovered during handover = %+v, want one pending handover", pending)
	}
}

type beforeRetryProvider struct {
	*stoppableSwapProvider
	onRetry func(context.Context)
}

func (p beforeRetryProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	if p.calls.Load() > 0 {
		p.onRetry(ctx)
	}
	return p.stoppableSwapProvider.Stream(ctx, req)
}
