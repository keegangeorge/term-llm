package serve

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/app/serve/modelswap"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func newRefusalFixture(t *testing.T, target core.Provider) *stoppedSwapFixture {
	t.Helper()
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	f.previous.platform = "web"
	f.source.AddError(&core.RefusalError{Provider: "old", Type: core.RefusalTypePolicy, Code: "invalid_prompt", Explanation: "provider flagged this prompt"})
	f.previous.engine.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{Provider: target, ProviderKey: "new", Model: "new-model"}, nil
	})
	return f
}

func startRefusalTurn(t *testing.T, f *stoppedSwapFixture) {
	t.Helper()
	input := []core.Message{core.UserText("question")}
	input[0].ClientMessageID = "question-1"
	run, err := f.srv.startResponseRun(f.previous, true, false, input, core.Request{SessionID: f.sessionID, Model: "old-model"}, f.sessionID, startResponseRunOptions{uiSession: true})
	must.NoErr(t, err)
	f.run = run
	t.Cleanup(f.srv.responseRuns.Close)
}

func TestRefusalHandoverWebSession(t *testing.T) {
	for _, name := range []string{"answer", "target refuses", "stop before answer", "commit fails"} {
		t.Run(name, func(t *testing.T) {
			mock := mockprovider.NewMockProvider("new display")
			var target core.Provider = mock
			var started chan struct{}
			status := "completed"
			switch name {
			case "stop before answer":
				started = make(chan struct{})
				target = &cancelledSwapProvider{MockProvider: mock, started: started}
				status = "cancelled"
			case "target refuses":
				mock.AddError(&core.RefusalError{Provider: "new", Type: core.RefusalTypeCyber})
				status = "failed"
			case "commit fails":
				status = "failed"
			default:
				mock.AddTextResponse("new answer")
			}
			mock.AddTextResponse("follow-up answer")
			f := newRefusalFixture(t, target)
			if name == "commit fails" {
				db := openSwitchTestDB(t, f.store)
				must.NoErr(t, must.ErrOf(db.ExecContext(t.Context(), `CREATE TRIGGER refuse_switch BEFORE UPDATE OF model ON sessions WHEN NEW.model='new-model' BEGIN SELECT RAISE(ABORT,'write failed'); END`)))
			}
			startRefusalTurn(t, f)
			if started != nil {
				awaitSwitchSignal(t, started, "target request")
				sess, err := f.store.Get(t.Context(), f.sessionID)
				must.NoErr(t, err)
				rows, markers := storedSwitches(t, f.store, f.sessionID)
				if len(markers) != 1 || rows[len(rows)-1].Role != core.RoleEvent || sess.ProviderKey != "new" || runtimeProviderKey(f.previous) != "new" {
					t.Fatalf("switch not stored before target: %+v, session=%s", markers, sess.ProviderKey)
				}
				f.stop(t)
			} else {
				f.waitSettled(t)
			}
			snap := f.run.snapshot()
			if snap["status"] != status {
				t.Fatalf("status %s, want %s: %+v", snap["status"], status, snap)
			}
			_, markers := storedSwitches(t, f.store, f.sessionID)
			sess, err := f.store.Get(t.Context(), f.sessionID)
			must.NoErr(t, err)
			if name == "commit fails" {
				if len(markers) != 0 || len(mock.RecordedRequests()) != 0 || runtimeProviderKey(f.previous) != "old" || sess.ProviderKey != "old" {
					t.Fatalf("failed switch applied: %+v, session=%s", markers, sess.ProviderKey)
				}
				return
			}
			if len(markers) != 1 || markers[0].BoundaryID == "" || markers[0].Refusal == nil || markers[0].Refusal.Message != "provider flagged this prompt" || markers[0].Refusal.Code != "invalid_prompt" {
				t.Fatalf("markers: %+v", markers)
			}
			if live := recoveredSwitches(f.run); !reflect.DeepEqual(markers, live) {
				t.Fatalf("reload mismatch: durable=%+v live=%+v", markers, live)
			}
			if sess.ProviderKey != "new" || sess.Provider != "new display" || sess.Model != "new-model" || snap["provider"] != "new" || snap["model"] != "new-model" {
				t.Fatalf("session=%s/%s/%s; snapshot=%+v", sess.Provider, sess.ProviderKey, sess.Model, snap)
			}
			if name == "stop before answer" {
				return
			}
			result, err := f.previous.Run(t.Context(), true, false, []core.Message{core.UserText("follow-up")}, core.Request{SessionID: f.sessionID})
			must.NoErr(t, err)
			reqs := mock.RecordedRequests()
			if len(reqs) != 2 || reqs[1].Model != "new-model" || !requestContainsText(reqs[1], "question") || result.Text.String() != "follow-up answer" || len(f.source.RecordedRequests()) != 1 {
				t.Fatalf("not sticky: %+v", reqs)
			}
			for _, msg := range reqs[1].Messages {
				if msg.Role == core.RoleEvent {
					t.Fatal("marker sent to target")
				}
			}
		})
	}
}

func TestRefusalHandoverWebReload(t *testing.T) {
	run := newResponseRun("response", "session", "", "old-model", 0, func() {})
	rt := &serveRuntime{providerKey: "old", defaultModel: "old-model"}
	change := engine.RuntimeSwitch{Provider: "new", Model: "new-model", PreviousProvider: "old", PreviousModel: "old-model", Refusal: &core.RefusalError{Type: "policy", Code: "invalid_prompt", Explanation: "flagged"}, BoundaryID: "b"}
	rt.applyHandover(change)
	marker := change.ModelSwapMarker("")
	must.NoErr(t, run.appendEvent("response.model_switch", modelswap.EventPayload(marker)))
	saved, err := snapshotWebRun(run, newResponseRunStreamState("new-model", ""), &core.Continuation{Request: core.Request{Model: "new-model"}}, rt, true, startResponseRunOptions{})
	must.NoErr(t, err)
	raw, err := json.Marshal(saved)
	must.NoErr(t, err)
	var copy webRunContinuation
	must.NoErr(t, json.Unmarshal(raw, &copy))
	resumed := restoreWebRun(&copy, func() {})
	if resumed.snapshot()["provider"] != "new" || resumed.snapshot()["model"] != "new-model" {
		t.Fatal("reload lost provider/model")
	}
	if got := recoveredSwitches(resumed); len(got) != 1 || !reflect.DeepEqual(got[0].Refusal, marker.Refusal) {
		t.Fatalf("recovered: %+v", got)
	}
	entry := resumed.recoveryMessagePayloadLocked(resumed.recoveryMessages[0])
	raw, err = json.Marshal(entry)
	must.NoErr(t, err)
	var payload map[string]any
	must.NoErr(t, json.Unmarshal(raw, &payload))
	if got := modelswap.MarkerFromEvent(payload); !reflect.DeepEqual(got.Refusal, marker.Refusal) {
		t.Fatalf("recovery payload lost reason: %s", raw)
	}
}

func TestRefusalHandoverAfterToolsSplitsDurableUsage(t *testing.T) {
	mock := mockprovider.NewMockProvider("new").AddTurn(mockprovider.MockTurn{Text: "second", Usage: core.Usage{InputTokens: 45}})
	f := newRefusalFixture(t, mock)
	f.source.ResetTurns()
	tool := &serveRuntimeTestTool{}
	f.previous.engine.RegisterTool(tool)
	f.source.AddTurn(mockprovider.MockTurn{Text: "first", ToolCalls: []core.ToolCall{pendingTestCall("call_server", tool.Spec().Name)}, Usage: core.Usage{InputTokens: 23}}).AddError(&core.RefusalError{Provider: "old", Type: "policy"})
	_, err := f.previous.Run(t.Context(), true, false, []core.Message{core.UserText("question")}, core.Request{SessionID: f.sessionID, Model: "old-model", Tools: []core.ToolSpec{tool.Spec()}, MaxTurns: 4})
	must.NoErr(t, err)
	_, markers := storedSwitches(t, f.store, f.sessionID)
	if len(markers) != 1 {
		t.Fatalf("markers=%+v", markers)
	}
	usage, err := f.store.ListModelUsage(t.Context(), f.sessionID)
	must.NoErr(t, err)
	got := map[string]int{}
	for _, entry := range usage {
		got[entry.Model] += entry.InputTokens
	}
	if got["old-model"] != 23 || got["new-model"] != 45 {
		t.Fatalf("usage by model: %+v", got)
	}
}

func TestRefusalAttemptDiscardKeepsCommittedTurn(t *testing.T) {
	rt := serveRuntime{engine: engine.NewEngine(mockprovider.NewMockProvider("test"), nil)}
	var result serveRunResult
	for _, ev := range []core.Event{
		{Type: core.EventTextDelta, Text: "keep", ProviderTurnIndexSet: true},
		{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "x"}},
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 23}},
		{Type: core.EventTextDelta, Text: "abandoned", ProviderTurnIndex: 1, ProviderTurnIndexSet: true},
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 10}},
		{Type: core.EventAttemptDiscard, ProviderTurnIndex: 1, ProviderTurnIndexSet: true},
	} {
		_, err := rt.accumulateRunEvent(t.Context(), nil, ev, &result)
		must.NoErr(t, err)
	}
	if result.Text.String() != "keep" || result.Usage.InputTokens != 23 {
		t.Errorf("text=%s usage=%+v", result.Text.String(), result.Usage)
	}
	run := newResponseRun("id", "session", "", "old", 0, func() {})
	run.recoveryMessages = []responseRunRecoveryMessage{{Role: "assistant", Content: []byte("keep")}, {Role: "tool-group"}, {Role: "reasoning"}, {Role: "assistant", Content: []byte("abandoned"), AssistantSegmentOrdinal: 1}}
	var s serveServer
	must.NoErr(t, s.appendResponseRunEvent(&rt, run, &responseRunStreamState{}, core.Event{Type: core.EventAttemptDiscard, ProviderTurnIndex: 1, ProviderTurnIndexSet: true}))
	if len(run.recoveryMessages) != 2 || run.recoveryMessages[1].Role != "tool-group" {
		t.Errorf("recovery=%+v", run.recoveryMessages)
	}
}

func TestRefusalHandoverInsideExplicitWebSwitch(t *testing.T) {
	for _, status := range []string{"completed", "failed"} {
		t.Run(status, func(t *testing.T) {
			f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
			src := mockprovider.NewMockProvider("new").AddError(&core.RefusalError{Provider: "new", Type: "policy"})
			dst := mockprovider.NewMockProvider("final")
			if status == "completed" {
				dst.AddTextResponse("accepted")
			} else {
				dst.AddError(&core.RefusalError{Provider: "final", Type: "policy"})
			}
			f.candidate.provider, f.candidate.engine = src, engine.NewEngine(src, nil)
			f.candidate.engine.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
				return &engine.RefusalHandoverTarget{Provider: dst, ProviderKey: "final", Model: "final-model"}, nil
			})
			startSwitchTurn(t, f, []core.Message{core.UserText("question")}, core.Request{}, startResponseRunOptions{uiSession: true})
			f.waitSettled(t)
			snap := f.run.snapshot()
			sess, err := f.store.Get(t.Context(), f.sessionID)
			must.NoErr(t, err)
			_, markers := storedSwitches(t, f.store, f.sessionID)
			if snap["status"] != status || sess.ProviderKey != "final" || sess.Model != "final-model" || snap["provider"] != "final" || snap["model"] != "final-model" || len(markers) != 2 || markers[0].ToProvider != "new" || markers[1].ToProvider != "final" || markers[1].Status != core.ModelSwapSucceeded {
				t.Fatalf("status=%v stored=%s/%s snapshot=%v/%v switches=%+v", snap["status"], sess.ProviderKey, sess.Model, snap["provider"], snap["model"], markers)
			}
		})
	}
}

func TestRefusalHandoverBillingPrecedesBufferedSwitchEvent(t *testing.T) {
	rt := &serveRuntime{providerKey: "old", defaultModel: "old-model"}
	rt.startStats("old-model")
	p := &serveRunPersistence{rt: rt}
	change := engine.RuntimeSwitch{TargetProvider: mockprovider.NewMockProvider("new"), Provider: "new", Model: "new-model", PreviousProvider: "old", PreviousModel: "old-model", Refusal: &core.RefusalError{Type: "policy"}, BoundaryID: "b"}
	must.NoErr(t, p.persistRuntimeSwitch(t.Context(), change))
	// The engine may charge its first target turn while the consumer is
	// still draining the preceding turn's events from the stream buffer.
	if model := rt.usageModel(); model != "new-model" {
		t.Fatalf("billed to %q before reading switch", model)
	}
	rt.startStats("another-model")
	if model := rt.usageModel(); model != "another-model" {
		t.Fatalf("next run billed to %q", model)
	}
}

func TestRefusalHandoverPlatformOwnerClosesActiveProvider(t *testing.T) {
	original := &compositionCleanupProvider{name: "old"}
	target := &compositionCleanupProvider{name: "new"}
	// Platform sessions own the engine, but a borrowed turn's runtime
	// (not the owning runtime) receives its switch callback.
	rt := &serveRuntime{provider: original, engine: engine.NewEngine(target, nil)}
	rt.Close()
	if original.cleanups.Load() != 0 || target.cleanups.Load() != 1 {
		t.Fatalf("cleanup old=%d target=%d", original.cleanups.Load(), target.cleanups.Load())
	}
}

func TestRefusalHandoverChangesChildInheritance(t *testing.T) {
	f := newChildRunFixture(t, false)
	rt := f.env.runtime
	orig := rt.spawnRunner.modelPolicyState()
	p := &serveRunPersistence{rt: rt}
	err := p.persistRuntimeSwitch(t.Context(), engine.RuntimeSwitch{TargetProvider: mockprovider.NewMockProvider("target"), Provider: "target", Model: "target-model", PreviousProvider: orig.Provider, PreviousModel: orig.Model, Refusal: &core.RefusalError{Type: "policy"}, BoundaryID: "test"})
	must.NoErr(t, err)
	child := rt.spawnRunner.modelPolicyState()
	if child.Model != rt.selection().Model || child.Provider != rt.selection().Key {
		t.Errorf("active=%s:%s, inherited identity=%s:%s", rt.selection().Key, rt.selection().Model, child.Provider, child.Model)
	}
}

type gatedRefusalTarget struct {
	*mockprovider.MockProvider
	started chan struct{}
	release chan struct{}
}

func (p *gatedRefusalTarget) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	if len(p.RecordedRequests()) == 0 {
		close(p.started)
		select {
		case <-p.release:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return p.MockProvider.Stream(ctx, req)
}

func TestRefusalHandoverRejectsStaleEffortBeforeEventDelivery(t *testing.T) {
	tool := &serveRuntimeTestTool{}
	target := &gatedRefusalTarget{MockProvider: mockprovider.NewMockProvider("new").AddTurn(mockprovider.MockTurn{ToolCalls: []core.ToolCall{pendingTestCall("c1", tool.Spec().Name)}}).AddTextResponse("ok"), started: make(chan struct{}), release: make(chan struct{})}
	f := newRefusalFixture(t, target)
	rt := f.previous
	rt.engine.RegisterTool(tool)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	queued := false
	_, err := rt.RunWithEvents(ctx, true, false, []core.Message{core.UserText("read")}, core.Request{SessionID: f.sessionID, Model: "old-model", Tools: []core.ToolSpec{tool.Spec()}, MaxTurns: 4}, func(ev core.Event) error {
		if ev.Type == core.EventModelSwitch && ev.Refusal != nil {
			select {
			case <-target.started:
			case <-ctx.Done():
				return ctx.Err()
			}
			if err := rt.QueueActiveRunRuntimeSwitch("old-model", "high"); err == nil {
				queued = true
			}
			close(target.release)
		}
		return nil
	})
	must.NoErr(t, err)
	calls := target.RecordedRequests()
	if len(calls) != 2 {
		t.Fatalf("target requests = %d", len(calls))
	}
	if queued || calls[1].Model != "new-model" {
		t.Errorf("accepted stale effort=%v; target requests used %s, then %s", queued, calls[0].Model, calls[1].Model)
	}
}

func TestRefusalHandoverCommitsStagedSwitchBeforeDispatch(t *testing.T) {
	for _, failure := range []string{"success", "model write", "briefing insert"} {
		t.Run(failure, func(t *testing.T) {
			f := newSwapFixture(t, 1, handoverSource)
			f.target.first = &core.Event{Type: core.EventError, Err: &core.RefusalError{Provider: "new", Type: core.RefusalTypePolicy}}
			target := &cancelledSwapProvider{MockProvider: mockprovider.NewMockProvider("final"), started: make(chan struct{})}
			f.candidate.engine.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
				return &engine.RefusalHandoverTarget{Provider: target, ProviderKey: "final", Model: "final-model"}, nil
			})
			if failure != "success" {
				db := openSwitchTestDB(t, f.store)
				condition := `UPDATE OF model ON sessions WHEN NEW.model='final-model'`
				if failure == "briefing insert" {
					condition = `INSERT ON messages WHEN NEW.role='user' AND NEW.text_content LIKE '%handover doc%'`
				}
				must.NoErr(t, must.ErrOf(db.ExecContext(t.Context(), `CREATE TRIGGER fail_switch BEFORE `+condition+` BEGIN SELECT RAISE(ABORT,'injected failure'); END`)))
			}
			f.start(t)
			select {
			case <-target.started:
				if failure != "success" {
					f.stop(t)
					t.Fatal("dispatched despite failed switch transaction")
				}
			case <-f.run.settled:
				if failure == "success" {
					t.Fatalf("target not reached: %v", f.run.snapshot()["status"])
				}
			case <-time.After(5 * time.Second):
				t.Fatal("timed out waiting for dispatch or rollback")
			}
			check := func() {
				t.Helper()
				sess, err := f.store.Get(t.Context(), f.sessionID)
				must.NoErr(t, err)
				rows, markers := storedSwitches(t, f.store, f.sessionID)
				briefings := 0
				for _, row := range rows {
					if row.Role == core.RoleUser && strings.Contains(row.TextContent, "handover doc") {
						briefings++
					}
				}
				if failure != "success" {
					if sess.Model != "old-model" || session.HasCompactionBoundary(sess) || briefings != 0 || len(markers) != 1 || markers[0].Status != core.ModelSwapFailed {
						t.Errorf("rollback: model=%s briefings=%d markers=%+v", sess.Model, briefings, markers)
					}
					return
				}
				if sess.ProviderKey != "final" || sess.Model != "final-model" || !session.HasCompactionBoundary(sess) || briefings != 1 || len(markers) != 2 || markers[0].Strategy != "handover" || markers[0].Status != core.ModelSwapSucceeded || markers[1].Status != core.ModelSwapSucceeded || markers[1].Refusal == nil {
					t.Errorf("handover: provider/model=%s/%s briefings=%d markers=%+v", sess.ProviderKey, sess.Model, briefings, markers)
				}
			}
			check()
			if failure == "success" {
				f.stop(t)
				check()
			}
		})
	}
}
