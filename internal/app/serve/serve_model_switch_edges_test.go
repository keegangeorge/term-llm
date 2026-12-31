package serve

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/app/serve/livecontrol"
	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/live"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
	"github.com/term-llm/term-llm/internal/testutil/webtest"
)

func startSwitchTurn(t *testing.T, f *stoppedSwapFixture, input []core.Message, req core.Request, options startResponseRunOptions) {
	t.Helper()
	exec, err := f.srv.beginResponseModelSwap(t.Context(), f.sessionID, responseModelSwapPlan{
		enabled: true, fallbackHandover: true, previousProvider: "old", previousModel: "old-model",
		requestedProvider: "new", requestedModel: "new-model", requestedEffort: req.ReasoningEffort,
	}, input)
	must.NoErr(t, err)
	t.Cleanup(exec.markRolledBack)
	req.SessionID, req.Model = f.sessionID, "new-model"
	options.modelSwap = exec
	f.run, err = f.srv.startResponseRun(f.candidate, true, false, input, req, f.sessionID, options)
	must.NoErr(t, err)
	t.Cleanup(f.srv.responseRuns.Close)
}

func awaitSwitchSignal[T any](t *testing.T, ready <-chan T, description string) T {
	t.Helper()
	select {
	case value := <-ready:
		return value
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", description)
		var zero T
		return zero
	}
}

func openSwitchTestDB(t *testing.T, store *session.SQLiteStore) *sql.DB {
	t.Helper()
	path, err := session.SessionInputStoreIdentity(store)
	must.NoErr(t, err)
	db, err := sql.Open("sqlite", path)
	must.NoErr(t, err)
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestNaiveModelSwitchOrdersToolCallsAndResumesOnTarget(t *testing.T) {
	for _, name := range []string{"multimodal-input", "client-tool-result"} {
		t.Run(name, func(t *testing.T) {
			f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
			tool := &serveRuntimeTestTool{}
			tools := engine.NewToolRegistry()
			tools.Register(tool)
			target := mockprovider.NewMockProvider("new").
				AddTurn(mockprovider.MockTurn{ToolCalls: []core.ToolCall{pendingTestCall("call_server", tool.Spec().Name)}}).
				AddTurn(mockprovider.MockTurn{ToolCalls: []core.ToolCall{pendingTestCall("call_client", "webmcp__ping")}}).
				AddTextResponse("resumed on target")
			f.candidate.provider, f.candidate.engine = target, engine.NewEngine(target, tools)
			inputs := []core.Message{core.UserText("first input"), core.UserText("second input")}
			inputs[1].Parts = append(inputs[1].Parts, core.Part{Type: core.PartImage, ImagePath: "data:image/png;base64,AAAA"})
			inputs[0].ClientMessageID, inputs[1].ClientMessageID = "first-input", "second-input"
			wantRoles := []core.Role{core.RoleUser, core.RoleUser, core.RoleEvent, core.RoleAssistant, core.RoleTool, core.RoleAssistant}
			if name == "client-tool-result" {
				pending := pendingTestCall("call_old", "webmcp__ping")
				msg := core.Message{Role: core.RoleAssistant, Parts: []core.Part{{Type: core.PartToolCall, ToolCall: &pending}}}
				must.NoErr(t, f.store.AddMessage(t.Context(), f.sessionID, session.NewMessage(f.sessionID, msg, -1)))
				inputs = []core.Message{core.ToolResultMessage("call_old", "webmcp__ping", "browser result", nil)}
				wantRoles[0], wantRoles[1] = core.RoleAssistant, core.RoleTool
			}
			startSwitchTurn(t, f, inputs, core.Request{
				Tools:      []core.ToolSpec{tool.Spec(), {Name: "webmcp__ping", Schema: map[string]any{"type": "object"}}},
				ToolChoice: core.ToolChoice{Mode: core.ToolChoiceAuto}, MaxTurns: 6,
			}, startResponseRunOptions{uiSession: true})
			f.waitSettled(t)
			snapshot := f.run.snapshot()
			if snapshot["status"] != "completed" || len(f.run.pendingClientCalls) != 1 || f.run.pendingClientCalls[0]["call_id"] != "call_client" {
				t.Fatalf("run did not complete with a browser call: %v", snapshot)
			}
			rows, markers := storedSwitches(t, f.store, f.sessionID)
			if len(markers) != 1 || markers[0].Status != core.ModelSwapSucceeded || markers[0].Strategy != "naive" {
				t.Fatalf("switches = %+v, want one successful naive switch", markers)
			}
			if len(rows) != 2+len(wantRoles) {
				t.Fatalf("unexpected transcript: %+v", rows)
			}
			for i, role := range wantRoles {
				if rows[i+2].Role != role {
					t.Fatalf("row %d role = %s, want %s", i+2, rows[i+2].Role, role)
				}
			}
			requests := target.RecordedRequests()
			if len(requests) != 2 {
				t.Fatalf("target requests = %d, want 2", len(requests))
			}
			for _, req := range requests {
				for _, msg := range req.Messages {
					if msg.Role == core.RoleEvent {
						t.Fatal("transcript marker reached the target provider")
					}
				}
			}
			cursor, _ := snapshot["continuation_response_id"].(string)
			if want := durableResponseIDForMessageID(rows[len(rows)-1].ID); cursor != want {
				t.Fatalf("continuation cursor = %q, want browser call cursor %q", cursor, want)
			}
			code, response := doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"previous_response_id":%q,"client_message_id":"browser-output","input":[{"type":"function_call_output","call_id":"call_client","output":"browser done"}]}`, cursor))
			if code != http.StatusOK || responseOutputText(t, response) != "resumed on target" {
				t.Fatalf("continuation = %d %+v", code, response)
			}
		})
	}
}

func TestModelSwitchAfterBrowserToolResult(t *testing.T) {
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	f.source.AddTurn(mockprovider.MockTurn{ToolCalls: []core.ToolCall{pendingTestCall("call_old", "webmcp__ping")}})
	target := mockprovider.NewMockProvider("new").AddTextResponse("new reply")
	f.candidate.provider, f.candidate.engine = target, engine.NewEngine(target, nil)
	const tools = `"tools":[{"type":"function","name":"webmcp__ping","parameters":{"type":"object"}}]`
	cursor := f.srv.latestDurableResponseIDForSession(t.Context(), f.sessionID)
	code, response := doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"previous_response_id":%q,"input":"call a tool","client_message_id":"first-tool",%s}`, cursor, tools))
	if code != http.StatusOK {
		t.Fatalf("tool request = %d %+v", code, response)
	}
	code, response = doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"previous_response_id":%q,"input":[{"type":"function_call_output","call_id":"call_old","output":"browser done"}],"client_message_id":"browser-output","provider":"new","model":"new-model","model_swap":{"mode":"auto"},%s}`, response["id"], tools))
	if code != http.StatusOK || responseOutputText(t, response) != "new reply" {
		t.Fatalf("switch continuation = %d %+v", code, response)
	}
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if n := len(rows); n < 3 || len(markers) != 1 || markers[0].Status != core.ModelSwapSucceeded || rows[n-3].Role != core.RoleTool || rows[n-2].Role != core.RoleEvent || rows[n-1].Role != core.RoleAssistant {
		t.Fatalf("want result, switch, reply in that order; rows=%+v", rows)
	}
	requests := target.RecordedRequests()
	if len(requests) != 1 {
		t.Fatalf("target requests = %d, want 1", len(requests))
	}
	for _, msg := range requests[0].Messages {
		for _, part := range msg.Parts {
			if result := part.ToolResult; result != nil && result.ID == "call_old" && result.Name == "webmcp__ping" && result.Content == "browser done" {
				return
			}
		}
	}
	t.Fatal("the target request lost the browser tool result")
}

func TestAbandonedModelSwitchRetryFollowsMarker(t *testing.T) {
	for _, outcome := range []string{core.ModelSwapCancelled, core.ModelSwapFailed} {
		t.Run(outcome, func(t *testing.T) {
			f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
			f.source.AddTextResponse("retry on old model")
			started := make(chan struct{})
			if outcome == core.ModelSwapCancelled {
				f.candidate.provider = &cancelledSwapProvider{MockProvider: mockprovider.NewMockProvider("new"), started: started}
			} else {
				f.candidate.provider = mockprovider.NewMockProvider("new").AddError(errors.New("403 forbidden"))
			}
			f.candidate.engine = engine.NewEngine(f.candidate.provider, nil)
			f.start(t)
			if outcome == core.ModelSwapCancelled {
				awaitSwitchSignal(t, started, "target call")
				f.stop(t)
			} else {
				f.waitSettled(t)
			}
			cursor := f.run.snapshot()["continuation_response_id"]
			code, response := doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"input":"switch and start","client_message_id":"stopped-question","previous_response_id":%q}`, cursor))
			if code != http.StatusOK || responseOutputText(t, response) != "retry on old model" {
				t.Fatalf("same-ID retry = %d %+v", code, response)
			}
			rows, markers := storedSwitches(t, f.store, f.sessionID)
			if len(markers) != 1 || markers[0].Status != outcome {
				t.Fatalf("switches after retry = %+v, want one %s switch", markers, outcome)
			}
			var order []string
			for _, row := range rows {
				if row.Role == core.RoleEvent {
					order = append(order, "marker")
				}
				if row.ClientMessageID == "stopped-question" {
					order = append(order, "prompt")
				}
			}
			if !slices.Equal(order, []string{"marker", "prompt"}) {
				t.Fatalf("relative order = %v, want abandoned switch then one retried prompt", order)
			}
		})
	}
}

type blockedSwitchMarkerStore struct {
	*session.SQLiteStore
	entered chan struct{}
}

func (s blockedSwitchMarkerStore) AddMessageWithTranscriptRev(ctx context.Context, id string, row *session.Message) (int64, error) {
	if mark, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok && mark.Status == core.ModelSwapStarted {
		close(s.entered)
		<-ctx.Done()
		return 0, ctx.Err()
	}
	return s.SQLiteStore.AddMessageWithTranscriptRev(ctx, id, row)
}

func TestStoppingDuringSwitchMarkerAppendDoesNotCallTarget(t *testing.T) {
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	blocked := blockedSwitchMarkerStore{f.store, make(chan struct{})}
	f.candidate.store = blocked
	f.start(t)
	awaitSwitchSignal(t, blocked.entered, "marker append")
	f.stop(t)
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if status := f.run.snapshot()["status"]; status != "cancelled" || f.target.calls.Load() != 0 || len(markers) != 1 || markers[0].Status != core.ModelSwapCancelled || !sessionMessagesContainText(rows, "switch and start") {
		t.Fatalf("Stop during append: status=%v, target calls=%d, markers=%+v, rows=%+v", status, f.target.calls.Load(), markers, rows)
	}
}

func TestModelSwitchCountsDistinctDurableOutputs(t *testing.T) {
	f := startStoppableSwap(t, 0)
	f.stop(t)
	rows := f.requireKeptTarget(t, "naive")
	var count int
	for _, row := range rows {
		if row.ResponseID == f.run.id && (row.Role == core.RoleAssistant || row.Role == core.RoleEvent) {
			count++
		}
	}
	if got := f.run.snapshot()["durable_output_count"]; count != 2 || got != count {
		t.Fatalf("snapshot count=%v, stored response-owned outputs=%d, want one marker and one assistant row", got, count)
	}
}

func TestModelSwitchOutcomeSurvivesReplayBufferEviction(t *testing.T) {
	run := newResponseRun("response", "session", "", "old-model", 0, func() {})
	run.maxRetainedEvents = 2
	appendEvent := func(event string, data map[string]any) { must.NoErr(t, run.appendEvent(event, data)) }
	marker := func(status string) map[string]any {
		return map[string]any{"boundary_id": "switch-boundary", "from_model": "old-model", "to_model": "new-model", "swap_status": status}
	}
	appendEvent("response.model_swap.progress", map[string]any{"stage": "naive_start"})
	appendEvent("response.model_switch", marker(core.ModelSwapStarted))
	must.NoErr(t, run.appendTextDeltaSegmentEvent(0, 0, "discarded"))
	appendEvent("response.attempt.discard", nil)
	must.NoErr(t, run.appendTextDeltaSegmentEvent(0, 0, "kept"))
	appendEvent("response.model_switch", marker(core.ModelSwapSucceeded))
	if !run.subscribe(2).snapshotRequired {
		t.Fatal("evicted switch cursor should require a snapshot")
	}
	resumed := run.subscribe(5)
	if resumed.ch != nil {
		defer run.unsubscribe(resumed.ch)
	}
	if len(resumed.replay) != 1 || resumed.replay[0].Event != "response.model_switch" || resumed.replay[0].Sequence != 6 {
		t.Fatalf("outcome replay = %+v", resumed.replay)
	}
	if markers := recoveredSwitches(run); len(markers) != 1 || markers[0].Status != core.ModelSwapSucceeded {
		t.Fatalf("recovered switches = %+v", markers)
	}
	if len(run.recoveryMessages) != 2 || string(run.recoveryMessages[1].Content) != "kept" || run.snapshot()["model"] != "new-model" {
		t.Fatalf("recovery kept discarded output or lost target identity: %+v", run.snapshot())
	}
}

func TestCompatibilityEndpointsKeepModelSwitchMarkers(t *testing.T) {
	for _, tc := range []struct{ name, path string }{{"chat-completions", "/v1/chat/completions"}, {"messages-history-replacement", "/v1/messages"}} {
		t.Run(tc.name, func(t *testing.T) {
			store := sessiontest.New(t)
			p := mockprovider.NewMockProvider("mock").AddTextResponse("one").AddTextResponse("two")
			mgr := newServeSessionManager(time.Minute, 100, func(context.Context) (*serveRuntime, error) {
				return &serveRuntime{provider: p, providerKey: "mock", engine: engine.NewEngine(p, nil), defaultModel: "first", store: store}, nil
			})
			t.Cleanup(mgr.Close)
			srv := &serveServer{cfgRef: &config.Config{DefaultProvider: "mock"}, sessionMgr: mgr, store: store}
			handler := srv.handleChatCompletions
			if tc.name == "messages-history-replacement" {
				handler = srv.handleAnthropicMessages
			}
			id := session.NewID()
			send := func(body string) {
				req := webtest.JSON(http.MethodPost, tc.path, body)
				req.Header.Set(requestSessionIDHeader, id)
				webtest.Status(t, webtest.Serve(handler, req), http.StatusOK)
			}
			send(`{"model":"first","max_tokens":1024,"messages":[{"role":"user","content":"hi"}]}`)
			from, to := "first", "second"
			if tc.name == "messages-history-replacement" {
				from, to = "earlier", "first"
				msg := core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: from, ToModel: to, Status: core.ModelSwapSucceeded, BoundaryID: "earlier-switch"})
				must.NoErr(t, store.AddMessage(t.Context(), id, session.NewMessage(id, msg, -1)))
				send(`{"model":"first","max_tokens":1024,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"one"},{"role":"user","content":"next"}]}`)
			} else {
				send(`{"model":"second","messages":[{"role":"user","content":"next"}]}`)
			}
			requests := p.RecordedRequests()
			meta, err := store.Get(t.Context(), id)
			must.NoErr(t, err)
			_, markers := storedSwitches(t, store, id)
			if len(requests) != 2 || requests[0].Model != "first" || requests[1].Model != to || meta.Model != to || len(markers) != 1 || markers[0].FromModel != from || markers[0].ToModel != to || markers[0].Status != core.ModelSwapSucceeded {
				t.Fatalf("provider requests=%+v, stored model=%q, switches=%+v; want one %s → %s switch", requests, meta.Model, markers, from, to)
			}
		})
	}
}

func TestEditAndResendKeepsAppliedModelSwitch(t *testing.T) {
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	f.target.finish = true
	f.start(t)
	f.waitSettled(t)
	_, before := storedSwitches(t, f.store, f.sessionID)
	if f.run.snapshot()["status"] != "completed" || len(before) != 1 || before[0].Status != core.ModelSwapSucceeded {
		t.Fatalf("switch did not complete: %v; switches=%+v", f.run.snapshot(), before)
	}
	state, err := f.store.TranscriptMutationState(t.Context(), f.sessionID)
	must.NoErr(t, err)
	webtest.Status(t, requestServeUndoRedo(t, f.srv, f.sessionID, "undo", state), http.StatusOK)
	cursor := f.srv.latestDurableResponseIDForSession(t.Context(), f.sessionID)
	code, body := doResponsesFirstParty(t, f.srv, fmt.Sprintf(`{"input":"edited question","client_message_id":"edited-input","previous_response_id":%q}`, cursor), f.sessionID)
	if code != http.StatusOK || body["model"] != "new-model" {
		t.Fatalf("resend on switched model = %d %+v", code, body)
	}
	meta, err := f.store.Get(t.Context(), f.sessionID)
	must.NoErr(t, err)
	rows, after := storedSwitches(t, f.store, f.sessionID)
	if meta.Model != "new-model" || !slices.Equal(before, after) || sessionMessagesContainText(rows, "switch and start") || !sessionMessagesContainText(rows, "edited question") {
		t.Fatalf("resend changed applied switch or kept the old prompt: model=%q switches=%+v rows=%+v", meta.Model, after, rows)
	}
}

func TestDifferentPromptKeepsFailedSwitchInput(t *testing.T) {
	for _, name := range []string{"recorded-switch", "legacy-boundaryless-marker"} {
		t.Run(name, func(t *testing.T) {
			f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
			const prompt = "anonymous switch prompt"
			if name == "legacy-boundaryless-marker" {
				marker := core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: "old-model", ToModel: "new-model", Status: core.ModelSwapFailed})
				for _, msg := range []core.Message{core.UserText(prompt), marker} {
					must.NoErr(t, f.store.AddMessage(t.Context(), f.sessionID, session.NewMessage(f.sessionID, msg, -1)))
				}
			} else {
				f.candidate.provider = mockprovider.NewMockProvider("new").AddError(errors.New("403 forbidden"))
				f.candidate.engine = engine.NewEngine(f.candidate.provider, nil)
				startSwitchTurn(t, f, []core.Message{core.UserText(prompt)}, core.Request{}, startResponseRunOptions{})
				f.waitSettled(t)
			}
			before, markers := storedSwitches(t, f.store, f.sessionID)
			if !sessionMessagesContainText(before, prompt) || len(markers) != 1 || markers[0].Status != core.ModelSwapFailed {
				t.Fatalf("missing failed switch fixture: rows=%+v switches=%+v", before, markers)
			}
			f.source.AddTextResponse("reply after failure")
			must.NoErr(t, must.ErrOf(f.previous.Run(t.Context(), true, false, []core.Message{core.UserText("different question")}, core.Request{SessionID: f.sessionID})))
			after, got := storedSwitches(t, f.store, f.sessionID)
			if !sessionMessagesContainText(after, prompt) || !slices.Equal(markers, got) {
				t.Fatalf("later turn erased the failed switch or its admitted input: rows=%+v switches=%+v", after, got)
			}
		})
	}
}

func TestEffortSwitchRecoversCanonicalLegacyModel(t *testing.T) {
	for _, effort := range []struct{ name, value string }{{"explicit", "high"}, {"provider-default", ""}} {
		t.Run(effort.name, func(t *testing.T) {
			ctx := t.Context()
			f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
			sess, err := f.store.Get(ctx, f.sessionID)
			must.NoErr(t, err)
			sess.Provider, sess.ProviderKey, sess.Model = "openai", "openai", "gpt-5.5-medium"
			must.NoErr(t, f.store.Update(ctx, sess))
			f.previous.providerKey, f.previous.defaultModel = "openai", "gpt-5.5"
			request := responsesCreateRequest{Provider: "openai", Model: "gpt-5.5", ReasoningEffort: effort.value, ModelSwap: &responsesModelSwapRequest{Mode: "auto"}}
			plan := f.srv.prepareResponseRuntimePlan(ctx, &request, sess.ID, false)
			if !plan.effortOnlyChange || plan.persisted.effort != "medium" || request.ReasoningEffort != effort.value {
				t.Fatalf("legacy effort was not recognized: plan=%+v request=%+v", plan, request)
			}
			started := make(chan struct{})
			f.previous.provider = &cancelledSwapProvider{MockProvider: f.source, started: started}
			f.previous.engine = engine.NewEngine(f.previous.provider, nil)
			f.run, err = f.srv.startResponseRun(f.previous, true, false, []core.Message{core.UserText("new effort")}, core.Request{SessionID: sess.ID, Model: request.Model, ReasoningEffort: request.ReasoningEffort}, sess.ID, startResponseRunOptions{uiSession: true, effortChange: &responseEffortChange{sessionID: sess.ID, effort: request.ReasoningEffort}})
			must.NoErr(t, err)
			t.Cleanup(f.srv.responseRuns.Close)
			awaitSwitchSignal(t, started, "provider call")
			_, markers := storedSwitches(t, f.store, sess.ID)
			persisted := f.srv.persistedRuntimeSettings(ctx, sess.ID, "openai")
			model := f.run.snapshot()["model"]
			f.stop(t)
			if model != "gpt-5.5" || persisted.model != "gpt-5.5" || persisted.effort != effort.value || len(markers) != 1 || markers[0].FromModel != "gpt-5.5" || markers[0].ToModel != "gpt-5.5" || markers[0].FromEffort != "medium" || markers[0].ToEffort != effort.value {
				t.Fatalf("recovery model=%q stored settings=%+v markers=%+v; want canonical model and effort medium → %q", model, persisted, markers, effort.value)
			}
		})
	}
}

func TestModelSwitchRetainsEffortChangeBetweenToolRounds(t *testing.T) {
	for _, stage := range []string{"during-first-call", "after-tool-round"} {
		t.Run(stage, func(t *testing.T) { testEffortChangeBetweenToolRounds(t, stage == "during-first-call") })
	}
}

func testEffortChangeBetweenToolRounds(t *testing.T, duringFirstCall bool) {
	t.Helper()
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	tool := &serveRuntimeTestTool{}
	tools := engine.NewToolRegistry()
	tools.Register(tool)
	target := mockprovider.NewMockProvider("new").AddToolCall("tool-1", tool.Spec().Name, nil).AddTextResponse("high effort answer")
	gate := newGatedFirstTurnProvider(target)
	f.candidate.provider, f.candidate.engine = gate, engine.NewEngine(gate, tools)
	queue := func() error { return f.candidate.QueueActiveRunRuntimeSwitch("new-model", "high") }
	if !duringFirstCall {
		close(gate.release)
		queued := false
		f.candidate.turnCompletedCB = func(context.Context, int, []core.Message, core.TurnMetrics) error {
			if queued {
				return nil
			}
			queued = true
			return queue()
		}
	}
	startSwitchTurn(t, f, []core.Message{core.UserText("switch model and use tool")}, core.Request{ReasoningEffort: "medium", Tools: []core.ToolSpec{tool.Spec()}, MaxTurns: 3}, startResponseRunOptions{uiSession: true})
	if duringFirstCall {
		awaitSwitchSignal(t, gate.entered, "first target call")
		err := queue()
		close(gate.release)
		must.NoErr(t, err)
	}
	f.waitSettled(t)
	requests := target.RecordedRequests()
	if len(requests) != 2 || requests[0].ReasoningEffort != "medium" || requests[1].ReasoningEffort != "high" {
		t.Fatalf("target requests = %+v, want medium then high effort", requests)
	}
	rows, markers := storedSwitches(t, f.store, f.sessionID)
	if len(rows) != 8 || rows[3].Role != core.RoleEvent || rows[5].Role != core.RoleTool || rows[6].Role != core.RoleEvent || rows[7].TextContent != "high effort answer" {
		t.Fatalf("switches not ordered around tool round: %+v", rows)
	}
	live := recoveredSwitches(f.run)
	if len(markers) != 2 || len(live) != 2 || markers[0].BoundaryID == "" || markers[0].BoundaryID == markers[1].BoundaryID || markers[0].BoundaryID != live[0].BoundaryID || markers[1].BoundaryID != live[1].BoundaryID || markers[0].ToEffort != "medium" || markers[1].FromEffort != "medium" || markers[1].ToEffort != "high" {
		t.Fatalf("stored switches=%+v, recovered switches=%+v", markers, live)
	}
	sess, err := f.store.Get(t.Context(), f.sessionID)
	must.NoErr(t, err)
	if snap := f.run.snapshot(); sess.ReasoningEffort != "high" || snap["reasoning_effort"] != "high" {
		t.Fatalf("completed switch lost effort: durable=%q, recovery=%v", sess.ReasoningEffort, snap["reasoning_effort"])
	}
}

type rushEffortProvider struct {
	core.Provider
	calls         atomic.Int32
	second, third chan core.Request
}

func (p *rushEffortProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	switch p.calls.Add(1) {
	case 2:
		p.second <- req
		<-ctx.Done()
		return nil, ctx.Err()
	case 3:
		p.third <- req
	}
	return p.Provider.Stream(ctx, req)
}

func TestSteeringRushKeepsAppliedEffort(t *testing.T) {
	ctx := t.Context()
	store := sessiontest.New(t)
	sess := &session.Session{ID: "rush-effort", Provider: "mock", ProviderKey: "mock", Model: "mock-model", ReasoningEffort: "low", Mode: session.ModeChat}
	must.NoErr(t, store.Create(ctx, sess))
	tool := &blockingModelSwitchTool{started: make(chan struct{}), release: make(chan struct{})}
	mock := mockprovider.NewMockProvider("mock").WithCapabilities(core.Capabilities{ToolCalls: true}).AddToolCall("block", tool.Spec().Name, nil).AddTextResponse("replacement")
	provider := &rushEffortProvider{Provider: mock, second: make(chan core.Request, 1), third: make(chan core.Request, 1)}
	tools := engine.NewToolRegistry()
	tools.Register(tool)
	rt := &serveRuntime{provider: provider, providerKey: "mock", defaultModel: "mock-model", engine: engine.NewEngine(provider, tools), store: store}
	mgr := newServeSessionManager(time.Minute, 10, nil)
	t.Cleanup(mgr.Close)
	putTestSession(mgr, sess.ID, rt)
	srv := &serveServer{store: store, sessionMgr: mgr, responseRuns: newServeResponseRunManager(), shutdownCh: make(chan struct{})}
	t.Cleanup(func() {
		srv.responseRuns.Close()
		if srv.responseLifecycleCancel != nil {
			srv.responseLifecycleCancel()
			srv.responseLifecycleWG.Wait()
		}
	})
	run, err := srv.startResponseRun(rt, true, false, []core.Message{core.UserText("work")}, core.Request{SessionID: sess.ID, Model: "mock-model", ReasoningEffort: "low", MaxTurns: 4, Tools: []core.ToolSpec{tool.Spec()}}, sess.ID, startResponseRunOptions{firstParty: true, uiSession: true})
	must.NoErr(t, err)
	awaitSwitchSignal(t, tool.started, "blocking tool")
	err = rt.QueueActiveRunRuntimeSwitch("mock-model", "high")
	close(tool.release)
	must.NoErr(t, err)
	if req := awaitSwitchSignal(t, provider.second, "switched request"); req.ReasoningEffort != "high" {
		t.Fatalf("effort before rush = %q, want high", req.ReasoningEffort)
	}
	_, _, err = rt.InterruptMessage(ctx, core.UserText("steering"), "steering", "queued-1", nil, interruptDeliverySteer)
	must.NoErr(t, err)
	req := webtest.JSON(http.MethodPost, "/v1/sessions/rush-effort/steering/rush", fmt.Sprintf(`{"request_id":"rush-steering","expected_response_id":%q,"expected_run_epoch":%d}`, run.id, run.runEpoch))
	webtest.Status(t, webtest.Serve(func(w http.ResponseWriter, r *http.Request) { srv.handleSteeringRush(w, r, sess.ID, "") }, req), http.StatusAccepted)
	replacement := awaitSwitchSignal(t, provider.third, "replacement request")
	_, markers := storedSwitches(t, store, sess.ID)
	if replacement.ReasoningEffort != "high" || len(markers) != 1 || markers[0].ToEffort != "high" {
		t.Fatalf("rush used effort=%q, stored switches=%+v; want high with a single switch", replacement.ReasoningEffort, markers)
	}
}

var errInjectedSwitchWrite = errors.New("injected switch write failure")

type switchWriteFaultStore struct {
	*session.SQLiteStore
	rejectAppend  bool
	rejectOutcome func(core.ModelSwapMarker) bool
}

func (s *switchWriteFaultStore) AddMessageWithTranscriptRev(ctx context.Context, id string, row *session.Message) (int64, error) {
	if _, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok && s.rejectAppend {
		return 0, errInjectedSwitchWrite
	}
	return s.SQLiteStore.AddMessageWithTranscriptRev(ctx, id, row)
}

func (s *switchWriteFaultStore) UpdateStreamingMessageWithTranscriptRev(ctx context.Context, id string, row *session.Message, final bool) (int64, error) {
	if marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok && s.rejectOutcome != nil && s.rejectOutcome(marker) {
		return 0, errInjectedSwitchWrite
	}
	return s.SQLiteStore.UpdateStreamingMessageWithTranscriptRev(ctx, id, row, final)
}

func TestModelSwitchSettlementFailureRecoversStoredOutcome(t *testing.T) {
	for name, rejectAll := range map[string]bool{"commit-write-failure": false, "commit-and-rollback-write-failure": true} {
		t.Run(name, func(t *testing.T) {
			f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
			// Finalization can still settle the row directly in SQLite.
			f.srv.store = &switchWriteFaultStore{SQLiteStore: f.store, rejectOutcome: func(marker core.ModelSwapMarker) bool {
				return marker.Status == core.ModelSwapSucceeded || rejectAll
			}}
			f.target.finish = true
			f.start(t)
			f.waitSettled(t)
			meta, err := f.store.Get(t.Context(), f.sessionID)
			must.NoErr(t, err)
			_, saved := storedSwitches(t, f.store, f.sessionID)
			live := recoveredSwitches(f.run)
			if status := f.run.snapshot()["status"]; status != "failed" || meta.Model != "old-model" || len(saved) != 1 || saved[0].Status != core.ModelSwapFailed {
				t.Fatalf("settlement failure left status=%v model=%q stored=%+v; want failed run, old model and failed marker", status, meta.Model, saved)
			}
			if len(live) != 1 || live[0].Status != saved[0].Status || live[0].BoundaryID != saved[0].BoundaryID {
				t.Fatalf("live recovery switch = %+v, want stored switch status %q and boundary %q", live, saved[0].Status, saved[0].BoundaryID)
			}
		})
	}
}

func TestEffortSwitchAppendFailurePreventsUnrecordedChange(t *testing.T) {
	f := newSwapFixture(t, 0, func() core.Provider { return mockprovider.NewMockProvider("old") })
	ctx := t.Context()
	fault := &switchWriteFaultStore{SQLiteStore: f.store, rejectAppend: true}
	f.previous.store = fault
	f.source.AddTextResponse("retry answer")
	run := func(text string) error {
		return must.ErrOf(f.previous.Run(withResponseEffortChange(ctx, f.sessionID, "high"), true, false, []core.Message{core.UserText(text)}, core.Request{SessionID: f.sessionID, ReasoningEffort: "high"}))
	}
	if err := run("first prompt"); !errors.Is(err, errServeSessionPersistence) {
		t.Fatalf("first run error = %v, want persistence failure", err)
	}
	meta, err := f.store.Get(ctx, f.sessionID)
	must.NoErr(t, err)
	_, markers := storedSwitches(t, f.store, f.sessionID)
	if len(f.source.RecordedRequests()) != 0 || meta.ReasoningEffort != "" || len(markers) != 0 {
		t.Fatalf("failed append invoked provider or changed settings: effort=%q switches=%+v", meta.ReasoningEffort, markers)
	}
	fault.rejectAppend = false
	must.NoErr(t, run("retry prompt"))
	_, markers = storedSwitches(t, f.store, f.sessionID)
	requests := f.source.RecordedRequests()
	meta, err = f.store.Get(ctx, f.sessionID)
	must.NoErr(t, err)
	if len(requests) != 1 || requests[0].ReasoningEffort != "high" || meta.ReasoningEffort != "high" || len(markers) != 1 || markers[0].ToEffort != "high" || markers[0].Status != core.ModelSwapSucceeded {
		t.Fatalf("retry did not record and apply effort: requests=%+v effort=%q switches=%+v", requests, meta.ReasoningEffort, markers)
	}
}

func TestVoiceModelSwitchAppendFailureLeavesStoredModelUnchanged(t *testing.T) {
	h := liveModelHarness(t)
	// Reject the actual SQLite insert, not just an in-memory publication step.
	db := openSwitchTestDB(t, h.store)
	must.NoErr(t, must.ErrOf(db.Exec(`CREATE TRIGGER reject_switch_marker BEFORE INSERT ON messages WHEN NEW.role='event' BEGIN SELECT RAISE(ABORT,'injected switch marker failure'); END`)))
	result := controlModel(t, h, "astra")
	sess, err := h.store.Get(t.Context(), "model-test")
	must.NoErr(t, err)
	_, markers := storedSwitches(t, h.store, "model-test")
	if result.Status != "unavailable" || sess.Model != "sol" || len(markers) != 0 {
		t.Fatalf("rejected voice marker: status=%q model=%q markers=%+v", result.Status, sess.Model, markers)
	}
}

func TestVoiceEffortSwitchRetainsExternalTranscriptChange(t *testing.T) {
	h := liveModelHarness(t)
	path := filepath.Join(t.TempDir(), "shared.db")
	h.store = sessiontest.Open(t, path)
	h.server.store = h.store
	external := sessiontest.Open(t, path)
	const id = "model-test"
	h.conversation(t, &session.Session{ID: id, Provider: "openai", ProviderKey: "openai", Model: "sol", Mode: session.ModeChat, Origin: session.OriginWeb})
	addDirectoryMessage(t, h.store, id, "remember this")
	must.NoErr(t, h.store.AddMessage(t.Context(), id, session.NewMessage(id, core.AssistantText("baseline answer"), -1)))
	pc := h.server.cfgRef.Providers["openai"]
	pc.ModelConfigs = []config.ProviderModelConfig{{ID: "astra", ReasoningEfforts: []string{"low", "high"}}}
	h.server.cfgRef.Providers["openai"] = pc
	if got := controlModelEffort(t, h, "astra", "high"); got.Status != "switched" {
		t.Fatalf("initial model change: %+v", got)
	}
	const externalText = "new context from another process"
	addDirectoryMessage(t, external, id, externalText)
	must.NoErr(t, external.AddMessage(t.Context(), id, session.NewMessage(id, core.AssistantText("external answer"), -1)))
	if got := controlModelEffort(t, h, "current", "low"); got.Status != "switched" {
		t.Fatalf("effort change: %+v", got)
	}
	rt, _ := h.server.sessionMgr.Get(id)
	d := serveLiveDelegator{server: h.server, live: h.record}
	must.NoErr(t, d.Run(t.Context(), live.DelegationRequest{Input: "what is my new context?"}, func(live.DelegationChunk) {}))
	requests := rt.provider.(*mockprovider.MockProvider).RecordedRequests()
	if len(requests) != 1 || !requestContainsText(requests[0], externalText) || requests[0].ReasoningEffort != "low" {
		t.Fatalf("delegation lost the external input or updated effort: %+v", requests)
	}
}

func TestFirstTypedTurnKeepsVoiceSwitchInEmptyChat(t *testing.T) {
	h := liveModelHarness(t)
	const id = "empty-model-test"
	h.conversation(t, &session.Session{ID: id, Provider: "openai", ProviderKey: "openai", Model: "sol", Mode: session.ModeChat, Origin: session.OriginWeb})
	must.NoErr(t, must.ErrOf(h.server.rebindLiveSession(h.record, liveSwitchTarget{SessionID: id})))
	raw, err := h.server.liveModelControl(t.Context(), h.record, id, livecontrol.ModelRequest{Target: "astra"})
	must.NoErr(t, err)
	_, before := storedSwitches(t, h.store, id)
	if len(before) != 1 || before[0].ToModel != "astra" || h.server.latestDurableResponseIDForSession(t.Context(), id) != "" {
		t.Fatalf("expected a switch in an otherwise empty chat, got response=%s markers=%+v", raw, before)
	}
	code, data := doResponsesFirstParty(t, h.server, `{"input":"first typed turn","client_message_id":"first","provider":"openai","model":"astra"}`, id)
	if code != http.StatusOK || data["model"] != "astra" {
		t.Fatalf("first typed turn: %d %+v", code, data)
	}
	rows, after := storedSwitches(t, h.store, id)
	if !slices.Equal(before, after) || len(rows) < 2 || rows[0].Role != core.RoleEvent || rows[1].TextContent != "first typed turn" {
		t.Fatalf("typed turn changed or reordered voice switch: markers=%+v rows=%+v", after, rows)
	}
}
