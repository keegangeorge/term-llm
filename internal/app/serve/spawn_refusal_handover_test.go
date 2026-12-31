package serve

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	runpkg "github.com/term-llm/term-llm/internal/run"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/tools"
)

func TestSpawnRunSinkRefusalHandoverAttribution(t *testing.T) {
	t.Run("cross-provider refusal updates provider, model, usage attribution, and handover", func(t *testing.T) {
		var usageEvents []tools.SubagentEvent
		sink := &spawnRunSink{
			callID: "spawn-1",
			cb: func(_ string, ev tools.SubagentEvent) {
				if ev.Type == tools.SubagentEventUsage {
					usageEvents = append(usageEvents, ev)
				}
			},
			provider: "preview-provider",
			model:    "preview-model",
		}
		sink.Start()
		sink.SetResolvedModel("chatgpt", "gpt-6.2-sol-medium")

		// Turn 1 committed tool turn billed to original provider/model.
		sink.Event(core.Event{Type: core.EventToolExecStart, ToolCallID: "t1", ToolName: "read_file"})
		sink.Event(core.Event{Type: core.EventUsage, Use: &core.Usage{InputTokens: 40, OutputTokens: 10}})
		sink.Event(core.Event{Type: core.EventToolExecEnd, ToolCallID: "t1", ToolName: "read_file", ToolSuccess: true})

		// Refused turn's provisional usage is discarded before switching.
		sink.Event(core.Event{Type: core.EventTextDelta, Text: "partial"})
		sink.Event(core.Event{Type: core.EventUsage, Use: &core.Usage{InputTokens: 99, OutputTokens: 9}})
		sink.Event(core.Event{Type: core.EventAttemptDiscard})

		const secretExplanation = "Flagged by OpenAI cyber policy classifier"
		sink.Event(core.Event{
			Type:             core.EventModelSwitch,
			PreviousProvider: "chatgpt",
			PreviousModel:    "gpt-6.2-sol-medium",
			Provider:         "claude-bin",
			Model:            "opus-max",
			Refusal:          &core.RefusalError{Provider: "ChatGPT", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: secretExplanation},
		})

		// Target turn and compaction usage must attribute to the target provider/model.
		sink.Event(core.Event{Type: core.EventTextDelta, Text: "target reply"})
		sink.Event(core.Event{Type: core.EventUsage, Use: &core.Usage{InputTokens: 120, OutputTokens: 30}})
		sink.CompactionUsage(&engine.CompactionResult{Model: "opus-max", Usage: core.Usage{InputTokens: 15, OutputTokens: 5}})
		sink.Done()

		if len(usageEvents) != 3 {
			t.Fatalf("usage events = %+v, want 3", usageEvents)
		}
		if usageEvents[0].Provider != "chatgpt" || usageEvents[0].Model != "gpt-6.2-sol-medium" || usageEvents[0].InputTokens != 40 {
			t.Fatalf("turn 1 usage = %+v", usageEvents[0])
		}
		if usageEvents[1].Provider != "claude-bin" || usageEvents[1].Model != "opus-max" || usageEvents[1].InputTokens != 15 {
			t.Fatalf("compaction usage = %+v", usageEvents[1])
		}
		if usageEvents[2].Provider != "claude-bin" || usageEvents[2].Model != "opus-max" || usageEvents[2].InputTokens != 120 {
			t.Fatalf("target usage = %+v", usageEvents[2])
		}

		provider, model, handover := sink.identity()
		if provider != "claude-bin" || model != "opus-max" {
			t.Fatalf("identity = (%q, %q), want (claude-bin, opus-max)", provider, model)
		}
		wantHandover := &tools.ModelHandover{
			FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-medium",
			ToProvider: "claude-bin", ToModel: "opus-max",
			Refusal: &tools.ModelHandoverRefusal{Type: "cyber", Code: "cyber_policy"},
		}
		if !reflect.DeepEqual(handover, wantHandover) {
			t.Fatalf("handover = %#v, want %#v", handover, wantHandover)
		}
		raw, err := json.Marshal(handover)
		must.NoErr(t, err)
		if strings.Contains(string(raw), secretExplanation) || strings.Contains(string(raw), `"message"`) {
			t.Fatalf("detailed refusal message leaked into handover JSON: %s", raw)
		}
	})

	t.Run("same-provider refusal falls back to current sink provider and non-refusal switch creates no handover", func(t *testing.T) {
		sink := &spawnRunSink{provider: "chatgpt", model: "gpt-6.2-sol"}
		sink.Event(core.Event{Type: core.EventModelSwitch, Model: "gpt-6.2-sol-high"})
		provider, model, handover := sink.identity()
		if provider != "chatgpt" || model != "gpt-6.2-sol-high" || handover != nil {
			t.Fatalf("non-refusal switch = (%q, %q, %#v)", provider, model, handover)
		}

		sink.Event(core.Event{
			Type:    core.EventModelSwitch,
			Model:   "gpt-6.3-astra",
			Refusal: &core.RefusalError{Provider: "ChatGPT", Type: core.RefusalTypePolicy, Code: "invalid_prompt", Explanation: "secret"},
		})
		provider, model, handover = sink.identity()
		want := &tools.ModelHandover{
			FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-high",
			ToProvider: "chatgpt", ToModel: "gpt-6.3-astra",
			Refusal: &tools.ModelHandoverRefusal{Type: "policy", Code: "invalid_prompt"},
		}
		if provider != "chatgpt" || model != "gpt-6.3-astra" || !reflect.DeepEqual(handover, want) {
			t.Fatalf("same-provider refusal = (%q, %q, %#v), want %#v", provider, model, handover, want)
		}
	})
}

func TestChildLifecycleUsesPostHandoverSelection(t *testing.T) {
	initial := mockprovider.NewMockProvider("debug")
	target := mockprovider.NewMockProvider("claude-bin")
	rt := &serveRuntime{provider: initial, providerKey: "debug", defaultModel: "fast"}
	env := &cmdRunEnvironment{
		runtime:   rt,
		provider:  initial,
		modelName: "fast",
		req:       runpkg.Request{SessionID: "child-1"},
		llmReq:    core.Request{Model: "fast", MaxTurns: 10, ReasoningEffort: "low", ServiceTier: "priority", ServiceTierSet: true, Responses: &core.ResponsesOptions{}},
	}
	rt.applyHandover(engine.RuntimeSwitch{
		TargetProvider: target,
		Provider:       "claude-bin",
		Model:          "opus-max",
		Refusal:        &core.RefusalError{Provider: "debug", Type: core.RefusalTypeCyber, Code: "cyber_policy"},
	})
	barrierReq := env.childLifecycleRequest(4)
	if !barrierReq.RefusalHandoverUsed || barrierReq.Responses != nil || barrierReq.ServiceTierSet || barrierReq.ServiceTier != "" || barrierReq.ReasoningEffort != "" {
		t.Fatalf("barrier can switch again or retained source settings: %+v", barrierReq)
	}
	if barrierReq.Model != "opus-max" || barrierReq.MaxTurns != 4 {
		t.Fatalf("childLifecycleRequest = %+v, want model opus-max max_turns 4", barrierReq)
	}
	res := env.childRunResult(childLifecycleTurnOutcome{response: "done", turns: 2})
	if res.Model != "opus-max" || res.Provider != "claude-bin" || res.ProviderInstance != target {
		t.Fatalf("childRunResult = %+v, want claude-bin / opus-max", res)
	}
}

type refusalHandoverChildObserver struct {
	host        childRunObserver
	source      core.Provider
	target      core.Provider
	targetKey   string
	targetModel string
	gate        <-chan struct{}
	entered     chan<- struct{}
}

func (o *refusalHandoverChildObserver) ChildRunStarted(info childRunInfo) childRunSession {
	return &refusalHandoverChildSession{
		childRunSession: o.host.ChildRunStarted(info),
		source:          o.source,
		target:          o.target,
		targetKey:       o.targetKey,
		targetModel:     o.targetModel,
		gate:            o.gate,
		entered:         o.entered,
	}
}

type refusalHandoverChildSession struct {
	childRunSession
	source      core.Provider
	target      core.Provider
	targetKey   string
	targetModel string
	gate        <-chan struct{}
	entered     chan<- struct{}
}

func (s *refusalHandoverChildSession) Execute(ctx context.Context, env *PreparedRun, sink runpkg.EventSink) (runpkg.Result, error) {
	if s.entered != nil {
		close(s.entered)
	}
	if s.gate != nil {
		select {
		case <-s.gate:
		case <-ctx.Done():
			return runpkg.Result{}, ctx.Err()
		}
	}
	env.runtime.provider = s.source
	env.runtime.engine = engine.NewEngine(s.source, env.Engine().Tools())
	env.runtime.engine.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{Provider: s.target, ProviderKey: s.targetKey, Model: s.targetModel}, nil
	})
	return s.childRunSession.Execute(ctx, env, sink)
}

func TestSpawnAgentEndToEndRefusalHandoverReachesParentAcrossWait(t *testing.T) {
	const secretDetail = "Provider internal cybersecurity block details"
	f := newChildRunFixture(t, true)
	f.srv.responseRuns = newServeResponseRunManager()
	t.Cleanup(f.srv.responseRuns.Close)

	source := mockprovider.NewMockProvider("debug").AddTurn(mockprovider.MockTurn{
		Error: &core.RefusalError{
			Provider:    "debug",
			Type:        core.RefusalTypeCyber,
			Code:        "cyber_policy",
			Explanation: secretDetail,
		},
	})
	target := mockprovider.NewMockProvider("fallback-target").AddTurn(mockprovider.MockTurn{
		Text:  "completed on fallback target",
		Usage: core.Usage{InputTokens: 77, OutputTokens: 19},
	})
	entered := make(chan struct{})
	release := make(chan struct{})
	observer := &refusalHandoverChildObserver{
		host:        f.srv.ensureChildRuns(),
		source:      source,
		target:      target,
		targetKey:   "claude-bin",
		targetModel: "opus-max",
		entered:     entered,
		gate:        release,
	}
	runner := f.env.runtime.spawnRunner
	runner.SetChildRunObserver(observer)

	tool := f.env.runtime.toolMgr.GetSpawnAgentTool()
	if tool == nil {
		t.Fatal("expected wired spawn_agent tool")
	}
	waitTool, ok := f.env.runtime.toolMgr.Registry.Get(tools.WaitAgentToolName)
	if !ok {
		t.Fatal("expected wired wait_agent tool")
	}
	ctx := core.ContextWithSessionID(t.Context(), f.parent.ID)
	ctx = core.ContextWithCallID(ctx, "spawn-call-1")

	var usageMu sync.Mutex
	var recordedUsage []tools.SubagentEvent
	tool.SetEventCallback(func(_ string, ev tools.SubagentEvent) {
		if ev.Type == tools.SubagentEventUsage {
			usageMu.Lock()
			recordedUsage = append(recordedUsage, ev)
			usageMu.Unlock()
		}
	})

	spawnOut, err := tool.Execute(ctx, json.RawMessage(`{"agent_name":"drill-child","prompt":"inspect binary","wait":0}`))
	must.NoErr(t, err)
	spawned, err := tools.ParseSpawnAgentResult(spawnOut.Content)
	must.NoErr(t, err)
	if spawned.ConfiguredModel != "" || spawned.ModelHandover != nil {
		t.Fatalf("initial spawn receipt = %+v, want empty configured_model and nil model_handover", spawned)
	}
	<-entered
	close(release)

	waitOut, err := waitTool.Execute(ctx, json.RawMessage(`{"agent_ids":["`+spawned.AgentID+`"],"max_wait":20}`))
	must.NoErr(t, err)
	if strings.Contains(waitOut.Content, secretDetail) || strings.Contains(waitOut.Content, `"message"`) {
		t.Fatalf("wait_agent result leaked provider message: %s", waitOut.Content)
	}

	var waited []tools.SpawnAgentResult
	must.NoErr(t, json.Unmarshal([]byte(waitOut.Content), &waited))
	if len(waited) != 1 {
		t.Fatalf("waited = %s", waitOut.Content)
	}
	wantHandover := &tools.ModelHandover{
		FromProvider: "debug", FromModel: "fast",
		ToProvider: "claude-bin", ToModel: "opus-max",
		Refusal: &tools.ModelHandoverRefusal{Type: "cyber", Code: "cyber_policy"},
	}
	if waited[0].Status != "completed" || waited[0].Output != "completed on fallback target" {
		t.Fatalf("wait row = %+v", waited[0])
	}
	if waited[0].ConfiguredModel != "" {
		t.Fatalf("configured_model = %q, want empty", waited[0].ConfiguredModel)
	}
	if !reflect.DeepEqual(waited[0].ModelHandover, wantHandover) {
		t.Fatalf("wait model_handover = %#v, want %#v", waited[0].ModelHandover, wantHandover)
	}
	usageMu.Lock()
	gotUsage := append([]tools.SubagentEvent(nil), recordedUsage...)
	usageMu.Unlock()
	if len(gotUsage) == 0 {
		t.Fatal("expected post-handover subagent usage event")
	}
	lastUsage := gotUsage[len(gotUsage)-1]
	if lastUsage.Provider != "claude-bin" || lastUsage.Model != "opus-max" || lastUsage.InputTokens != 77 {
		t.Fatalf("post-handover usage attribution = %+v, want claude-bin:opus-max", lastUsage)
	}

	projection, err := f.srv.projectSessionChildren(ctx, f.parent.ID)
	must.NoErr(t, err)
	if len(projection.Items) != 1 || !reflect.DeepEqual(projection.Items[0].ModelHandover, wantHandover) {
		t.Fatalf("activity missing handover: %+v", projection.Items)
	}

	// Re-collecting after releaseCollected must still derive model_handover from durable child session storage.
	recollectOut, err := waitTool.Execute(ctx, json.RawMessage(`{"agent_ids":["`+spawned.AgentID+`"],"max_wait":0}`))
	must.NoErr(t, err)
	var recollected []tools.SpawnAgentResult
	must.NoErr(t, json.Unmarshal([]byte(recollectOut.Content), &recollected))
	if len(recollected) != 1 || !reflect.DeepEqual(recollected[0].ModelHandover, wantHandover) {
		t.Fatalf("recollected model_handover = %#v, want %#v", recollected, wantHandover)
	}
}

func TestRefusalHandoverContinuedAgentKeepsTarget(t *testing.T) {
	f := newChildRunFixture(t, true)
	f.srv.responseRuns = newServeResponseRunManager()
	t.Cleanup(f.srv.responseRuns.Close)
	runner := f.env.runtime.spawnRunner
	runner.SetChildRunObserver(&refusalHandoverChildObserver{
		host:   f.srv.ensureChildRuns(),
		source: mockprovider.NewMockProvider("debug").AddTurn(mockprovider.MockTurn{Error: &core.RefusalError{Type: core.RefusalTypePolicy}}),
		target: mockprovider.NewMockProvider("debug").AddTextResponse("first answer"), targetKey: "debug", targetModel: "burst",
	})
	ctx := core.ContextWithSessionID(t.Context(), f.parent.ID)
	out, err := f.spawn.Execute(core.ContextWithCallID(ctx, "launch"), json.RawMessage(`{"agent_name":"drill-child","prompt":"run tests","model":"debug:fast","wait":15}`))
	must.NoErr(t, err)
	first, err := tools.ParseSpawnAgentResult(out.Content)
	must.NoErr(t, err)
	if first.ModelHandover == nil || first.ModelHandover.ToModel != "burst" || first.ConfiguredModel != "debug:fast" {
		t.Fatalf("launch: %s", out.Content)
	}
	resume, ok := f.env.runtime.toolMgr.Registry.Get(tools.ContinueAgentToolName)
	if !ok {
		t.Fatal("missing continue_agent")
	}
	provider := mockprovider.NewMockProvider("debug").AddTextResponse("continued")
	runner.SetChildRunObserver(&refusalHandoverChildObserver{host: f.srv.ensureChildRuns(), source: provider})
	out, err = resume.Execute(core.ContextWithCallID(ctx, "continue"), json.RawMessage(`{"agent_id":"`+first.AgentID+`","instructions":"report results","wait":15}`))
	must.NoErr(t, err)
	continued, err := tools.ParseSpawnAgentResult(out.Content)
	must.NoErr(t, err)
	requests := provider.RecordedRequests()
	if len(requests) == 0 || continued.ModelHandover != nil || continued.ConfiguredModel != "debug:fast" {
		t.Fatalf("continuation receipt: %s", out.Content)
	}
	if requests[0].Model != "burst" {
		t.Fatalf("continuation used %q, want burst", requests[0].Model)
	}
}
