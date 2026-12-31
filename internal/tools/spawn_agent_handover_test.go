package tools

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
)

type handoverScriptedStep struct {
	wait    <-chan struct{}
	entered chan<- string
	marker  *core.ModelSwapMarker
	output  string
	result  *ModelHandover // optional in-memory fallback when store is nil
	turnIdx int
	skipMsg bool
}

type handoverTestRunner struct {
	store session.Store
	mu    sync.Mutex
	steps []handoverScriptedStep
	calls int
}

func (r *handoverTestRunner) AgentRunStore() session.AgentRunStore {
	return session.AsAgentRunStore(r.store)
}

func (r *handoverTestRunner) nextStep() handoverScriptedStep {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.calls >= len(r.steps) {
		return handoverScriptedStep{output: "ok"}
	}
	step := r.steps[r.calls]
	r.calls++
	return step
}

func (r *handoverTestRunner) RunAgent(ctx context.Context, name, prompt string, depth int) (SpawnAgentRunResult, error) {
	return r.RunAgentWithCallbackAndOptions(ctx, name, prompt, depth, "", nil, SpawnAgentRunOptions{})
}

func (r *handoverTestRunner) RunAgentWithCallback(ctx context.Context, name, prompt string, depth int, callID string, cb SubagentEventCallback) (SpawnAgentRunResult, error) {
	return r.RunAgentWithCallbackAndOptions(ctx, name, prompt, depth, callID, cb, SpawnAgentRunOptions{})
}

func (r *handoverTestRunner) RunAgentWithOptions(ctx context.Context, name, prompt string, depth int, opts SpawnAgentRunOptions) (SpawnAgentRunResult, error) {
	return r.RunAgentWithCallbackAndOptions(ctx, name, prompt, depth, "", nil, opts)
}

func (r *handoverTestRunner) RunAgentWithCallbackAndOptions(ctx context.Context, name, prompt string, _ int, _ string, _ SubagentEventCallback, opts SpawnAgentRunOptions) (SpawnAgentRunResult, error) {
	return r.executeStep(ctx, opts.ChildSessionID, prompt, false)
}

func (r *handoverTestRunner) ContinueAgent(ctx context.Context, id, _ string, instructions string, _ int, _ string, _ SpawnAgentRunOptions, _ SubagentEventCallback) (SpawnAgentRunResult, error) {
	return r.executeStep(ctx, id, instructions, true)
}

func (r *handoverTestRunner) SteerAgent(string, string) (string, string) { return "", "undelivered" }

func (r *handoverTestRunner) executeStep(ctx context.Context, childID, prompt string, resume bool) (SpawnAgentRunResult, error) {
	step := r.nextStep()
	if step.entered != nil {
		step.entered <- childID
	}
	if step.wait != nil {
		select {
		case <-step.wait:
		case <-ctx.Done():
			return SpawnAgentRunResult{SessionID: childID}, ctx.Err()
		}
	}
	if r.store != nil && childID != "" && !step.skipMsg {
		if !resume {
			_ = r.store.Create(ctx, &session.Session{ID: childID, Provider: "chatgpt", ProviderKey: "chatgpt", Model: "gpt-6.2-sol", IsSubagent: true})
		}
		add := func(m core.Message) {
			row := session.NewMessage(childID, m, -1)
			row.TurnIndex = step.turnIdx
			_ = r.store.AddMessage(ctx, childID, row)
		}
		add(core.UserText(prompt))
		if step.marker != nil {
			add(core.ModelSwapEventMessage(*step.marker))
		}
		add(core.AssistantText(step.output))
	}
	return SpawnAgentRunResult{Output: step.output, SessionID: childID, ModelHandover: step.result}, nil
}

func TestSpawnAgentAndWaitAgentReportRefusalModelHandover(t *testing.T) {
	const secretMsg = "Sensitive provider safety policy message that must not reach parent"
	marker := core.ModelSwapMarker{
		Strategy: "refusal", Status: core.ModelSwapSucceeded,
		FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-medium",
		ToProvider: "claude-bin", ToModel: "opus-max",
		Refusal: &core.RefusalDetails{Type: "cyber", Code: "cyber_policy", Message: secretMsg},
	}
	wantHandover := &ModelHandover{
		FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-medium",
		ToProvider: "claude-bin", ToModel: "opus-max",
		Refusal: &ModelHandoverRefusal{Type: "cyber", Code: "cyber_policy"},
	}

	t.Run("synchronous spawn_agent without configured override", func(t *testing.T) {
		store := sessiontest.New(t)
		runner := &handoverTestRunner{store: store, steps: []handoverScriptedStep{{marker: &marker, output: "answered on target"}}}
		tool := NewSpawnAgentTool(SpawnConfig{MaxParallel: 1, MaxDepth: 2}, 0)
		tool.SetRunner(runner)
		ctx := core.ContextWithSessionID(context.Background(), "parent-sync")

		out := lifecycleCall(t, tool, ctx, `{"agent_name":"developer","prompt":"audit binary","wait":5}`)
		if strings.Contains(out.Content, secretMsg) || strings.Contains(out.Content, `"message"`) {
			t.Fatalf("detailed refusal message leaked into spawn_agent result: %s", out.Content)
		}
		got := lifecycleResult(t, out)
		if got.Status != "completed" || got.Output != "answered on target" || got.ConfiguredModel != "" {
			t.Fatalf("unexpected result metadata: %+v", got)
		}
		if !reflect.DeepEqual(got.ModelHandover, wantHandover) {
			t.Fatalf("model_handover = %#v, want %#v", got.ModelHandover, wantHandover)
		}
	})

	t.Run("detached spawn_agent then wait_agent collect, re-collect, and restart preserve handover and configured_model", func(t *testing.T) {
		store := sessiontest.New(t)
		entered := make(chan string, 1)
		release := make(chan struct{})
		runner := &handoverTestRunner{store: store, steps: []handoverScriptedStep{{
			entered: entered, wait: release, marker: &marker, output: "done after handover",
		}}}
		tool := NewSpawnAgentTool(SpawnConfig{MaxParallel: 1, MaxDepth: 2}, 0)
		tool.SetRunner(runner)
		ctx := core.ContextWithSessionID(context.Background(), "parent-wait")

		spawnOut := lifecycleCall(t, tool, ctx, `{"agent_name":"developer","prompt":"audit binary","model":"chatgpt:gpt-6.2-sol-medium","wait":0}`)
		spawned := lifecycleResult(t, spawnOut)
		if spawned.Status != "queued" && spawned.Status != "running" {
			t.Fatalf("expected active initial status, got %+v", spawned)
		}
		if spawned.ModelHandover != nil {
			t.Fatalf("unexpected model_handover before switch: %#v", spawned.ModelHandover)
		}
		if spawned.ConfiguredModel != "chatgpt:gpt-6.2-sol-medium" {
			t.Fatalf("configured_model = %q", spawned.ConfiguredModel)
		}
		<-entered
		close(release)

		waitTool := &agentControlTool{name: WaitAgentToolName, spawn: tool}
		collectOnce := func(wt *agentControlTool, label string) {
			t.Helper()
			waitOut := lifecycleCall(t, wt, ctx, `{"agent_ids":["`+spawned.AgentID+`"],"max_wait":5}`)
			if strings.Contains(waitOut.Content, secretMsg) || strings.Contains(waitOut.Content, `"message"`) {
				t.Fatalf("%s leaked detailed refusal message: %s", label, waitOut.Content)
			}
			var rows []SpawnAgentResult
			must.NoErr(t, json.Unmarshal([]byte(waitOut.Content), &rows))
			if len(rows) != 1 {
				t.Fatalf("%s rows = %d", label, len(rows))
			}
			if rows[0].Status != "completed" || rows[0].Output != "done after handover" {
				t.Fatalf("%s row = %+v", label, rows[0])
			}
			if rows[0].ConfiguredModel != "chatgpt:gpt-6.2-sol-medium" {
				t.Fatalf("%s configured_model mutated to %q", label, rows[0].ConfiguredModel)
			}
			if !reflect.DeepEqual(rows[0].ModelHandover, wantHandover) {
				t.Fatalf("%s model_handover = %#v, want %#v", label, rows[0].ModelHandover, wantHandover)
			}
		}

		collectOnce(waitTool, "first wait_agent collect")
		collectOnce(waitTool, "re-collect after releaseCollected")

		// Simulate host restart: fresh SpawnAgentTool reading only durable SQLite state.
		restarted := NewSpawnAgentTool(SpawnConfig{MaxParallel: 1, MaxDepth: 2}, 0)
		restarted.SetRunner(&handoverTestRunner{store: store})
		collectOnce(&agentControlTool{name: WaitAgentToolName, spawn: restarted}, "post-restart wait_agent")
	})

	t.Run("continue_agent run scopes model_handover to relevant run only", func(t *testing.T) {
		store := sessiontest.New(t)
		gen2Entered := make(chan string, 1)
		gen2Release := make(chan struct{})
		marker3 := core.ModelSwapMarker{
			Strategy: "refusal", Status: core.ModelSwapSucceeded,
			FromProvider: "claude-bin", FromModel: "opus-max",
			ToProvider: "grok", ToModel: "grok-4.7-high",
			Refusal: &core.RefusalDetails{Type: "policy", Code: "invalid_prompt", Message: secretMsg},
		}
		runner := &handoverTestRunner{store: store, steps: []handoverScriptedStep{
			{marker: &marker, output: "gen1 ok", turnIdx: 0},
			{entered: gen2Entered, wait: gen2Release, output: "gen2 clean", turnIdx: 1},
			{marker: &marker3, output: "gen3 handed over", turnIdx: 2},
		}}
		tool := NewSpawnAgentTool(SpawnConfig{MaxParallel: 1, MaxDepth: 2}, 0)
		tool.SetRunner(runner)
		ctx := core.ContextWithSessionID(context.Background(), "parent-continue")

		gen1 := lifecycleResult(t, lifecycleCall(t, tool, ctx, `{"agent_name":"developer","prompt":"step 1","wait":5}`))
		if !reflect.DeepEqual(gen1.ModelHandover, wantHandover) {
			t.Fatalf("gen1 model_handover = %#v, want %#v", gen1.ModelHandover, wantHandover)
		}

		continueTool := &agentControlTool{name: ContinueAgentToolName, spawn: tool}
		waitTool := &agentControlTool{name: WaitAgentToolName, spawn: tool}

		// Launch gen2 detached: while running before gen2 writes messages, gen1's marker must not leak.
		gen2Start := lifecycleResult(t, lifecycleCall(t, continueTool, ctx, `{"agent_id":"`+gen1.AgentID+`","instructions":"step 2","wait":0}`))
		<-gen2Entered
		if gen2Start.ModelHandover != nil {
			t.Fatalf("gen2 start leaked gen1 handover: %#v", gen2Start.ModelHandover)
		}
		peekOut := lifecycleCall(t, waitTool, ctx, `{"agent_ids":["`+gen1.AgentID+`"],"mode":"peek"}`)
		if strings.Contains(peekOut.Content, "model_handover") {
			t.Fatalf("gen2 peek leaked gen1 handover: %s", peekOut.Content)
		}
		close(gen2Release)

		var gen2Rows []SpawnAgentResult
		must.NoErr(t, json.Unmarshal([]byte(lifecycleCall(t, waitTool, ctx, `{"agent_ids":["`+gen1.AgentID+`"],"max_wait":5}`).Content), &gen2Rows))
		if len(gen2Rows) != 1 || gen2Rows[0].Output != "gen2 clean" || gen2Rows[0].ModelHandover != nil {
			t.Fatalf("gen2 clean wait result = %+v, want nil model_handover", gen2Rows)
		}

		// Gen3 has its own refusal handover; parent must see gen3's handover, not gen1's.
		gen3 := lifecycleResult(t, lifecycleCall(t, continueTool, ctx, `{"agent_id":"`+gen1.AgentID+`","instructions":"step 3","wait":5}`))
		wantGen3 := &ModelHandover{
			FromProvider: "claude-bin", FromModel: "opus-max",
			ToProvider: "grok", ToModel: "grok-4.7-high",
			Refusal: &ModelHandoverRefusal{Type: "policy", Code: "invalid_prompt"},
		}
		if !reflect.DeepEqual(gen3.ModelHandover, wantGen3) {
			t.Fatalf("gen3 model_handover = %#v, want %#v", gen3.ModelHandover, wantGen3)
		}
	})

	t.Run("non-refusal model switch does not populate model_handover", func(t *testing.T) {
		store := sessiontest.New(t)
		nonRefusal := core.ModelSwapMarker{
			Status: core.ModelSwapSucceeded, FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
			ToProvider: "chatgpt", ToModel: "gpt-6.3-astra",
		}
		runner := &handoverTestRunner{store: store, steps: []handoverScriptedStep{{marker: &nonRefusal, output: "ok"}}}
		tool := NewSpawnAgentTool(SpawnConfig{MaxParallel: 1, MaxDepth: 2}, 0)
		tool.SetRunner(runner)
		ctx := core.ContextWithSessionID(context.Background(), "parent-non-refusal")
		got := lifecycleResult(t, lifecycleCall(t, tool, ctx, `{"agent_name":"developer","prompt":"work","wait":5}`))
		if got.ModelHandover != nil {
			t.Fatalf("non-refusal switch produced model_handover = %#v", got.ModelHandover)
		}
	})

	t.Run("sessionless fallback uses RunResult.ModelHandover without store", func(t *testing.T) {
		runner := &handoverTestRunner{steps: []handoverScriptedStep{{output: "sessionless ok", result: wantHandover.Clone()}}}
		tool := NewSpawnAgentTool(SpawnConfig{MaxParallel: 1, MaxDepth: 2}, 0)
		tool.SetRunner(runner)
		got := lifecycleResult(t, lifecycleCall(t, tool, context.Background(), `{"agent_name":"developer","prompt":"work"}`))
		if got.Output != "sessionless ok" || !reflect.DeepEqual(got.ModelHandover, wantHandover) {
			t.Fatalf("sessionless result = %+v, want handover %#v", got, wantHandover)
		}
	})
}
