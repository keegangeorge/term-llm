package engine

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/restart"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestRefusalHandoverCannotChainAcrossReload(t *testing.T) {
	c := &restart.Coordinator{}
	ctx, release, err := c.Root(t.Context())
	must.NoErr(t, err)
	defer release()
	ctx, closeTask := c.NewTask(ctx)
	defer closeTask()
	stop, err := c.Bind(t.Context(), func(context.Context) error { return errors.New("fixture exec") })
	must.NoErr(t, err)
	defer stop()
	tool := &continuationTool{}
	registry := NewToolRegistry()
	registry.Register(tool)
	e := NewEngine(mockprovider.NewMockProvider("source").AddError(cyberRefusal("source", "blocked")), registry)
	e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
		return &RefusalHandoverTarget{Provider: &continuationProvider{}, Model: "target"}, nil
	})
	e.SetResponseCompletedCallback(func(context.Context, int, core.Message, core.TurnMetrics) error { c.Request(); return nil })
	stream, err := e.Stream(ctx, core.Request{Model: "initial", Messages: []core.Message{core.UserText("run")}, Tools: []core.ToolSpec{tool.Spec()}, MaxTurns: 4})
	must.NoErr(t, err)
	checkpoint := readSuspension(t, stream)
	raw, err := json.Marshal(checkpoint)
	must.NoErr(t, err)
	var saved core.Continuation
	must.NoErr(t, json.Unmarshal(raw, &saved))
	refused := cyberRefusal("target", "second refusal")
	restored := NewEngine(mockprovider.NewMockProvider("target").AddError(refused), registry)
	calls := 0
	restored.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
		calls++
		return nil, nil
	})
	next, err := restored.Stream(t.Context(), core.Request{Resume: &saved})
	must.NoErr(t, err)
	_, err = collectAllEvents(t, next)
	if !errors.Is(err, refused) || calls != 0 || tool.calls.Load() != 1 {
		t.Fatalf("err=%v, second handovers=%d, tool calls=%d", err, calls, tool.calls.Load())
	}
}

func TestRefusalHandoverOnLaterTurnStripsOnlyEarlierReplay(t *testing.T) {
	replay := func(id string) core.Message {
		return core.Message{Role: core.RoleAssistant, Parts: []core.Part{{Type: core.PartProviderReplay, ProviderReplay: &core.ProviderReplayItem{Raw: json.RawMessage(`{"id":"` + id + `"}`)}}}}
	}
	marker := core.ModelSwapEventMessage(core.ModelSwapMarker{Status: core.ModelSwapSucceeded, Refusal: &core.RefusalDetails{Code: "invalid_prompt"}})
	messages := []core.Message{core.UserText("first"), replay("source"), marker, core.AssistantText("first answer"), replay("target"), core.UserText("next")}
	target := mockprovider.NewMockProvider("target").AddTextResponse("answer")
	stream, err := NewEngine(target, nil).Stream(t.Context(), core.Request{Model: "target-model", Messages: messages})
	must.NoErr(t, err)
	_, err = collectAllEvents(t, stream)
	must.NoErr(t, err)
	got := target.RecordedRequests()[0].Messages
	if len(got) != 4 || got[2].Parts[0].ProviderReplay == nil || string(got[2].Parts[0].ProviderReplay.Raw) != `{"id":"target"}` || messages[1].Parts[0].ProviderReplay == nil || messages[2].Role != core.RoleEvent {
		t.Fatalf("request history: %+v", got)
	}
}

type failingTargetPlanner struct{ recordingPlanner }

func (p *failingTargetPlanner) BeginRun(ctx context.Context, provider core.Provider, req *core.Request, id string) (string, error) {
	if provider.Name() == "target" {
		return "", errors.New("planner failed")
	}
	return p.recordingPlanner.BeginRun(ctx, provider, req, id)
}
func TestRefusalHandoverShowsCommittedSwitchEvenWhenPlannerFails(t *testing.T) {
	e := NewEngine(mockprovider.NewMockProvider("source").AddError(cyberRefusal("source", "blocked")), nil)
	target := mockprovider.NewMockProvider("target")
	e.SetToolSurfacePlanner(&failingTargetPlanner{})
	e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
		return &RefusalHandoverTarget{Provider: target, Model: "b"}, nil
	})
	stream, err := e.Stream(t.Context(), core.Request{Model: "a", Messages: []core.Message{core.UserText("question")}, EnableToolDiscovery: true})
	must.NoErr(t, err)
	events, err := collectAllEvents(t, stream)
	switches := 0
	for _, event := range events {
		if event.Type == core.EventModelSwitch && event.Provider == "target" {
			switches++
		}
	}
	if err == nil || switches != 1 || len(target.RecordedRequests()) != 0 || e.Provider() != target {
		t.Fatalf("err=%v switches=%d", err, switches)
	}
}
