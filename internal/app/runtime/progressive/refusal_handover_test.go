package progressive

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

type refusalFirstProvider struct {
	*mockprovider.MockProvider
	refused     bool
	partialText string
	refusal     *core.RefusalError
}

func (p *refusalFirstProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	if p.refused {
		return p.MockProvider.Stream(ctx, req)
	}
	p.refused = true
	return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
		if p.partialText != "" {
			if err := send.Send(core.Event{Type: core.EventTextDelta, Text: p.partialText}); err != nil {
				return err
			}
		}
		return p.refusal
	}), nil
}

func TestRunSessionRefusalHandoverUpdatesSubsequentPassesAndFinalization(t *testing.T) {
	src := &refusalFirstProvider{
		MockProvider: mockprovider.NewMockProvider("openai").WithCapabilities(core.Capabilities{
			ToolCalls:          true,
			SupportsToolChoice: true,
		}),
		partialText: "discarded partial ",
		refusal:     &core.RefusalError{Provider: "openai", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "flagged"},
	}
	dst := mockprovider.NewMockProvider("anthropic").WithCapabilities(core.Capabilities{
		ToolCalls:          true,
		SupportsToolChoice: false,
	})
	dst.AddToolCall("progress-1", "update_progress", map[string]any{
		"state":   map[string]any{"step": "target-draft"},
		"reason":  "milestone",
		"message": "saved after handover",
	})
	dst.AddTextResponse("working answer")
	dst.AddTurn(mockprovider.MockTurn{
		Text: "final prose",
		ToolCalls: []core.ToolCall{{
			ID:        "final-1",
			Name:      "finalize_progress",
			Arguments: json.RawMessage(`{"state":{"step":"final"},"final":true,"reason":"finalize"}`),
		}},
	})
	dst.AddTextResponse("final prose")

	eng := engine.NewEngine(src, nil)
	var switches []engine.RuntimeSwitch
	eng.SetRuntimeSwitchCallback(func(_ context.Context, change engine.RuntimeSwitch) error {
		switches = append(switches, change)
		return nil
	})
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "anthropic",
			Model:       "claude-opus-4-6",
		}, nil
	})

	var sawModelSwitch bool
	priorReplay := core.Message{
		Role: core.RoleAssistant,
		Parts: []core.Part{
			{Type: core.PartText, Text: "earlier"},
			{Type: core.PartProviderReplay, ProviderReplay: &core.ProviderReplayItem{Raw: json.RawMessage(`{"id":"rs_old"}`)}},
		},
	}
	result, err := RunSession(t.Context(), eng, core.Request{
		Model:          "gpt-6.3-astra",
		ServiceTier:    "fast",
		ServiceTierSet: true,
		Messages:       []core.Message{core.UserText("Investigate"), priorReplay, core.UserText("Continue")},
		MaxTurns:       8,
		ToolChoice:     core.ToolChoice{Mode: core.ToolChoiceAuto},
	}, RunOptions{
		ForceNamedFinalization: true,
		OnEvent: func(ev core.Event) error {
			if ev.Type == core.EventModelSwitch && ev.Refusal != nil {
				sawModelSwitch = true
			}
			return nil
		},
	})
	must.NoErr(t, err, "RunSession")

	if !result.Finalized || result.FinalResponse != "final prose" {
		t.Fatalf("result = %+v, want finalized final prose", result)
	}
	if !sawModelSwitch {
		t.Fatal("expected EventModelSwitch forwarded through OnEvent")
	}
	if len(switches) != 1 || switches[0].Provider != "anthropic" || switches[0].Model != "claude-opus-4-6" {
		t.Fatalf("runtime switches = %+v, want 1 handover to anthropic:claude-opus-4-6", switches)
	}

	reqs := dst.RecordedRequests()
	if len(reqs) < 3 {
		t.Fatalf("target requests = %d, want >= 3 (pass + finalization)", len(reqs))
	}
	finalReq := reqs[len(reqs)-2]
	if finalReq.Model != "claude-opus-4-6" {
		t.Fatalf("finalization req.Model = %q, want claude-opus-4-6", finalReq.Model)
	}
	if finalReq.ServiceTier != "" || finalReq.ServiceTierSet {
		t.Fatalf("finalization carried over old service tier: %q (%v)", finalReq.ServiceTier, finalReq.ServiceTierSet)
	}
	if finalReq.ToolChoice.Mode != core.ToolChoiceAuto {
		t.Fatalf("finalization ToolChoice = %+v, want auto when target lacks SupportsToolChoice", finalReq.ToolChoice)
	}
	for _, msg := range finalReq.Messages {
		for _, part := range msg.Parts {
			if part.Type == core.PartProviderReplay {
				t.Fatalf("finalization request leaked foreign ProviderReplay part: %+v", msg)
			}
		}
	}
}

func TestRunSessionAllowsAtMostOneRefusalHandoverAcrossPasses(t *testing.T) {
	src := &refusalFirstProvider{
		MockProvider: mockprovider.NewMockProvider("openai").WithCapabilities(core.Capabilities{ToolCalls: true}),
		refusal:      &core.RefusalError{Provider: "openai", Type: core.RefusalTypeCyber, Explanation: "first"},
	}
	dst := mockprovider.NewMockProvider("anthropic").WithCapabilities(core.Capabilities{ToolCalls: true})
	// Pass 1 succeeds with a progress commit so StopWhenTimeout triggers Pass 2.
	dst.AddToolCall("p1", "update_progress", map[string]any{
		"state":  map[string]any{"step": 1},
		"reason": "milestone",
	})
	dst.AddTextResponse("pass 1 done")
	// Pass 2 on the target also refuses.
	secondRefusal := &core.RefusalError{Provider: "anthropic", Type: core.RefusalTypePolicy, Explanation: "second"}
	dst.AddError(secondRefusal)

	eng := engine.NewEngine(src, nil)
	handoverCalls := 0
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		handoverCalls++
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "anthropic",
			Model:       "claude-opus-4-6",
		}, nil
	})

	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()

	_, err := RunSession(ctx, eng, core.Request{
		Model:    "gpt-6.3-astra",
		Messages: []core.Message{core.UserText("Investigate")},
		MaxTurns: 6,
	}, RunOptions{StopWhen: StopWhenTimeout})
	var gotRefusal *core.RefusalError
	if !errors.As(err, &gotRefusal) || gotRefusal.Provider != "anthropic" {
		t.Fatalf("RunSession err = %v, want second anthropic refusal", err)
	}
	if handoverCalls != 1 {
		t.Fatalf("handoverCalls = %d, want 1 across passes", handoverCalls)
	}
	// Verify original resolver was restored on engine after RunSession exited.
	if eng.RefusalHandover() == nil {
		t.Fatal("expected original refusal handover resolver restored after RunSession")
	}
}
