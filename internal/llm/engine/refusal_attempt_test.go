package engine

import (
	"context"
	"errors"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestRefusalKeepsCommittedProviderAttempt(t *testing.T) {
	for _, tc := range []struct {
		name            string
		loop, discovery bool
	}{
		{"simple activity", false, false}, {"agentic activity", true, false},
		{"simple discovery", false, true}, {"agentic discovery", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			refusal := cyberRefusal("source", "blocked")
			work := core.Event{Type: core.EventToolActivity, ToolActivity: &core.ToolActivity{ID: "search", Name: core.WebSearchToolName, Status: core.ToolActivityCompleted}}
			if tc.discovery {
				work = core.Event{Type: core.EventDiscoveryCall, DiscoveryCall: &core.ToolDiscoveryCall{ID: "discover", Arguments: []byte(`{}`)}}
			}
			src := &handoverTestProvider{key: "source", name: "source", caps: core.Capabilities{ToolCalls: tc.loop, NativeWebSearch: true, NativeWebFetch: true}, steps: []handoverScriptedStep{{stream: func(context.Context, core.Request) core.Stream {
				return &handoverEventStream{events: []core.Event{{Type: core.EventTextDelta, Text: "draft"}, work, {Type: core.EventError, Err: refusal}}}
			}}}}
			dst := &handoverTestProvider{key: "target", name: "target"}
			e := NewEngine(src, nil)
			req := core.Request{Model: "source", Messages: []core.Message{core.UserText("test")}, Search: true, MaxTurns: 2}
			if tc.loop {
				e.SetToolSurfacePlanner(&recordingPlanner{})
				req.EnableToolDiscovery = true
				req.NativeToolDiscovery = &core.NativeToolDiscoveryRequest{}
			}
			e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
				t.Error("resolved a replacement after committed work")
				return &RefusalHandoverTarget{Provider: dst}, nil
			})
			stream, err := e.Stream(t.Context(), req)
			must.NoErr(t, err)
			events, err := collectAllEvents(t, stream)
			if !errors.Is(err, refusal) {
				t.Errorf("got %v, want original refusal", err)
			}
			if len(src.capturedRequests()) != 1 || len(dst.capturedRequests()) != 0 || e.currentProvider() != src {
				t.Error("committed request replayed or provider changed")
			}
			discovered := false
			for _, ev := range events {
				switch ev.Type {
				case core.EventDiscoveryOutput:
					discovered = true
				case core.EventAttemptDiscard, core.EventModelSwitch, core.EventRetry:
					t.Errorf("unexpected event %v", ev.Type)
				}
			}
			if tc.discovery && tc.loop && !discovered {
				t.Fatal("missing committed discovery output")
			}
		})
	}
}

func TestRefusalRevalidatesForcedChoicesOnFollowup(t *testing.T) {
	for _, tc := range []struct {
		name  string
		turns int
		last  string
	}{
		{"saved retry", 3, ""}, {"removed final", 2, core.ReadURLToolName}, {"available final", 2, "read_note"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := NewToolRegistry()
			note := &handoverCountingTool{name: "read_note"}
			must.NoErr(t, reg.Register(note))
			must.NoErr(t, reg.Register(&handoverCountingTool{name: core.ReadURLToolName}))
			must.NoErr(t, reg.Register(&handoverCountingTool{name: core.WebSearchToolName}))
			caps := core.Capabilities{ToolCalls: true, SupportsToolChoice: true}
			// Ignore the first force, then refuse on the forced retry.
			src := &handoverTestProvider{key: "source", name: "source", caps: caps, steps: []handoverScriptedStep{{}, {openErr: cyberRefusal("source", "blocked")}}}
			caps.NativeWebSearch, caps.NativeWebFetch = true, true
			dst := &handoverTestProvider{key: "target", name: "target", caps: caps}
			e := NewEngine(src, reg)
			e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
				return &RefusalHandoverTarget{Provider: dst, Model: "target"}, nil
			})
			req := core.Request{Model: "source", Messages: []core.Message{core.UserText("test")}, Search: true, Tools: []core.ToolSpec{note.Spec()}, MaxTurns: tc.turns,
				ToolChoice: core.ToolChoice{Mode: core.ToolChoiceName, Name: core.ReadURLToolName}}
			if tc.last != "" {
				req.LastTurnToolChoice = &core.ToolChoice{Mode: core.ToolChoiceName, Name: tc.last}
			}
			stream, err := e.Stream(t.Context(), req)
			must.NoErr(t, err)
			_, err = collectAllEvents(t, stream)
			must.NoErr(t, err)
			calls := dst.capturedRequests()
			if len(calls) != 1 || !hasToolNamed(calls[0].Tools, note.name) || hasToolNamed(calls[0].Tools, core.ReadURLToolName) {
				t.Fatalf("unexpected replacement requests: %+v", calls)
			}
			got := calls[0]
			if tc.last == note.name {
				if got.ToolChoice != *req.LastTurnToolChoice {
					t.Errorf("available final force lost: %+v", got.ToolChoice)
				}
			} else if got.ToolChoice.Mode == core.ToolChoiceName || got.LastTurnToolChoice != nil {
				t.Errorf("unavailable force restored: current=%+v final=%+v", got.ToolChoice, got.LastTurnToolChoice)
			}
		})
	}
}

type scratchpadProviderError []string

func (scratchpadProviderError) Error() string { return "provider error" }

func TestSimpleScratchpadReturnsNonComparableProviderError(t *testing.T) {
	src := &handoverTestProvider{steps: []handoverScriptedStep{{stream: func(context.Context, core.Request) core.Stream {
		return &handoverEventStream{recvErr: scratchpadProviderError{"detail"}}
	}}}}
	err := NewEngine(src, nil).runSimpleScratchpad(t.Context(), core.Request{Messages: []core.Message{core.UserText("test")}}, corestream.NewSender(t.Context(), nil))
	var got scratchpadProviderError
	if !errors.As(err, &got) || len(got) != 1 || got[0] != "detail" {
		t.Fatalf("expected original provider error, got %v", err)
	}
}
