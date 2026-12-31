package engine

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine/refusalhandover"
	"github.com/term-llm/term-llm/internal/restart"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/usage"
)

type handoverScriptedStep struct {
	openErr error
	stream  func(ctx context.Context, req core.Request) core.Stream
}

type handoverTestProvider struct {
	mu              sync.Mutex
	key             string
	name            string
	caps            core.Capabilities
	steps           []handoverScriptedStep
	requests        []core.Request
	turnCleanups    atomic.Int32
	mcpCleanups     atomic.Int32
	inlineFlushes   atomic.Int32
	reloadFlushes   atomic.Int32
	onReloadFlush   func()
	toolExecutorSet atomic.Int32
	toolExecutor    func(ctx context.Context, name string, args json.RawMessage) (core.ToolOutput, error)
}

func (p *handoverTestProvider) Name() string                    { return p.name }
func (p *handoverTestProvider) Credential() string              { return "test-cred" }
func (p *handoverTestProvider) Capabilities() core.Capabilities { return p.caps }
func (p *handoverTestProvider) ConfiguredProviderKey() string   { return p.key }
func (p *handoverTestProvider) CleanupTurn()                    { p.turnCleanups.Add(1) }
func (p *handoverTestProvider) CleanupMCP()                     { p.mcpCleanups.Add(1) }
func (p *handoverTestProvider) RequestInlineFlush()             { p.inlineFlushes.Add(1) }
func (p *handoverTestProvider) SupportsInlineFlush() bool       { return p.caps.InlineToolLoop }
func (p *handoverTestProvider) ClearInlineFlush()               {}
func (p *handoverTestProvider) RequestReloadFlush() {
	p.reloadFlushes.Add(1)
	if p.onReloadFlush != nil {
		p.onReloadFlush()
	}
}
func (p *handoverTestProvider) SetToolExecutor(fn func(ctx context.Context, name string, args json.RawMessage) (core.ToolOutput, error)) {
	p.mu.Lock()
	p.toolExecutor = fn
	p.mu.Unlock()
	p.toolExecutorSet.Add(1)
}

func (p *handoverTestProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	p.mu.Lock()
	p.requests = append(p.requests, req)
	idx := len(p.requests) - 1
	var step handoverScriptedStep
	if idx < len(p.steps) {
		step = p.steps[idx]
	}
	p.mu.Unlock()
	if step.openErr != nil {
		return nil, step.openErr
	}
	if step.stream != nil {
		return step.stream(ctx, req), nil
	}
	return corestream.New(ctx, func(ctx context.Context, send corestream.Sender) error {
		return send.Send(core.Event{Type: core.EventDone})
	}), nil
}

func (p *handoverTestProvider) capturedRequests() []core.Request {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]core.Request(nil), p.requests...)
}

type handoverEventStream struct {
	events  []core.Event
	recvErr error
	idx     int
}

func (s *handoverEventStream) Recv() (core.Event, error) {
	if s.idx < len(s.events) {
		ev := s.events[s.idx]
		s.idx++
		return ev, nil
	}
	if s.recvErr != nil {
		err := s.recvErr
		s.recvErr = nil
		return core.Event{}, err
	}
	return core.Event{}, io.EOF
}

func (s *handoverEventStream) Close() error { return nil }

type handoverCountingTool struct {
	name  string
	calls atomic.Int32
	out   string
}

func (t *handoverCountingTool) Spec() core.ToolSpec {
	return core.ToolSpec{
		Name:        t.name,
		Description: "counting test tool",
		Schema:      map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "string"}}},
	}
}

func (t *handoverCountingTool) Execute(_ context.Context, _ json.RawMessage) (core.ToolOutput, error) {
	t.calls.Add(1)
	return core.TextOutput(t.out), nil
}

func (t *handoverCountingTool) Preview(json.RawMessage) string { return t.name }

type recordingPlanner struct {
	mu             sync.Mutex
	beginProviders []string
	endRuns        []string
	prepareCalls   int
	fallbackCalls  int
}

func (p *recordingPlanner) BeginRun(_ context.Context, provider core.Provider, req *core.Request, _ string) (string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.beginProviders = append(p.beginProviders, configuredProviderKey(provider))
	req.ToolDiscoveryNotice = "planner:" + configuredProviderKey(provider)
	return "", nil
}

func (p *recordingPlanner) PrepareTurn(_ context.Context, _ core.Provider, _ *core.Request, _ string, _, _ int) (string, error) {
	p.mu.Lock()
	p.prepareCalls++
	p.mu.Unlock()
	return "", nil
}

func (p *recordingPlanner) EndRun(runID string) {
	p.mu.Lock()
	p.endRuns = append(p.endRuns, runID)
	p.mu.Unlock()
}

func (p *recordingPlanner) CanActivateDeferredTool(string) bool { return false }
func (p *recordingPlanner) AllowsPlannerTool(string, string) bool {
	return false
}
func (p *recordingPlanner) ResetSession(string)                 {}
func (p *recordingPlanner) ToolExecuted(string, string, string) {}
func (p *recordingPlanner) ResolveProviderToolCall(_ string, call core.ToolCall) (core.ToolCall, error) {
	return call, nil
}
func (p *recordingPlanner) ResolveNativeToolDiscovery(context.Context, string, core.ToolDiscoveryCall) (core.ToolDiscoveryOutput, error) {
	return core.ToolDiscoveryOutput{}, nil
}
func (p *recordingPlanner) FallbackNativeToolDiscovery(string, error, bool) (bool, string) {
	p.mu.Lock()
	p.fallbackCalls++
	p.mu.Unlock()
	return true, "should not run on refusal"
}

func collectAllEvents(t *testing.T, stream core.Stream) ([]core.Event, error) {
	t.Helper()
	defer stream.Close()
	var events []core.Event
	for {
		ev, err := stream.Recv()
		if err == io.EOF {
			return events, nil
		}
		if err != nil {
			return events, err
		}
		events = append(events, ev)
		if ev.Type == core.EventError {
			return events, ev.Err
		}
	}
}

func cyberRefusal(provider, msg string) *core.RefusalError {
	return &core.RefusalError{
		Provider:    provider,
		Type:        core.RefusalTypeCyber,
		Code:        "cyber_policy",
		Explanation: msg,
	}
}

func TestRefusalHandoverFirstRequestAllFailurePaths(t *testing.T) {
	refusal := cyberRefusal("openai", "blocked by cyber policy")
	cases := []struct {
		name              string
		simplePath        bool
		step              handoverScriptedStep
		expectDiscard     bool
		expectTextDropped bool
	}{
		{
			name:          "loop provider open error",
			step:          handoverScriptedStep{openErr: refusal},
			expectDiscard: false,
		},
		{
			name: "loop receive error wrapped in ReplayUnsafeError after partial text",
			step: handoverScriptedStep{stream: func(context.Context, core.Request) core.Stream {
				return &handoverEventStream{
					events: []core.Event{
						{Type: core.EventReasoningDelta, Text: "thinking..."},
						{Type: core.EventTextDelta, Text: "partial before refusal"},
					},
					recvErr: &corestream.ReplayUnsafeError{Err: refusal},
				}
			}},
			expectDiscard:     true,
			expectTextDropped: true,
		},
		{
			name: "loop error event after partial text",
			step: handoverScriptedStep{stream: func(context.Context, core.Request) core.Stream {
				return &handoverEventStream{
					events: []core.Event{
						{Type: core.EventTextDelta, Text: "abandoned text"},
						{Type: core.EventError, Err: refusal},
					},
				}
			}},
			expectDiscard:     true,
			expectTextDropped: true,
		},
		{
			name:          "simple path provider open error",
			simplePath:    true,
			step:          handoverScriptedStep{openErr: refusal},
			expectDiscard: false,
		},
		{
			name:       "simple path stream failure after partial text",
			simplePath: true,
			step: handoverScriptedStep{stream: func(context.Context, core.Request) core.Stream {
				return &handoverEventStream{
					events: []core.Event{
						{Type: core.EventTextDelta, Text: "simple partial"},
						{Type: core.EventError, Err: refusal},
					},
				}
			}},
			expectDiscard:     true,
			expectTextDropped: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			caps := core.Capabilities{ToolCalls: !tc.simplePath}
			src := &handoverTestProvider{key: "openai", name: "openai", caps: caps, steps: []handoverScriptedStep{tc.step}}
			var orderMu sync.Mutex
			var order []string
			record := func(step string) {
				orderMu.Lock()
				order = append(order, step)
				orderMu.Unlock()
			}
			dst := &handoverTestProvider{
				key: "anthropic", name: "anthropic", caps: caps,
				steps: []handoverScriptedStep{
					{stream: func(context.Context, core.Request) core.Stream {
						record("target_stream")
						return &handoverEventStream{events: []core.Event{
							{Type: core.EventTextDelta, Text: "continued on target"},
							{Type: core.EventDone},
						}}
					}},
					{stream: func(context.Context, core.Request) core.Stream {
						return &handoverEventStream{events: []core.Event{
							{Type: core.EventTextDelta, Text: "second turn on target"},
							{Type: core.EventDone},
						}}
					}},
				},
			}

			reg := NewToolRegistry()
			tool := &handoverCountingTool{name: "read_note", out: "ok"}
			must.NoErr(t, reg.Register(tool))
			e := NewEngine(src, reg)

			var switches []RuntimeSwitch
			e.SetRuntimeSwitchCallback(func(_ context.Context, change RuntimeSwitch) error {
				record("switch_callback")
				switches = append(switches, change)
				return nil
			})
			e.SetRefusalHandover(func(_ context.Context, provider, model string, got *core.RefusalError) (*RefusalHandoverTarget, error) {
				record("build_target")
				if provider != "openai" || model != "gpt-6.3-astra" || got.Type != core.RefusalTypeCyber || got.Code != "cyber_policy" {
					t.Errorf("unexpected resolver args: provider=%q model=%q refusal=%+v", provider, model, got)
				}
				return &RefusalHandoverTarget{
					Provider:    dst,
					ProviderKey: "anthropic",
					Model:       "claude-sonnet-4-6",
				}, nil
			})

			req := core.Request{
				Model:    "gpt-6.3-astra",
				Messages: []core.Message{core.UserText("audit my parser")},
				MaxTurns: 1, // Handover retry must not consume an agentic turn.
			}
			if !tc.simplePath {
				req.Tools = []core.ToolSpec{tool.Spec()}
			}

			stream, err := e.Stream(context.Background(), req)
			must.NoErr(t, err)
			events, err := collectAllEvents(t, stream)
			must.NoErr(t, err)

			// Verify callback and target ordering.
			wantOrder := []string{"build_target", "switch_callback", "target_stream"}
			if !slices.Equal(order, wantOrder) {
				t.Fatalf("order = %v, want %v", order, wantOrder)
			}

			// Verify event ordering: optional EventAttemptDiscard before EventModelSwitch before target text.
			discardIdx, switchIdx, targetTextIdx := -1, -1, -1
			var switchEv core.Event
			for i, ev := range events {
				switch ev.Type {
				case core.EventAttemptDiscard:
					if discardIdx < 0 {
						discardIdx = i
					}
				case core.EventModelSwitch:
					switchIdx = i
					switchEv = ev
				case core.EventTextDelta:
					if ev.Text == "continued on target" {
						targetTextIdx = i
					}
				}
			}
			if tc.expectDiscard && discardIdx < 0 {
				t.Fatalf("expected EventAttemptDiscard, got events=%+v", events)
			}
			if !tc.expectDiscard && discardIdx >= 0 {
				t.Fatalf("unexpected EventAttemptDiscard at %d", discardIdx)
			}
			if switchIdx < 0 || targetTextIdx < 0 {
				t.Fatalf("missing switch (%d) or target text (%d) in events=%+v", switchIdx, targetTextIdx, events)
			}
			if tc.expectDiscard && !(discardIdx < switchIdx && switchIdx < targetTextIdx) {
				t.Fatalf("event order wrong: discard=%d switch=%d targetText=%d", discardIdx, switchIdx, targetTextIdx)
			}
			if switchEv.PreviousProvider != "openai" || switchEv.PreviousModel != "gpt-6.3-astra" ||
				switchEv.Provider != "anthropic" || switchEv.Model != "claude-sonnet-4-6" ||
				switchEv.Refusal == nil || switchEv.Refusal.Type != core.RefusalTypeCyber || switchEv.Refusal.Code != "cyber_policy" {
				t.Fatalf("unexpected EventModelSwitch: %+v", switchEv)
			}
			if len(switches) != 1 || switches[0].PreviousProvider != "openai" || switches[0].Provider != "anthropic" ||
				switches[0].Model != "claude-sonnet-4-6" || switches[0].Refusal == nil || switches[0].Refusal.Code != "cyber_policy" {
				t.Fatalf("unexpected RuntimeSwitch callbacks: %+v", switches)
			}

			// Verify cleanup ran on old provider and new provider.
			if src.turnCleanups.Load() != 1 || src.mcpCleanups.Load() != 1 {
				t.Fatalf("old provider cleanup turn=%d mcp=%d, want 1/1", src.turnCleanups.Load(), src.mcpCleanups.Load())
			}
			if dst.turnCleanups.Load() != 1 {
				t.Fatalf("new provider turn cleanup = %d, want 1", dst.turnCleanups.Load())
			}

			// Engine stays on target for the next run.
			if e.Provider() != dst {
				t.Fatalf("engine provider after handover = %v, want dst", e.Provider())
			}
			nextStream, err := e.Stream(context.Background(), core.Request{
				Model:    "claude-sonnet-4-6",
				Messages: []core.Message{core.UserText("follow up")},
			})
			must.NoErr(t, err)
			nextEvents, err := collectAllEvents(t, nextStream)
			must.NoErr(t, err)
			if !slices.ContainsFunc(nextEvents, func(ev core.Event) bool {
				return ev.Type == core.EventTextDelta && ev.Text == "second turn on target"
			}) {
				t.Fatalf("follow-up run did not use target: %+v", nextEvents)
			}
		})
	}
}

func TestRefusalHandoverAfterCompletedToolResultsAndRecoveredToolWork(t *testing.T) {
	t.Run("after completed tool results tools run once and target receives them", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "secret-note-contents"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "call_1", Name: "read_note", Arguments: json.RawMessage(`{"x":"1"}`)}},
						{Type: core.EventDone},
					}}
				}},
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "starting analysis"},
						{Type: core.EventError, Err: cyberRefusal("openai", "cyber blocked")},
					}}
				}},
			},
		}
		dst := &handoverTestProvider{
			key: "anthropic", name: "anthropic", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "final answer from target"},
						{Type: core.EventDone},
					}}
				}},
			},
		}

		e := NewEngine(src, reg)
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("read the note")},
			Tools:    []core.ToolSpec{tool.Spec()},
			MaxTurns: 2,
		})
		must.NoErr(t, err)
		events, err := collectAllEvents(t, stream)
		must.NoErr(t, err)

		if tool.calls.Load() != 1 {
			t.Fatalf("tool executions = %d, want 1", tool.calls.Load())
		}
		dstReqs := dst.capturedRequests()
		if len(dstReqs) != 1 {
			t.Fatalf("target requests = %d, want 1", len(dstReqs))
		}
		var sawCall, sawResult bool
		for _, msg := range dstReqs[0].Messages {
			for _, part := range msg.Parts {
				if part.Type == core.PartToolCall && part.ToolCall != nil && part.ToolCall.ID == "call_1" {
					sawCall = true
				}
				if part.Type == core.PartToolResult && part.ToolResult != nil && part.ToolResult.ID == "call_1" && part.ToolResult.Content == "secret-note-contents" {
					sawResult = true
				}
			}
		}
		if !sawCall || !sawResult {
			t.Fatalf("target did not receive prior tool call (%v) and tool result (%v): %+v", sawCall, sawResult, dstReqs[0].Messages)
		}
		if !slices.ContainsFunc(events, func(ev core.Event) bool {
			return ev.Type == core.EventTextDelta && ev.Text == "final answer from target"
		}) {
			t.Fatalf("missing final answer from target: %+v", events)
		}
	})

	t.Run("after recovered committed tool work next turn refusal still hands over", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "recovered-output"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					// Emit tool call, then drop stream so engine recovers committed tool work.
					return &handoverEventStream{
						events:  []core.Event{{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "call_rec", Name: "read_note", Arguments: json.RawMessage(`{}`)}}},
						recvErr: &corestream.StreamIncompleteError{Transport: "sse", Terminal: "completion"},
					}
				}},
				{stream: func(context.Context, core.Request) core.Stream {
					// Next turn refuses via recv error — must NOT be blocked by recoveredToolWork early return.
					return &handoverEventStream{recvErr: cyberRefusal("openai", "cyber blocked")}
				}},
			},
		}
		dst := &handoverTestProvider{
			key: "anthropic", name: "anthropic", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "done after recovery"},
						{Type: core.EventDone},
					}}
				}},
			},
		}

		e := NewEngine(src, reg)
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("go")},
			Tools:    []core.ToolSpec{tool.Spec()},
			MaxTurns: 3,
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		must.NoErr(t, err)
		if tool.calls.Load() != 1 {
			t.Fatalf("tool executions = %d, want 1", tool.calls.Load())
		}
		if len(dst.capturedRequests()) != 1 {
			t.Fatalf("expected target to run after recovered tool work, got %d requests", len(dst.capturedRequests()))
		}
	})

	t.Run("same turn with async tool call blocks handover", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "ok"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "call_same", Name: "read_note", Arguments: json.RawMessage(`{}`)}},
						{Type: core.EventError, Err: cyberRefusal("openai", "refused after tool call")},
					}}
				}},
			},
		}

		e := NewEngine(src, reg)
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("go")},
			Tools:    []core.ToolSpec{tool.Spec()},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var refusal *core.RefusalError
		if !errors.As(err, &refusal) {
			t.Fatalf("expected refusal error, got %v", err)
		}
		if called {
			t.Fatal("handover resolver must not be called after a tool call in the same turn")
		}
		if e.Provider() != src {
			t.Fatal("engine provider changed despite blocked handover")
		}
	})

	t.Run("same turn with synchronous inline tool blocks handover", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "sync-ok"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		src := &handoverTestProvider{
			key: "claude-bin", name: "claude-bin", caps: core.Capabilities{ToolCalls: true, InlineToolLoop: true},
			steps: []handoverScriptedStep{
				{stream: func(ctx context.Context, _ core.Request) core.Stream {
					return corestream.New(ctx, func(ctx context.Context, send corestream.Sender) error {
						respCh := make(chan core.ToolExecutionResponse, 1)
						if err := send.Send(core.Event{
							Type:         core.EventToolCall,
							Tool:         &core.ToolCall{ID: "sync_1", Name: "read_note", Arguments: json.RawMessage(`{}`)},
							ToolResponse: respCh,
						}); err != nil {
							return err
						}
						<-respCh
						return cyberRefusal("claude-bin", "refused after sync tool")
					})
				}},
			},
		}

		e := NewEngine(src, reg)
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "opus",
			Messages: []core.Message{core.UserText("go")},
			Tools:    []core.ToolSpec{tool.Spec()},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var refusal *core.RefusalError
		if !errors.As(err, &refusal) {
			t.Fatalf("expected refusal error, got %v", err)
		}
		if called {
			t.Fatal("handover resolver must not be called after synchronous tool dispatch")
		}
		if tool.calls.Load() != 1 {
			t.Fatalf("sync tool executions = %d, want 1", tool.calls.Load())
		}
	})
}

func TestRefusalHandoverErrorAndBoundaryCases(t *testing.T) {
	t.Run("target also refuses stops after one handover and stays on target", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "first refusal")}},
		}
		dstRefusal := &core.RefusalError{Provider: "anthropic", Type: core.RefusalTypeCyber, Code: "refusal", Explanation: "target refused too"}
		dst := &handoverTestProvider{
			key: "anthropic", name: "anthropic", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: dstRefusal}},
		}

		e := NewEngine(src, nil)
		resolverCalls := 0
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			resolverCalls++
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("hi")},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var got *core.RefusalError
		if !errors.As(err, &got) || got.Provider != "anthropic" {
			t.Fatalf("expected target refusal error, got %v", err)
		}
		if resolverCalls != 1 {
			t.Fatalf("resolverCalls = %d, want 1", resolverCalls)
		}
		if e.Provider() != dst {
			t.Fatal("engine must stay on target after target refuses")
		}
	})

	t.Run("target build error wraps both refusal and build failure leaving engine unchanged", func(t *testing.T) {
		srcRefusal := cyberRefusal("openai", "first refusal")
		buildErr := errors.New("missing ANTHROPIC_API_KEY")
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{stream: func(context.Context, core.Request) core.Stream {
				return &handoverEventStream{events: []core.Event{
					{Type: core.EventTextDelta, Text: "partial"},
					{Type: core.EventError, Err: srcRefusal},
				}}
			}}},
		}

		e := NewEngine(src, nil)
		cbCalled := false
		e.SetRuntimeSwitchCallback(func(context.Context, RuntimeSwitch) error {
			cbCalled = true
			return nil
		})
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return nil, buildErr
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("hi")},
		})
		must.NoErr(t, err)
		events, err := collectAllEvents(t, stream)
		var gotRefusal *core.RefusalError
		if !errors.As(err, &gotRefusal) || !errors.Is(err, buildErr) {
			t.Fatalf("error must wrap both refusal and buildErr, got %v", err)
		}
		if cbCalled {
			t.Fatal("runtime switch callback must not be called on build failure")
		}
		for _, ev := range events {
			if ev.Type == core.EventAttemptDiscard || ev.Type == core.EventModelSwitch {
				t.Fatalf("unexpected %s event on build failure", ev.Type)
			}
		}
		if e.Provider() != src {
			t.Fatal("engine provider must remain unchanged on build failure")
		}
	})

	t.Run("runtime switch callback error aborts switch and cleans up target", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
		}
		dst := &handoverTestProvider{key: "anthropic", name: "anthropic", caps: core.Capabilities{ToolCalls: true}}
		cbErr := errors.New("db write failed")

		e := NewEngine(src, nil)
		e.SetRuntimeSwitchCallback(func(context.Context, RuntimeSwitch) error { return cbErr })
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("hi")},
		})
		must.NoErr(t, err)
		events, err := collectAllEvents(t, stream)
		if !errors.Is(err, cbErr) {
			t.Fatalf("expected callback error, got %v", err)
		}
		if e.Provider() != src {
			t.Fatal("engine must not switch when RuntimeSwitchCallback fails")
		}
		if dst.mcpCleanups.Load() != 1 {
			t.Fatalf("aborted target CleanupMCP = %d, want 1", dst.mcpCleanups.Load())
		}
		for _, ev := range events {
			if ev.Type == core.EventModelSwitch {
				t.Fatal("EventModelSwitch must not be emitted when RuntimeSwitchCallback fails")
			}
		}
	})

	t.Run("no matching key returns nil target and preserves refusal", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "no route")}},
		}
		e := NewEngine(src, nil)
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return nil, nil
		})
		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("hi")},
		})
		must.NoErr(t, err)
		events, err := collectAllEvents(t, stream)
		var got *core.RefusalError
		if !errors.As(err, &got) || got.Code != "cyber_policy" {
			t.Fatalf("expected original refusal, got %v", err)
		}
		for _, ev := range events {
			if ev.Type == core.EventModelSwitch {
				t.Fatal("unexpected EventModelSwitch when resolver returns nil")
			}
		}
		if e.Provider() != src {
			t.Fatal("engine provider changed")
		}
	})
}

func TestRefusalHandoverRecomputations(t *testing.T) {
	t.Run("simple native search promotes to agentic loop with external search tools", func(t *testing.T) {
		webSearch := &handoverCountingTool{name: core.WebSearchToolName, out: "search-results"}
		readURL := &handoverCountingTool{name: core.ReadURLToolName, out: "page-body"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(webSearch))
		must.NoErr(t, reg.Register(readURL))

		// Native-search provider with no req.Tools enters simple scratchpad path.
		src := &handoverTestProvider{
			key: "openai", name: "openai",
			caps:  core.Capabilities{ToolCalls: true, NativeWebSearch: true, NativeWebFetch: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
		}
		// Non-native-search target needs external web_search/read_url tools and tool execution!
		dst := &handoverTestProvider{
			key: "anthropic", name: "anthropic",
			caps: core.Capabilities{ToolCalls: true, NativeWebSearch: false, NativeWebFetch: false},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "ws_1", Name: core.WebSearchToolName, Arguments: json.RawMessage(`{"x":"cve"}`)}},
						{Type: core.EventDone},
					}}
				}},
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "found via external search"},
						{Type: core.EventDone},
					}}
				}},
			},
		}

		e := NewEngine(src, reg)
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Search:   true,
			Messages: []core.Message{core.UserText("search latest advisory")},
			MaxTurns: 3,
		})
		must.NoErr(t, err)
		events, err := collectAllEvents(t, stream)
		must.NoErr(t, err)

		if webSearch.calls.Load() != 1 {
			t.Fatalf("web_search executions = %d, want 1", webSearch.calls.Load())
		}
		dstReqs := dst.capturedRequests()
		if len(dstReqs) != 2 {
			t.Fatalf("target requests = %d, want 2", len(dstReqs))
		}
		if !hasToolNamed(dstReqs[0].Tools, core.WebSearchToolName) || !hasToolNamed(dstReqs[0].Tools, core.ReadURLToolName) {
			t.Fatalf("expected external search tools injected on target, got %+v", dstReqs[0].Tools)
		}
		if !slices.ContainsFunc(events, func(ev core.Event) bool {
			return ev.Type == core.EventTextDelta && ev.Text == "found via external search"
		}) {
			t.Fatalf("missing promoted loop output: %+v", events)
		}
	})

	t.Run("external search to native search plus options planner indirect vision and limits", func(t *testing.T) {
		webSearch := &handoverCountingTool{name: core.WebSearchToolName, out: "search-results"}
		readURL := &handoverCountingTool{name: core.ReadURLToolName, out: "page-body"}
		viewImg := &handoverCountingTool{name: "view_image", out: "img"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(webSearch))
		must.NoErr(t, reg.Register(readURL))
		must.NoErr(t, reg.Register(viewImg))

		planner := &recordingPlanner{}
		src := &handoverTestProvider{
			key: "openai", name: "openai",
			caps:  core.Capabilities{ToolCalls: true, NativeWebSearch: false, NativeWebFetch: false},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
		}
		dst := &handoverTestProvider{
			key: "gemini", name: "gemini",
			caps: core.Capabilities{ToolCalls: true, NativeWebSearch: true, NativeWebFetch: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "native search ok"},
						{Type: core.EventDone},
					}}
				}},
			},
		}

		e := NewEngine(src, reg)
		e.SetToolSurfacePlanner(planner)
		e.SetCompaction(100_000, DefaultCompactionConfig())
		e.SetIndirectVision(false)
		indirect := true
		autoCompact := true
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{
				Provider:       dst,
				ProviderKey:    "gemini",
				Model:          "gemini-2.5-pro",
				ServiceTier:    "flex",
				ServiceTierSet: true,
				IndirectVision: &indirect,
				AutoCompact:    &autoCompact,
				InputLimit:     250_000,
			}, nil
		})

		imgMsg := core.Message{Role: core.RoleUser, Parts: []core.Part{
			{Type: core.PartText, Text: "inspect this"},
			{Type: core.PartImage, ImagePath: "/tmp/example.png", ImageData: &core.ToolImageData{MediaType: "image/png", Base64: "AAAA"}},
		}}
		stream, err := e.Stream(context.Background(), core.Request{
			Model:               "gpt-6.3-astra",
			ReasoningEffort:     "xhigh",
			ServiceTier:         "priority",
			ServiceTierSet:      true,
			Responses:           &core.ResponsesOptions{ReasoningMode: "deep"},
			Search:              true,
			EnableToolDiscovery: true,
			Tools:               []core.ToolSpec{viewImg.Spec()},
			Messages:            []core.Message{imgMsg},
			MaxTurns:            2,
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		must.NoErr(t, err)

		dstReqs := dst.capturedRequests()
		if len(dstReqs) != 1 {
			t.Fatalf("dstReqs = %d, want 1", len(dstReqs))
		}
		gotReq := dstReqs[0]
		if gotReq.Model != "gemini-2.5-pro" || gotReq.ReasoningEffort != "" || gotReq.Responses != nil {
			t.Fatalf("stale model/reasoning/responses leaked: model=%q effort=%q responses=%+v", gotReq.Model, gotReq.ReasoningEffort, gotReq.Responses)
		}
		if !gotReq.ServiceTierSet || gotReq.ServiceTier != "flex" {
			t.Fatalf("service tier = (%q, %v), want (flex, true)", gotReq.ServiceTier, gotReq.ServiceTierSet)
		}
		if !gotReq.Search || hasToolNamed(gotReq.Tools, core.WebSearchToolName) || hasToolNamed(gotReq.Tools, core.ReadURLToolName) {
			t.Fatalf("expected native search enabled and external search tools removed: search=%v tools=%+v", gotReq.Search, gotReq.Tools)
		}
		if gotReq.ToolDiscoveryNotice != "planner:gemini" {
			t.Fatalf("ToolDiscoveryNotice = %q, want planner:gemini", gotReq.ToolDiscoveryNotice)
		}
		// Indirect vision must convert image part to text reference for target request.
		for _, part := range gotReq.Messages[0].Parts {
			if part.Type == core.PartImage {
				t.Fatal("indirect vision did not replace image part on target request")
			}
		}
		if e.InputLimit() != 250_000 {
			t.Fatalf("engine InputLimit = %d, want 250000", e.InputLimit())
		}
		planner.mu.Lock()
		defer planner.mu.Unlock()
		if !slices.Equal(planner.beginProviders, []string{"openai", "gemini"}) || len(planner.endRuns) != 2 || planner.fallbackCalls != 0 {
			t.Fatalf("planner lifecycle wrong: begin=%v end=%v fallbacks=%d", planner.beginProviders, planner.endRuns, planner.fallbackCalls)
		}
	})
}

func TestRefusalHandoverToInlineToolProvider(t *testing.T) {
	tool := &handoverCountingTool{name: "read_note", out: "inline-note-data"}
	reg := NewToolRegistry()
	must.NoErr(t, reg.Register(tool))

	src := &handoverTestProvider{
		key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
		steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
	}
	dst := &handoverTestProvider{
		key: "claude-bin", name: "claude-bin",
		caps: core.Capabilities{ToolCalls: true, InlineToolLoop: true, OrderedInlineToolEvents: true, ManagesOwnContext: true},
	}
	dst.steps = []handoverScriptedStep{
		{stream: func(ctx context.Context, _ core.Request) core.Stream {
			return corestream.New(ctx, func(ctx context.Context, send corestream.Sender) error {
				if err := send.Send(core.Event{Type: core.EventUsageCheckpoint, Use: &core.Usage{InputTokens: 42, OutputTokens: 8}}); err != nil {
					return err
				}
				respCh := make(chan core.ToolExecutionResponse, 1)
				if err := send.Send(core.Event{
					Type:         core.EventToolCall,
					Tool:         &core.ToolCall{ID: "inline_1", Name: "read_note", Arguments: json.RawMessage(`{}`)},
					ToolResponse: respCh,
				}); err != nil {
					return err
				}
				resp := <-respCh
				if resp.Result.Content != "inline-note-data" {
					t.Errorf("sync tool output = %q, want inline-note-data", resp.Result.Content)
				}
				if err := send.Send(core.Event{Type: core.EventTextDelta, Text: "claude-bin finished"}); err != nil {
					return err
				}
				if err := send.Send(core.Event{Type: core.EventUsage, Use: &core.Usage{InputTokens: 50, OutputTokens: 20}}); err != nil {
					return err
				}
				return send.Send(core.Event{Type: core.EventDone})
			})
		}},
	}

	e := NewEngine(src, reg)
	var checkpointed core.Usage
	e.SetUsageCheckpointCallback(func(_ context.Context, _ int, u core.Usage) error {
		checkpointed.Add(u)
		return nil
	})
	e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
		return &RefusalHandoverTarget{Provider: dst, ProviderKey: "claude-bin", Model: "opus"}, nil
	})

	stream, err := e.Stream(context.Background(), core.Request{
		Model:    "gpt-6.3-astra",
		Messages: []core.Message{core.UserText("run note tool")},
		Tools:    []core.ToolSpec{tool.Spec()},
		MaxTurns: 2,
	})
	must.NoErr(t, err)
	events, err := collectAllEvents(t, stream)
	must.NoErr(t, err)

	if dst.toolExecutorSet.Load() != 1 {
		t.Fatalf("SetToolExecutor calls on inline target = %d, want 1", dst.toolExecutorSet.Load())
	}
	if tool.calls.Load() != 1 {
		t.Fatalf("tool executions = %d, want 1", tool.calls.Load())
	}
	if checkpointed.InputTokens != 42 || checkpointed.OutputTokens != 8 {
		t.Fatalf("usage checkpoint on inline target = %+v, want 42/8", checkpointed)
	}
	if dst.turnCleanups.Load() != 1 {
		t.Fatalf("inline target CleanupTurn = %d, want 1", dst.turnCleanups.Load())
	}
	if !slices.ContainsFunc(events, func(ev core.Event) bool {
		return ev.Type == core.EventTextDelta && ev.Text == "claude-bin finished"
	}) {
		t.Fatalf("missing inline target output: %+v", events)
	}
}

type testPersistentProvider struct {
	*handoverTestProvider
}

func (testPersistentProvider) PersistentLocalClock() bool { return false }

func TestRefusalHandoverExcludedPaths(t *testing.T) {
	t.Run("persistent turn does not hand over", func(t *testing.T) {
		base := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "persistent blocked")}},
		}
		e := NewEngine(testPersistentProvider{base}, nil)
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})
		turn := core.NewPersistentTurn()
		stream, err := e.Stream(context.Background(), core.Request{
			Model:      "gpt-6.3-astra",
			Persistent: turn,
			Messages:   []core.Message{core.UserText("think")},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var refusal *core.RefusalError
		if !errors.As(err, &refusal) || called {
			t.Fatalf("persistent refusal err=%v called=%v", err, called)
		}
	})

	t.Run("swarm launch does not hand over", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "swarm blocked")}},
		}
		e := NewEngine(src, nil)
		installSwarmCommandTools(t, e, func(context.Context, json.RawMessage) (core.ToolOutput, error) {
			return core.TextOutput("ok"), nil
		})
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})
		stream, err := e.Stream(context.Background(), core.Request{
			Model:      "gpt-6.3-astra",
			SwarmModel: "openai:gpt-6.3-astra",
			Tools:      e.Tools().AllSpecs(),
			Messages:   []core.Message{core.UserText("/swarm audit")},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var refusal *core.RefusalError
		if !errors.As(err, &refusal) || called {
			t.Fatalf("swarm refusal err=%v called=%v", err, called)
		}
		if len(src.capturedRequests()) != 1 {
			t.Fatalf("expected swarm request to reach provider once, got %d", len(src.capturedRequests()))
		}
	})

	t.Run("ephemeral request does not hand over", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "ephemeral blocked")}},
		}
		e := NewEngine(src, nil)
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})
		stream, err := e.Stream(context.Background(), core.Request{
			Model:     "gpt-6.3-astra",
			Ephemeral: true,
			Messages:  []core.Message{core.UserText("summarize")},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var refusal *core.RefusalError
		if !errors.As(err, &refusal) || called {
			t.Fatalf("ephemeral refusal err=%v called=%v", err, called)
		}
	})

	t.Run("soft compaction brief refusal does not hand over", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "ok"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "brief blocked")}},
		}
		e := NewEngine(src, reg)
		cfg := DefaultCompactionConfig()
		cfg.SoftThresholdRatio = 0.01 // force soft brief immediately
		cfg.HardThresholdRatio = 0.99
		e.SetCompaction(1000, cfg)
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})

		big := strings.Repeat("word ", 120)
		stream, err := e.Stream(context.Background(), core.Request{
			Model: "gpt-6.3-astra",
			Tools: []core.ToolSpec{tool.Spec()},
			Messages: []core.Message{
				core.UserText(big),
				core.AssistantText(big),
				core.UserText("continue"),
			},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		var refusal *core.RefusalError
		if !errors.As(err, &refusal) {
			t.Fatalf("expected brief refusal error, got %v", err)
		}
		if called {
			t.Fatal("refused soft compaction brief must not trigger refusal handover")
		}
		if e.Provider() != src {
			t.Fatal("engine provider changed on refused compaction brief")
		}
	})

	t.Run("hard compaction refusal does not hand over", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "ok"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		// Step 0: inline compaction refused; Step 1: isolated fallback compaction refused;
		// Step 2: normal turn proceeds on original provider without handover.
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{openErr: cyberRefusal("openai", "inline compaction blocked")},
				{openErr: cyberRefusal("openai", "isolated compaction blocked")},
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "normal turn continued"},
						{Type: core.EventDone},
					}}
				}},
			},
		}
		e := NewEngine(src, reg)
		cfg := DefaultCompactionConfig()
		cfg.SoftThresholdRatio = 0.01
		cfg.HardThresholdRatio = 0.01
		e.SetCompaction(1000, cfg)
		called := false
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			called = true
			return nil, nil
		})

		big := strings.Repeat("word ", 120)
		stream, err := e.Stream(context.Background(), core.Request{
			Model: "gpt-6.3-astra",
			Tools: []core.ToolSpec{tool.Spec()},
			Messages: []core.Message{
				core.UserText(big),
				core.AssistantText(big),
				core.UserText("continue"),
			},
		})
		must.NoErr(t, err)
		_, err = collectAllEvents(t, stream)
		must.NoErr(t, err)
		if called {
			t.Fatal("refused hard compaction must not trigger refusal handover")
		}
		if e.Provider() != src {
			t.Fatal("engine provider changed on refused hard compaction")
		}
	})

	t.Run("same provider model switch leaves provider and refusal empty", func(t *testing.T) {
		tool := &handoverCountingTool{name: "read_note", out: "ok"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))

		var e *Engine
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{
				{stream: func(context.Context, core.Request) core.Stream {
					e.QueueRequestRuntimeSwitch("gpt-6.2-sol", "high")
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "c1", Name: "read_note", Arguments: json.RawMessage(`{}`)}},
						{Type: core.EventDone},
					}}
				}},
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "switched model"},
						{Type: core.EventDone},
					}}
				}},
			},
		}
		e = NewEngine(src, reg)
		var gotSwitch RuntimeSwitch
		e.SetRuntimeSwitchCallback(func(_ context.Context, change RuntimeSwitch) error {
			gotSwitch = change
			return nil
		})
		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Tools:    []core.ToolSpec{tool.Spec()},
			Messages: []core.Message{core.UserText("go")},
			MaxTurns: 3,
		})
		must.NoErr(t, err)
		events, err := collectAllEvents(t, stream)
		must.NoErr(t, err)

		if gotSwitch.PreviousModel != "gpt-6.3-astra" || gotSwitch.Model != "gpt-6.2-sol" || gotSwitch.ReasoningEffort != "high" {
			t.Fatalf("unexpected same-provider RuntimeSwitch: %+v", gotSwitch)
		}
		if gotSwitch.Provider != "" || gotSwitch.PreviousProvider != "" || gotSwitch.Refusal != nil {
			t.Fatalf("same-provider RuntimeSwitch should keep provider/refusal empty: %+v", gotSwitch)
		}
		var switchEv *core.Event
		for i := range events {
			if events[i].Type == core.EventModelSwitch {
				switchEv = &events[i]
				break
			}
		}
		if switchEv == nil || switchEv.Provider != "" || switchEv.PreviousProvider != "" || switchEv.Refusal != nil {
			t.Fatalf("same-provider EventModelSwitch = %+v", switchEv)
		}
	})
}

func TestRefusalHandoverConcurrencySteeringStopAndReload(t *testing.T) {
	t.Run("steering and inline flush concurrent with switch", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
		}
		targetEntered := make(chan struct{})
		releaseTarget := make(chan struct{})
		dst := &handoverTestProvider{
			key: "claude-bin", name: "claude-bin", caps: core.Capabilities{ToolCalls: true, InlineToolLoop: true},
			steps: []handoverScriptedStep{
				{stream: func(ctx context.Context, _ core.Request) core.Stream {
					close(targetEntered)
					<-releaseTarget
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "first"},
						{Type: core.EventDone},
					}}
				}},
				{stream: func(context.Context, core.Request) core.Stream {
					return &handoverEventStream{events: []core.Event{
						{Type: core.EventTextDelta, Text: "steered reply"},
						{Type: core.EventDone},
					}}
				}},
			},
		}

		tool := &handoverCountingTool{name: "read_note", out: "ok"}
		reg := NewToolRegistry()
		must.NoErr(t, reg.Register(tool))
		e := NewEngine(src, reg)
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "claude-bin", Model: "opus"}, nil
		})

		stream, err := e.Stream(context.Background(), core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("start")},
			Tools:    []core.ToolSpec{tool.Spec()},
			MaxTurns: 3,
		})
		must.NoErr(t, err)

		var steerDone sync.WaitGroup
		steerDone.Add(1)
		go func() {
			defer steerDone.Done()
			<-targetEntered
			e.QueueSteering(QueuedSteering{ID: "steer-1", Message: core.UserText("change direction")})
			close(releaseTarget)
		}()

		events, err := collectAllEvents(t, stream)
		steerDone.Wait()
		must.NoErr(t, err)

		if dst.inlineFlushes.Load() == 0 {
			t.Fatal("expected inline flush to reach swapped target provider")
		}
		if !slices.ContainsFunc(events, func(ev core.Event) bool {
			return ev.Type == core.EventTextDelta && ev.Text == "steered reply"
		}) {
			t.Fatalf("expected steered follow-up turn on target, got %+v", events)
		}
	})

	t.Run("stop cancels during handover build without switching", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
		}
		dst := &handoverTestProvider{key: "anthropic", name: "anthropic", caps: core.Capabilities{ToolCalls: true}}

		resolverEntered := make(chan struct{})
		e := NewEngine(src, nil)
		e.SetRefusalHandover(func(ctx context.Context, _, _ string, _ *core.RefusalError) (*RefusalHandoverTarget, error) {
			close(resolverEntered)
			<-ctx.Done()
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})

		ctx, cancel := context.WithCancel(context.Background())
		stream, err := e.Stream(ctx, core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("start")},
		})
		must.NoErr(t, err)

		go func() {
			<-resolverEntered
			cancel()
		}()

		_, err = collectAllEvents(t, stream)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
		if e.Provider() != src {
			t.Fatal("cancelled handover must not switch engine provider")
		}
		if dst.mcpCleanups.Load() != 1 {
			t.Fatalf("cancelled target CleanupMCP = %d, want 1", dst.mcpCleanups.Load())
		}
	})

	t.Run("reload SIGUSR2 hook dynamically flushes inline target after handover", func(t *testing.T) {
		src := &handoverTestProvider{
			key: "openai", name: "openai", caps: core.Capabilities{ToolCalls: true, InlineToolLoop: false},
			steps: []handoverScriptedStep{{openErr: cyberRefusal("openai", "blocked")}},
		}
		targetStreaming := make(chan struct{})
		flushNotified := make(chan struct{})
		var notifyOnce sync.Once
		dst := &handoverTestProvider{
			key: "claude-bin", name: "claude-bin", caps: core.Capabilities{ToolCalls: true, InlineToolLoop: true},
			onReloadFlush: func() { notifyOnce.Do(func() { close(flushNotified) }) },
		}
		dst.steps = []handoverScriptedStep{
			{stream: func(ctx context.Context, _ core.Request) core.Stream {
				return corestream.New(ctx, func(ctx context.Context, send corestream.Sender) error {
					close(targetStreaming)
					select {
					case <-flushNotified:
					case <-ctx.Done():
						return ctx.Err()
					}
					if err := send.Send(core.Event{Type: core.EventTextDelta, Text: "flushed cleanly"}); err != nil {
						return err
					}
					return send.Send(core.Event{Type: core.EventDone})
				})
			}},
		}

		e := NewEngine(src, nil)
		e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
			return &RefusalHandoverTarget{Provider: dst, ProviderKey: "claude-bin", Model: "opus"}, nil
		})

		coordinator := &restart.Coordinator{}
		unbind, err := coordinator.Bind(context.Background(), func(context.Context) error { return nil })
		must.NoErr(t, err)
		defer unbind()
		root, release, err := coordinator.Root(context.Background())
		must.NoErr(t, err)
		defer release()
		ctx, closeTask := coordinator.NewTask(root)
		defer closeTask()
		stream, err := e.Stream(ctx, core.Request{
			Model:    "gpt-6.3-astra",
			Messages: []core.Message{core.UserText("start")},
		})
		must.NoErr(t, err)

		go func() {
			<-targetStreaming
			coordinator.Request()
		}()

		_, err = collectAllEvents(t, stream)
		must.NoErr(t, err)
		if dst.reloadFlushes.Load() == 0 {
			t.Fatal("expected restart.Coordinator.Request() to invoke RequestReloadFlush on swapped inline target")
		}
	})
}

var usageLogTestSeq atomic.Int64

func TestRefusalHandoverUsageLogAttribution(t *testing.T) {
	seq := usageLogTestSeq.Add(1)
	srcModel := fmt.Sprintf("usage-handover-src-model-%d", seq)
	dstModel := fmt.Sprintf("usage-handover-dst-model-%d", seq)
	src := &handoverTestProvider{
		key: "openai", name: "openai-usage-src", caps: core.Capabilities{ToolCalls: true},
		steps: []handoverScriptedStep{{stream: func(context.Context, core.Request) core.Stream {
			return &handoverEventStream{events: []core.Event{
				{Type: core.EventUsage, Use: &core.Usage{InputTokens: 111, OutputTokens: 17}},
				{Type: core.EventTextDelta, Text: "discarded"},
				{Type: core.EventError, Err: cyberRefusal("openai", "blocked")},
			}}
		}}},
	}
	dst := &handoverTestProvider{
		key: "anthropic", name: "anthropic-usage-dst", caps: core.Capabilities{ToolCalls: true},
		steps: []handoverScriptedStep{{stream: func(context.Context, core.Request) core.Stream {
			return &handoverEventStream{events: []core.Event{
				{Type: core.EventTextDelta, Text: "completed"},
				{Type: core.EventUsage, Use: &core.Usage{InputTokens: 222, OutputTokens: 33, CachedInputTokens: 10}},
				{Type: core.EventDone},
			}}
		}}},
	}

	e := NewEngine(src, nil)
	e.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*RefusalHandoverTarget, error) {
		return &RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: dstModel}, nil
	})

	stream, err := e.Stream(context.Background(), core.Request{
		Model:    srcModel,
		Messages: []core.Message{core.UserText("usage split test")},
	})
	must.NoErr(t, err)
	_, err = collectAllEvents(t, stream)
	must.NoErr(t, err)
	// Second Close must be idempotent and never double-count.
	must.NoErr(t, stream.Close())

	entries := readUsageLogEntriesByModel(t, srcModel, dstModel)
	if len(entries) != 2 {
		t.Fatalf("usage entries = %+v, want 2 entries (src + dst)", entries)
	}
	if entries[0].Provider != "openai-usage-src" || entries[0].Model != srcModel || entries[0].InputTokens != 111 || entries[0].OutputTokens != 17 {
		t.Fatalf("first entry = %+v, want openai-usage-src/%s 111/17", entries[0], srcModel)
	}
	if entries[1].Provider != "anthropic-usage-dst" || entries[1].Model != dstModel || entries[1].InputTokens != 222 || entries[1].OutputTokens != 33 || entries[1].CacheReadTokens != 10 {
		t.Fatalf("second entry = %+v, want anthropic-usage-dst/%s 222/33/10", entries[1], dstModel)
	}
}

// Dropping messages that held only the old provider's replay state moves the
// start of this run's messages. A reload must still report all of its text.
func TestRefusalHandoverKeepsRunStartWhenMessagesAreDropped(t *testing.T) {
	messages := []core.Message{
		core.UserText("old question"),
		{Role: core.RoleAssistant, Parts: []core.Part{{Type: core.PartProviderReplay, ProviderReplay: &core.ProviderReplayItem{Raw: []byte(`{"type":"reasoning"}`)}}}},
		core.UserText("question"),
		core.AssistantText("from this run"),
	}
	base := 3
	state := refusalhandover.NewState(core.Request{})
	state.BaseMessageCount = &base
	req := core.Request{Messages: messages}
	refusalhandover.ApplyTargetToRequest(&req, &refusalhandover.Target{}, "target", state)
	if got := (&core.Continuation{Request: req, BaseMessageCount: base}).CommittedText(); got != "from this run" {
		t.Fatalf("committed text = %q with base %d of %d messages", got, base, len(req.Messages))
	}
}

func readUsageLogEntriesByModel(t *testing.T, models ...string) []usage.LogEntry {
	t.Helper()
	want := make(map[string]bool, len(models))
	for _, m := range models {
		want[m] = true
	}
	files, err := filepath.Glob(filepath.Join(os.Getenv("XDG_DATA_HOME"), "term-llm", "usage", "*.jsonl"))
	must.NoErr(t, err)
	var out []usage.LogEntry
	for _, path := range files {
		f, err := os.Open(path)
		must.NoErr(t, err)
		scanner := bufio.NewScanner(f)
		for scanner.Scan() {
			var entry usage.LogEntry
			if err := json.Unmarshal(scanner.Bytes(), &entry); err == nil && want[entry.Model] {
				out = append(out, entry)
			}
		}
		_ = f.Close()
	}
	return out
}
