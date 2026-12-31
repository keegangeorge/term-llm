package serve

import (
	"context"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/app/serve/wire"
	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

type compatibilityDraftProvider struct{ *mockprovider.MockProvider }

func (p compatibilityDraftProvider) Stream(ctx context.Context, _ core.Request) (core.Stream, error) {
	return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
		for _, ev := range []core.Event{{Type: core.EventReasoningDelta, Text: "old thinking"}, {Type: core.EventTextDelta, Text: "old draft"}} {
			if err := send.Send(ev); err != nil {
				return err
			}
		}
		return &core.RefusalError{Type: core.RefusalTypePolicy}
	}), nil
}

func TestCompatibilityAttemptSSE(t *testing.T) {
	for _, tc := range []struct {
		api    string
		failed bool
	}{
		{"messages", false}, {"chat", false}, {"messages", true}, {"chat", true},
	} {
		name := tc.api
		if tc.failed {
			name += "/target_error"
		}
		t.Run(name, func(t *testing.T) {
			target := mockprovider.NewMockProvider("new")
			if tc.failed {
				target.AddError(errors.New("target unavailable"))
			} else {
				target.AddTextResponse("final")
			}
			f := newRefusalFixture(t, target)
			f.previous.modelPolicyConfig = &config.Config{Providers: map[string]config.ProviderConfig{"old": {OnRefusal: &config.RefusalHandoverConfig{Policy: "new:new-model"}}}}
			src := compatibilityDraftProvider{f.source}
			eng := engine.NewEngine(src, nil)
			eng.SetRefusalHandover(f.previous.engine.RefusalHandover())
			f.previous.provider, f.previous.engine = src, eng
			w := httptest.NewRecorder()
			msgs := []core.Message{core.UserText("question")}
			req := core.Request{SessionID: f.sessionID, Model: "old-model"}
			if tc.api == "messages" {
				f.srv.streamAnthropicMessages(t.Context(), w, f.previous, false, false, msgs, req, f.sessionID)
			} else {
				f.srv.streamChatCompletions(t.Context(), w, f.previous, false, false, msgs, req, nil, f.sessionID)
			}
			body := w.Body.String()
			if strings.Contains(body, "old thinking") || strings.Contains(body, "old draft") || strings.Contains(body, "old-model") || !strings.Contains(body, `"model":"new-model"`) {
				t.Fatalf("unexpected SSE: %s", body)
			}
			if tc.failed {
				if !strings.Contains(body, "target unavailable") || !strings.Contains(body, `"error"`) {
					t.Fatalf("lost target error: %s", body)
				}
				return
			}
			if strings.Count(body, "final") != 1 {
				t.Fatalf("missing or repeated answer: %s", body)
			}
			if tc.api == "messages" && (!strings.HasPrefix(body, "event: message_start\n") || strings.Count(body, "event: message_start\n") != 1 || !strings.Contains(body, `"index":0`)) {
				t.Fatalf("invalid message framing: %s", body)
			}
		})
	}
}

func TestCompatibilityAttemptBoundaries(t *testing.T) {
	var output strings.Builder
	s := wire.NewCompatibilityStream(t.Context(), core.Request{}, nil, "old", "model", true, func(ev core.Event) error {
		if ev.Type == core.EventTextDelta || ev.Type == core.EventReasoningDelta {
			output.WriteString(ev.Text)
		}
		return nil
	})
	send := func(turn int, kind core.EventType, text string) {
		t.Helper()
		must.NoErr(t, s.Observe(core.Event{Type: kind, ProviderTurnIndexSet: true, ProviderTurnIndex: turn, Text: text}))
	}
	send(0, core.EventReasoningDelta, "think ")
	send(0, core.EventTextDelta, "first ")
	send(0, core.EventToolCall, "")
	send(0, core.EventTextDelta, "committed ")
	send(1, core.EventTextDelta, "next ")
	send(2, core.EventTextDelta, "discard")
	send(2, core.EventAttemptDiscard, "")
	send(2, core.EventTextDelta, "last")
	if got := output.String(); got != "think first committed next " {
		t.Fatalf("before done: %q", got)
	}
	send(2, core.EventDone, "")
	if got := output.String(); got != "think first committed next last" {
		t.Fatalf("after done: %q", got)
	}
}

func TestCompatibilityAttemptImmediate(t *testing.T) {
	cfg := &config.Config{Providers: map[string]config.ProviderConfig{"other": {OnRefusal: &config.RefusalHandoverConfig{Default: "target"}}}}
	off := &config.Config{Providers: map[string]config.ProviderConfig{"old": {
		OnRefusal:    &config.RefusalHandoverConfig{Default: "target"},
		ModelConfigs: []config.ProviderModelConfig{{ID: "model", OnRefusal: &config.RefusalHandoverConfig{Disabled: true}}},
	}}}
	for _, tc := range []struct {
		name    string
		enabled bool
		cfg     *config.Config
		req     core.Request
	}{
		{"disabled", false, nil, core.Request{}},
		{"different provider", true, cfg, core.Request{}},
		{"disabled model", true, off, core.Request{}},
		{"ephemeral", true, nil, core.Request{Ephemeral: true}},
		{"already used", true, nil, core.Request{RefusalHandoverUsed: true}},
		{"swarm", true, nil, core.Request{SwarmModel: "worker"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			emitted := false
			s := wire.NewCompatibilityStream(t.Context(), tc.req, tc.cfg, "old", "model", tc.enabled, func(core.Event) error { emitted = true; return nil })
			must.NoErr(t, s.Observe(core.Event{Type: core.EventTextDelta, Text: "now"}))
			if !emitted {
				t.Fatal("ordinary delta buffered")
			}
		})
	}
}

func TestCompatibilityAttemptFlushFailure(t *testing.T) {
	for _, cancelled := range []bool{false, true} {
		ctx, cancel := context.WithCancel(t.Context())
		writeErr := errors.New("client disconnected")
		writes := 0
		s := wire.NewCompatibilityStream(ctx, core.Request{}, nil, "old", "model", true, func(core.Event) error { writes++; return writeErr })
		must.NoErr(t, s.Observe(core.Event{Type: core.EventTextDelta, Text: "buffered"}))
		want, wantWrites := writeErr, 1
		if cancelled {
			cancel()
			want, wantWrites = context.Canceled, 0
		}
		err := s.Observe(core.Event{Type: core.EventDone})
		cancel()
		if !errors.Is(err, want) || writes != wantWrites {
			t.Fatalf("cancelled=%v: writes=%d, err=%v", cancelled, writes, err)
		}
	}
}
