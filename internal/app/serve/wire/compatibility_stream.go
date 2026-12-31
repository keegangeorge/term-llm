package wire

import (
	"context"

	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
)

// CompatibilityStream holds only retractable deltas for SSE protocols that
// cannot express attempt_discard. Keep the original text/thinking ordering.
type CompatibilityStream struct {
	ctx         context.Context
	emit        func(core.Event) error
	route       func(string) bool
	provisional bool
	turn        int
	committed   bool
	pending     []compatibilityDelta
}

type compatibilityDelta struct {
	kind core.EventType
	text string
}

func NewCompatibilityStream(ctx context.Context, req core.Request, cfg *config.Config, provider, model string, enabled bool, emit func(core.Event) error) *CompatibilityStream {
	s := &CompatibilityStream{ctx: ctx, emit: emit}
	if !enabled || req.RefusalHandoverUsed || req.Persistent != nil || req.SwarmModel != "" || req.Ephemeral {
		return s
	}
	s.route = func(model string) bool {
		// An injected resolver without a config cannot be queried speculatively:
		// resolving a refusal constructs a real provider.
		if cfg == nil {
			return true
		}
		for _, kind := range []string{"", core.RefusalTypeCyber, core.RefusalTypePolicy} {
			if _, _, ok := cfg.RefusalHandoverTarget(provider, model, kind); ok {
				return true
			}
		}
		return false
	}
	model, _ = NormalizeProviderModelEffort(provider, model, req.ReasoningEffort)
	s.provisional = s.route(model)
	return s
}

// Provisional also governs whether a model-bearing message_start must wait.
func (s *CompatibilityStream) Provisional() bool { return s.provisional && !s.committed }

func (s *CompatibilityStream) Observe(ev core.Event) error {
	if s.route == nil {
		return s.emit(ev)
	}
	if ev.ProviderTurnIndexSet && ev.ProviderTurnIndex != s.turn {
		if err := s.flush(); err != nil {
			return err
		}
		s.turn, s.committed = ev.ProviderTurnIndex, false
	}
	switch ev.Type {
	case core.EventAttemptDiscard:
		s.pending = nil
	case core.EventModelSwitch:
		if ev.Refusal != nil {
			// The replacement cannot hand over again in this run.
			s.pending, s.route, s.provisional = nil, nil, false
		} else {
			if err := s.flush(); err != nil {
				return err
			}
			s.provisional = s.route(ev.Model)
		}
	case core.EventTextDelta, core.EventReasoningDelta:
		if s.Provisional() {
			s.pending = append(s.pending, compatibilityDelta{ev.Type, ev.Text})
			return nil
		}
	case core.EventToolCall, core.EventDone:
		if err := s.flush(); err != nil {
			return err
		}
		s.committed = ev.Type == core.EventToolCall
	}
	return s.emit(ev)
}

func (s *CompatibilityStream) flush() error {
	for _, delta := range s.pending {
		if err := s.ctx.Err(); err != nil {
			return err
		}
		if err := s.emit(core.Event{Type: delta.kind, Text: delta.text}); err != nil {
			return err
		}
	}
	s.pending = nil
	return nil
}
