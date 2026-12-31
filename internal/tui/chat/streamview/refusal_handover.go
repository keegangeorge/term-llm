package streamview

import (
	"context"
	"strings"
	"sync"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/runboundary"
	"github.com/term-llm/term-llm/internal/session"
)

// ActiveRuntime tracks the live provider/model identity for one streaming run
// across engine-goroutine callbacks (refusal switch, turn completion, provider
// context export) without racing UI-owned fields.
type ActiveRuntime struct {
	mu          sync.Mutex
	provider    core.Provider
	providerKey string
	model       string
	workingDir  string
}

func NewActiveRuntime(provider core.Provider, providerKey, model, workingDir string) *ActiveRuntime {
	return &ActiveRuntime{
		provider:    provider,
		providerKey: strings.TrimSpace(providerKey),
		model:       strings.TrimSpace(model),
		workingDir:  workingDir,
	}
}

func (r *ActiveRuntime) ModelName() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.model
}

func (r *ActiveRuntime) CaptureProvider() runboundary.ProviderContext {
	r.mu.Lock()
	provider, providerKey, model, workingDir := r.provider, r.providerKey, r.model, r.workingDir
	r.mu.Unlock()
	captured := runboundary.ProviderContext{WorkingDir: workingDir, ProviderKey: providerKey, Model: model}
	if exporter, ok := provider.(core.ProviderStateExporter); ok {
		if state, exported := exporter.ExportProviderState(); exported {
			captured.State = state
		}
	}
	return captured
}

func (r *ActiveRuntime) ApplyHandover(change engine.RuntimeSwitch) {
	if r == nil || change.Refusal == nil {
		return
	}
	r.mu.Lock()
	if change.TargetProvider != nil {
		r.provider = change.TargetProvider
	}
	if p := strings.TrimSpace(change.Provider); p != "" {
		r.providerKey = p
	}
	if m := strings.TrimSpace(change.Model); m != "" {
		r.model = m
	}
	r.mu.Unlock()
}

// PendingHandover carries one engine-committed refusal handover to the UI loop.
type PendingHandover struct {
	Generation uint64
	SessionID  string
	Change     engine.RuntimeSwitch
	Message    *session.Message
}

// HandoverQueue passes committed refusal handovers from engine callbacks to the
// UI goroutine, keyed by stream generation so stale runs never leak forward.
type HandoverQueue struct {
	mu      sync.Mutex
	pending []PendingHandover
}

func (q *HandoverQueue) Push(item PendingHandover) {
	q.mu.Lock()
	q.pending = append(q.pending, item)
	q.mu.Unlock()
}

func (q *HandoverQueue) DiscardBefore(generation uint64) {
	q.take(generation, false, false)
}

func (q *HandoverQueue) TakeNext(generation uint64) (PendingHandover, bool) {
	taken := q.take(generation, true, false)
	if len(taken) == 0 {
		return PendingHandover{}, false
	}
	return taken[0], true
}

func (q *HandoverQueue) TakeAll(generation uint64) []PendingHandover {
	return q.take(generation, true, true)
}

func (q *HandoverQueue) take(generation uint64, take, all bool) []PendingHandover {
	q.mu.Lock()
	defer q.mu.Unlock()
	kept := q.pending[:0]
	var taken []PendingHandover
	for _, item := range q.pending {
		switch {
		case item.Generation < generation:
			continue
		case take && item.Generation == generation && (all || len(taken) == 0):
			taken = append(taken, item)
		default:
			kept = append(kept, item)
		}
	}
	q.pending = kept
	return taken
}

// RuntimeSwitchFromMarker reconstructs a RuntimeSwitch from a streamed marker
// when a UI model did not originate the engine callback (e.g. reattached run).
func RuntimeSwitchFromMarker(marker core.ModelSwapMarker, targetProvider core.Provider) engine.RuntimeSwitch {
	change := engine.RuntimeSwitch{
		TargetProvider:          targetProvider,
		PreviousProvider:        marker.FromProvider,
		PreviousModel:           marker.FromModel,
		PreviousReasoningEffort: marker.FromEffort,
		Provider:                marker.ToProvider,
		Model:                   marker.ToModel,
		ReasoningEffort:         marker.ToEffort,
		BoundaryID:              marker.BoundaryID,
	}
	if marker.Refusal != nil {
		change.Refusal = &core.RefusalError{
			Provider:    marker.FromProvider,
			Type:        marker.Refusal.Type,
			Code:        marker.Refusal.Code,
			Explanation: marker.Refusal.Message,
		}
	}
	return change
}

func IsRefusalHandoverMessage(msg session.Message) bool {
	if msg.Role != core.RoleEvent {
		return false
	}
	marker, ok := core.ParseModelSwapMarker(msg.ToLLMMessage())
	return ok && marker.Refusal != nil
}

func HasRefusalMarker(messages []session.Message, boundaryID string) bool {
	if strings.TrimSpace(boundaryID) == "" {
		return false
	}
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != core.RoleEvent {
			continue
		}
		if marker, ok := core.ParseModelSwapMarker(messages[i].ToLLMMessage()); ok && marker.Refusal != nil && marker.BoundaryID == boundaryID {
			return true
		}
	}
	return false
}

func AppendUniqueRefusalMarker(dst []session.Message, sessionID string, change engine.RuntimeSwitch, fallbackProvider string, msg *session.Message) []session.Message {
	if msg == nil {
		msg = session.NewMessage(sessionID, core.ModelSwapEventMessage(change.ModelSwapMarker(fallbackProvider)), -1)
	}
	if HasRefusalMarker(dst, change.BoundaryID) {
		return dst
	}
	return append(dst, *msg)
}

func PersistContextEstimate(ctx context.Context, store session.Store, sessionID string, runEngine *engine.Engine) {
	if store == nil || sessionID == "" || runEngine == nil {
		return
	}
	total, count, window := runEngine.ContextEstimateSnapshot()
	if total == 0 && count == 0 && window == 0 {
		return
	}
	_ = store.UpdateContextEstimate(ctx, sessionID, total, count, window)
}

func AppendSequencedMessages(dst, extra []session.Message) []session.Message {
	for _, msg := range extra {
		msg.Sequence = len(dst)
		dst = append(dst, msg)
	}
	return dst
}
