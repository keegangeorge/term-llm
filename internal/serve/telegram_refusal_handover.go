package serve

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/engine/refusalhandover"
	"github.com/term-llm/term-llm/internal/session"
)

type telegramModelUsage struct {
	Model     string
	Usage     core.Usage
	Turns     int
	ToolCalls int
}

type telegramTurnHandoverState struct {
	mgr              *telegramSessionMgr
	sess             *telegramSession
	sessionID        string
	queue            *telegramStoreOpQueue
	producedMu       *sync.Mutex
	produced         *[]core.Message
	fallbackProvider string

	currentModel        string
	modelUsage          []telegramModelUsage
	switched            bool
	handoverProducedIdx int
}

func newTelegramTurnHandoverState(mgr *telegramSessionMgr, sess *telegramSession, sessionID string, queue *telegramStoreOpQueue, producedMu *sync.Mutex, produced *[]core.Message, resume *telegramContinuation) *telegramTurnHandoverState {
	fallbackProvider := ""
	currentModel := ""
	if sess != nil {
		if sess.runtime != nil {
			fallbackProvider = cmp.Or(strings.TrimSpace(sess.runtime.ProviderKey), strings.TrimSpace(sess.runtime.ProviderName))
			currentModel = strings.TrimSpace(sess.runtime.ModelName)
		}
		if sess.meta != nil {
			if fallbackProvider == "" {
				fallbackProvider = cmp.Or(strings.TrimSpace(sess.meta.ProviderKey), strings.TrimSpace(sess.meta.Provider))
			}
			if currentModel == "" {
				currentModel = strings.TrimSpace(sess.meta.Model)
			}
		}
	}
	state := &telegramTurnHandoverState{
		mgr:              mgr,
		sess:             sess,
		sessionID:        sessionID,
		queue:            queue,
		producedMu:       producedMu,
		produced:         produced,
		fallbackProvider: fallbackProvider,
		currentModel:     currentModel,
	}
	if resume != nil && len(resume.ModelUsage) > 0 {
		state.modelUsage = append([]telegramModelUsage(nil), resume.ModelUsage...)
	}
	return state
}

// recordTurnUsageLocked attributes one completed provider turn to the active
// model. Caller must hold s.producedMu.
func (s *telegramTurnHandoverState) recordTurnUsageLocked(metrics core.TurnMetrics) {
	if s == nil {
		return
	}
	model := s.currentModel
	if n := len(s.modelUsage); n > 0 && s.modelUsage[n-1].Model == model {
		s.modelUsage[n-1].Usage.Add(metrics.Usage())
		s.modelUsage[n-1].Turns++
		s.modelUsage[n-1].ToolCalls += metrics.ToolCalls
		return
	}
	s.modelUsage = append(s.modelUsage, telegramModelUsage{
		Model:     model,
		Usage:     metrics.Usage(),
		Turns:     1,
		ToolCalls: metrics.ToolCalls,
	})
}

func (s *telegramTurnHandoverState) modelUsageSnapshot() []telegramModelUsage {
	if s == nil {
		return nil
	}
	s.producedMu.Lock()
	defer s.producedMu.Unlock()
	return append([]telegramModelUsage(nil), s.modelUsage...)
}

func (s *telegramTurnHandoverState) runtimeSwitchCallback() engine.RuntimeSwitchCallback {
	return func(cbCtx context.Context, change engine.RuntimeSwitch) error {
		if change.Refusal == nil {
			return nil
		}
		if s.mgr.store != nil && s.sess.meta != nil {
			if err := s.persistHandover(cbCtx, change); err != nil {
				return err
			}
		}
		markerMsg := core.ModelSwapEventMessage(change.ModelSwapMarker(s.fallbackProvider))
		s.producedMu.Lock()
		defer s.producedMu.Unlock()
		session.ApplyRefusalHandover(s.sess.meta, change)
		applyTelegramRuntimeHandover(s.sess, change)
		s.currentModel = change.Model
		s.switched = true
		s.handoverProducedIdx = len(*s.produced)
		*s.produced = append(*s.produced, markerMsg)
		return nil
	}
}

func (s *telegramTurnHandoverState) persistHandover(ctx context.Context, change engine.RuntimeSwitch) error {
	persistFn := func(storeCtx context.Context) error {
		_, err := session.PersistRefusalHandover(storeCtx, s.mgr.store, s.sessionID, change)
		return err
	}
	if s.queue != nil {
		return s.queue.runSync(ctx, "PersistRefusalHandover", persistFn)
	}
	return persistFn(ctx)
}

func applyTelegramRuntimeHandover(sess *telegramSession, change engine.RuntimeSwitch) {
	if sess == nil || change.Refusal == nil {
		return
	}
	if sess.runtime != nil {
		if change.TargetProvider != nil {
			sess.runtime.Provider = change.TargetProvider
			sess.runtime.ProviderName = change.TargetProvider.Name()
		} else if change.Provider != "" {
			sess.runtime.ProviderName = change.Provider
		}
		if change.Provider != "" {
			sess.runtime.ProviderKey = change.Provider
		}
		sess.runtime.ModelName = change.Model
	}
	sess.reasoningEffort = change.ReasoningEffort
	providerKey := strings.TrimSpace(change.Provider)
	if providerKey == "" && sess.runtime != nil {
		providerKey = strings.TrimSpace(sess.runtime.ProviderKey)
	}
	if providerKey == "" && sess.meta != nil {
		providerKey = strings.TrimSpace(sess.meta.ProviderKey)
	}
	model := strings.TrimSpace(change.Model)
	if providerKey != "" || model != "" {
		sess.handoverSelection = &TelegramSessionSelection{
			ProviderKey: providerKey,
			Model:       model,
		}
	}
}

// TelegramSessionSelection carries a sticky provider/model selection across a
// Telegram process reload after a refusal handover.
type TelegramSessionSelection struct {
	SessionID   string `json:",omitempty"`
	ProviderKey string `json:",omitempty"`
	Model       string `json:",omitempty"`
}

type telegramSessionSelectionKey struct{}

// WithTelegramSessionSelection attaches a sticky provider/model selection to
// ctx for Settings.NewSession when restoring a handed-over Telegram chat.
func WithTelegramSessionSelection(ctx context.Context, sel TelegramSessionSelection) context.Context {
	sel.SessionID = strings.TrimSpace(sel.SessionID)
	sel.ProviderKey = strings.TrimSpace(sel.ProviderKey)
	sel.Model = strings.TrimSpace(sel.Model)
	if sel.ProviderKey == "" && sel.Model == "" {
		return ctx
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, telegramSessionSelectionKey{}, sel)
}

// TelegramSessionSelectionFromContext returns the sticky Telegram reload
// selection carried by ctx, if any.
func TelegramSessionSelectionFromContext(ctx context.Context) (TelegramSessionSelection, bool) {
	if ctx == nil {
		return TelegramSessionSelection{}, false
	}
	sel, ok := ctx.Value(telegramSessionSelectionKey{}).(TelegramSessionSelection)
	if !ok || (sel.ProviderKey == "" && sel.Model == "") {
		return TelegramSessionSelection{}, false
	}
	return sel, true
}

// ProviderAndModel formats sel as runner-compatible provider and model overrides.
func (s TelegramSessionSelection) ProviderAndModel() (provider, model string) {
	p, m := strings.TrimSpace(s.ProviderKey), strings.TrimSpace(s.Model)
	if p != "" && m != "" {
		return p + ":" + m, ""
	}
	return p, m
}

func cloneTelegramSessionSelection(sel *TelegramSessionSelection) *TelegramSessionSelection {
	if sel == nil {
		return nil
	}
	cp := *sel
	return &cp
}

func withTelegramReloadSelection(ctx context.Context, saved telegramReloadChat) context.Context {
	if saved.HandoverSelection == nil {
		return ctx
	}
	sel := *saved.HandoverSelection
	if sel.SessionID == "" && saved.Meta != nil {
		sel.SessionID = saved.Meta.ID
	}
	return WithTelegramSessionSelection(ctx, sel)
}

func (sess *telegramSession) reloadHandoverSelection() *TelegramSessionSelection {
	if sess == nil || sess.handoverSelection == nil {
		return nil
	}
	sel := cloneTelegramSessionSelection(sess.handoverSelection)
	if sel.SessionID == "" && sess.meta != nil {
		sel.SessionID = sess.meta.ID
	}
	return sel
}

func (s *telegramTurnHandoverState) hasSwitched() bool {
	if s == nil {
		return false
	}
	s.producedMu.Lock()
	defer s.producedMu.Unlock()
	return s.switched
}

func telegramHasEventMessages(messages []core.Message) bool {
	for _, msg := range messages {
		if msg.Role == core.RoleEvent {
			return true
		}
	}
	return false
}

func (s *telegramTurnHandoverState) buildActiveHistoryLocked(activeHistory, produced []core.Message, activeProducedStart int, fallback string) []core.Message {
	var out []core.Message
	if s != nil && s.switched && s.handoverProducedIdx >= activeProducedStart {
		cut := min(s.handoverProducedIdx, len(produced))
		out = append(out, refusalhandover.StripProviderReplay(activeHistory)...)
		out = append(out, refusalhandover.StripProviderReplay(produced[activeProducedStart:cut])...)
		out = append(out, produced[cut:]...)
	} else {
		out = append(append([]core.Message{}, activeHistory...), produced[activeProducedStart:]...)
	}
	if fallback != "" {
		out = append(out, core.AssistantText(fallback))
	}
	return out
}

func (s *telegramTurnHandoverState) applyReplayBoundary(baseHistoryLen int, addedUser bool) {
	if s == nil || s.sess == nil {
		return
	}
	s.producedMu.Lock()
	switched := s.switched
	handoverIdx := s.handoverProducedIdx
	s.producedMu.Unlock()
	if !switched {
		return
	}
	userOffset := 0
	if addedUser {
		userOffset = 1
	}
	s.sess.replayBoundary = baseHistoryLen + userOffset + handoverIdx
}

func stripTelegramReplayPrefix(history []core.Message, boundary int) []core.Message {
	if boundary <= 0 || len(history) == 0 {
		return history
	}
	cut := min(boundary, len(history))
	out := make([]core.Message, 0, len(history))
	out = append(out, refusalhandover.StripProviderReplay(history[:cut])...)
	out = append(out, history[cut:]...)
	return out
}

func telegramHasConversationMessages(messages []core.Message) bool {
	for _, msg := range messages {
		if msg.Role != core.RoleEvent {
			return true
		}
	}
	return false
}

func telegramRunnerProviderModel(rt *SessionRuntime) (string, string) {
	if rt == nil {
		return "", ""
	}
	return strings.TrimSpace(rt.ProviderKey), strings.TrimSpace(rt.ModelName)
}

func (q *telegramStoreOpQueue) runSync(ctx context.Context, op string, fn func(context.Context) error) error {
	if q == nil || fn == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	errCh := make(chan error, 1)
	storeOp := telegramStoreOp{ctx: ctx, op: op, fn: fn, errCh: errCh}

	q.mu.Lock()
	if q.closed {
		q.mu.Unlock()
		return fmt.Errorf("%s: persistence queue closed", op)
	}
	q.enqueueWG.Add(1)
	q.mu.Unlock()
	defer q.enqueueWG.Done()

	select {
	case q.ops <- storeOp:
	case <-q.closedCh:
		return fmt.Errorf("%s: persistence queue closed", op)
	case <-ctx.Done():
		return ctx.Err()
	}
	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (q *telegramStoreOpQueue) runSyncOp(op telegramStoreOp) error {
	if op.fn == nil {
		return nil
	}
	ctx := op.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	storeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	err := op.fn(storeCtx)
	if err != nil {
		log.Printf("[telegram] %s failed for %s: %v", op.op, q.sessionID, err)
		q.markDegraded(op.op + " failed")
	}
	return err
}

func (f *telegramReplyFinalizer) flushRefusalNotices() {
	if f == nil || f.events == nil || f.presentation == nil {
		return
	}
	for _, notice := range f.events.TakeNotices() {
		f.presentation.sendNotice(notice)
	}
}

func (f *telegramReplyFinalizer) recordModelUsage(storeCtx context.Context, metrics core.TurnMetrics, turns int) error {
	buckets := f.handover.modelUsageSnapshot()
	if len(buckets) == 0 {
		return f.manager.store.RecordModelUsage(storeCtx, f.sess.meta.ID, session.NewModelUsage(f.sess.meta.Model, session.ModelUsageMain, metrics.Usage(), turns, metrics.ToolCalls))
	}
	for _, bucket := range buckets {
		model := cmp.Or(bucket.Model, f.sess.meta.Model)
		if err := f.manager.store.RecordModelUsage(storeCtx, f.sess.meta.ID, session.NewModelUsage(model, session.ModelUsageMain, bucket.Usage, bucket.Turns, bucket.ToolCalls)); err != nil {
			return err
		}
	}
	return nil
}
