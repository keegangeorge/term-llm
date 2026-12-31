package runtime

import (
	"cmp"
	"context"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/run"
	"github.com/term-llm/term-llm/internal/runtimeoutput"
	"github.com/term-llm/term-llm/internal/session"
)

// WithProgressivePersistence wraps the ordered callbacks of a progressive job.
// The switch writer updates sess before the next turn can charge its usage.
func WithProgressivePersistence(req run.Request, eng *engine.Engine, store session.Store, sess *session.Session) run.Request {
	wrapped := req
	turnStartTime := time.Now()
	wrapped.OnRuntimeSwitch = func(ctx context.Context, change engine.RuntimeSwitch) error {
		if _, err := session.PersistRefusalHandover(ctx, store, sess.ID, change); err != nil {
			return err
		}
		session.ApplyRefusalHandover(sess, change)
		return nil
	}
	wrapped.OnResponseCompleted = func(cbCtx context.Context, turnIndex int, assistantMsg core.Message, metrics core.TurnMetrics) error {
		sessionMsg := session.NewMessage(sess.ID, assistantMsg, -1)
		sessionMsg.DurationMs = time.Since(turnStartTime).Milliseconds()
		if err := store.AddMessage(cbCtx, sess.ID, sessionMsg); err != nil {
			return err
		}
		if req.OnResponseCompleted != nil {
			return req.OnResponseCompleted(cbCtx, turnIndex, assistantMsg, metrics)
		}
		return nil
	}
	wrapped.OnTurnCompleted = func(cbCtx context.Context, turnIndex int, turnMessages []core.Message, metrics core.TurnMetrics) error {
		for _, msg := range turnMessages {
			sessionMsg := session.NewMessage(sess.ID, msg, -1)
			if msg.Role == core.RoleAssistant {
				sessionMsg.DurationMs = time.Since(turnStartTime).Milliseconds()
			}
			if err := store.AddMessage(cbCtx, sess.ID, sessionMsg); err != nil {
				return err
			}
		}
		if err := store.UpdateMetrics(cbCtx, sess.ID, 1, metrics.ToolCalls, metrics.InputTokens, metrics.OutputTokens, metrics.CachedInputTokens, metrics.CacheWriteTokens); err != nil {
			runtimeoutput.Logf("[runner] session UpdateMetrics failed for %s: %v", sess.ID, err)
		} else {
			RecordStoreModelUsage(cbCtx, store, sess.ID, sess.Model, session.ModelUsageMain, metrics.Usage(), 1, metrics.ToolCalls)
		}
		if total, count, window := eng.ContextEstimateSnapshotFor(cmp.Or(sess.ProviderKey, sess.Provider), sess.Model); total > 0 {
			if err := store.UpdateContextEstimate(cbCtx, sess.ID, total, count, window); err != nil {
				runtimeoutput.Logf("[runner] session UpdateContextEstimate failed for %s: %v", sess.ID, err)
			}
		}
		if req.OnTurnCompleted != nil {
			return req.OnTurnCompleted(cbCtx, turnIndex, turnMessages, metrics)
		}
		return nil
	}
	wrapped.OnSyntheticUserMessage = func(cbCtx context.Context, msg core.Message) error {
		turnStartTime = time.Now()
		if err := store.AddMessage(cbCtx, sess.ID, session.NewMessage(sess.ID, msg, -1)); err != nil {
			return err
		}
		if req.OnSyntheticUserMessage != nil {
			return req.OnSyntheticUserMessage(cbCtx, msg)
		}
		return nil
	}
	return wrapped
}
