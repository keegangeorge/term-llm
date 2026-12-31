package serve

import (
	"cmp"
	"context"
	"fmt"
	"sync"

	"github.com/term-llm/term-llm/internal/app/serve/modelswap"
	"github.com/term-llm/term-llm/internal/llm/core"
)

type responseEffortChangeKey struct{}

type responseEffortChange struct {
	sessionID, effort string
	// wholeRequest makes the session follow the model and effort that the run
	// uses, for clients that name a model in every request.
	wholeRequest bool
	once         sync.Once
	record       *modelswap.Switch
	err          error
}

// Presence, including an empty effort (provider default), authorizes a change
// for this session only. Children and suspended resumes must not reapply it.
func withResponseEffortChange(ctx context.Context, sessionID, effort string) context.Context {
	return context.WithValue(ctx, responseEffortChangeKey{}, &responseEffortChange{sessionID: sessionID, effort: effort})
}

// withRequestModel makes sessionID follow the model its next run asks for.
func withRequestModel(ctx context.Context, sessionID string) context.Context {
	return context.WithValue(ctx, responseEffortChangeKey{}, &responseEffortChange{sessionID: sessionID, wholeRequest: true})
}

// acceptResponseEffortChange runs under rt.mu after admission. The change
// retargets the provider via core.Request; acceptance does not wait for
// inference success. A first turn sets the model, which is not a switch.
func (rt *serveRuntime) acceptResponseEffortChange(ctx context.Context, req core.Request, firstTurn bool) (*modelswap.Switch, error) {
	change, _ := ctx.Value(responseEffortChangeKey{}).(*responseEffortChange)
	if change == nil || change.sessionID != req.SessionID || rt.store == nil || req.SessionID == "" {
		return nil, nil
	}
	change.once.Do(func() {
		if !change.wholeRequest {
			change.record, change.err = rt.responseSettingsSwitch(ctx, req.SessionID, "", change.effort)
			return
		}
		change.record, change.err = rt.responseSettingsSwitch(ctx, req.SessionID, req.Model, req.ReasoningEffort)
		if sess := change.record.Session(); sess != nil && firstTurn {
			change.record, change.err = nil, rt.store.Update(ctx, sess)
			rt.sessionMeta = sess
		}
	})
	return change.record, change.err
}

// sessionModel returns the model and effort of an existing session that rt runs,
// for requests that do not name them.
func (s *serveServer) sessionModel(ctx context.Context, sessionID string, rt *serveRuntime) (model, effort string) {
	settings := s.persistedRuntimeSettings(ctx, sessionID, "")
	if settings.provider != runtimeProviderKey(rt) || settings.model == "unknown" {
		return "", ""
	}
	return settings.model, settings.effort
}

// responseSettingsSwitch returns the switch to model and effort, or nil if the
// session already uses them. Without a model only the effort changes; with the
// session's own model an empty effort changes nothing. Recording the switch
// saves the new settings.
func (rt *serveRuntime) responseSettingsSwitch(ctx context.Context, sessionID, model, effort string) (*modelswap.Switch, error) {
	// Read fresh metadata rather than overwriting accounting or ownership from
	// the runtime's potentially older sessionMeta snapshot.
	sess, err := rt.store.Get(ctx, sessionID)
	if err != nil {
		return nil, fmt.Errorf("load session for reasoning effort change: %w", err)
	}
	if sess == nil {
		return nil, fmt.Errorf("session %q not found for reasoning effort change", sessionID)
	}
	// Older sessions keep the effort as a suffix of the model.
	provider := runtimeProviderKey(rt)
	previous, previousEffort := normalizeProviderModelEffort(provider, sess.Model, sess.ReasoningEffort)
	sameModel := model == "" || model == previous
	if sameModel && (effort == previousEffort || model != "" && effort == "") {
		rt.sessionMeta = sess
		return nil, nil
	}
	if sameModel {
		model = previous
	} else {
		sess.LastContextWindow = 0 // It described the previous model.
	}
	sess.Model, sess.ReasoningEffort = model, effort
	current := rt.selection()
	marker := modelswap.SameProvider(provider, cmp.Or(previous, current.Model), previousEffort, cmp.Or(model, current.Model), effort, "")
	return modelswap.NewSessionSwitch(sess, marker), nil
}
