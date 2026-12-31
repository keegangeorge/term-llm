package session

import (
	"context"
	"fmt"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
)

// ApplyRefusalHandover updates the local session without carrying provider-specific
// settings and context measurements over to a different model.
func ApplyRefusalHandover(sess *Session, change engine.RuntimeSwitch) {
	if sess == nil || change.Refusal == nil {
		return
	}
	sess.Provider, sess.ProviderKey = change.Provider, change.Provider
	if change.TargetProvider != nil {
		sess.Provider = change.TargetProvider.Name()
	}
	sess.Model, sess.ReasoningEffort, sess.ReasoningMode = change.Model, change.ReasoningEffort, ""
	sess.LastTotalTokens, sess.LastMessageCount, sess.LastContextWindow = 0, 0, 0
	sess.LastModelSelection = nil
}

// PersistRefusalHandover is the switch callback for local hosts. The web host
// writes the same marker through its fenced, ordered transcript writer instead.
func PersistRefusalHandover(ctx context.Context, store Store, sessionID string, change engine.RuntimeSwitch) (*Message, error) {
	if change.Refusal == nil {
		return nil, nil
	}
	msg := NewMessage(sessionID, core.ModelSwapEventMessage(change.ModelSwapMarker("")), -1)
	if store == nil || sessionID == "" {
		return msg, nil
	}
	sess, err := store.Get(ctx, sessionID)
	if err != nil {
		return nil, fmt.Errorf("load session for refusal handover: %w", err)
	}
	if sess == nil {
		return nil, ErrNotFound
	}
	ApplyRefusalHandover(sess, change)
	msg.TurnIndex = sess.UserTurns
	commit := &SwitchCommit{Session: sess, WithContextEstimate: true, ModelOnly: true}
	if err := store.AddMessage(WithSwitchCommit(ctx, commit), sessionID, msg); err != nil {
		return nil, fmt.Errorf("record refusal handover: %w", err)
	}
	if !commit.Applied() {
		if err := store.Update(ctx, sess); err != nil {
			return nil, fmt.Errorf("update session after refusal: %w", err)
		}
	}
	return msg, nil
}

// EventMessageStore reads event rows for a batch of sessions without loading
// their prompts, tool outputs or attachments into a parent activity snapshot.
type EventMessageStore interface {
	GetEventMessages(context.Context, []string) ([]Message, error)
}

func (s *SQLiteStore) GetEventMessages(ctx context.Context, sessionIDs []string) ([]Message, error) {
	if len(sessionIDs) == 0 {
		return nil, nil
	}
	args := make([]any, len(sessionIDs))
	for i, id := range sessionIDs {
		args[i] = id
	}
	query := `SELECT ` + s.messageSelectCols() + ` FROM messages WHERE role = 'event' AND session_id IN (` + strings.Repeat("?,", len(args)-1) + `?) ORDER BY session_id, sequence`
	return queryMessages(ctx, s.queryDB(), "load transcript events", query, args...)
}
