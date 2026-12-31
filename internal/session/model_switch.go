package session

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session/compactiondb"
)

// SwitchCommit is what a model switch changes besides its marker row. The next
// transcript write made with its context saves both in one transaction, so the
// transcript and the session never disagree about which model is active.
type SwitchCommit struct {
	// Session is saved with its new model and effort.
	Session *Session
	// ModelOnly leaves concurrent workspace and agent settings untouched.
	ModelOnly bool
	// WithContextEstimate also saves Session's context reading.
	WithContextEstimate bool

	// Opening settles the enclosing manual switch when the new boundary
	// depends on it. Its existing row keeps its ID and stream coordinates.
	Opening *Message

	// Context, if any, starts a new active context, such as a handover briefing.
	// It goes before the row BeforeID or, without one, after the row AfterID.
	// Rows from there on follow it and keep their IDs; earlier ones become the
	// archive.
	Context           []Message
	BeforeID, AfterID int64
	CacheRoutingID    string

	// KeepRedo says that the write is not part of the conversation, so undone
	// turns can still be restored after it.
	KeepRedo bool

	applied bool
}

// Applied reports whether the store carried out the commit. It is meaningful
// only after the transcript write succeeded, and stays false for stores without
// transactional support.
func (c *SwitchCommit) Applied() bool { return c != nil && c.applied }

type switchCommitKey struct{}

// WithSwitchCommit attaches commit to the transcript write made with ctx.
func WithSwitchCommit(ctx context.Context, commit *SwitchCommit) context.Context {
	if commit == nil {
		return ctx
	}
	return context.WithValue(ctx, switchCommitKey{}, commit)
}

type transcriptTx interface {
	sqliteQueryExecer
	PrepareContext(context.Context, string) (*sql.Stmt, error)
}

// finishTranscriptWriteTx completes a transcript write that reached rev: it
// applies an attached switch and proves that the writing run still owns the
// session. Every writer calls it last, right before COMMIT.
func (s *SQLiteStore) finishTranscriptWriteTx(ctx context.Context, tx transcriptTx, sessionID string, rev int64) error {
	if commit := switchCommitFrom(ctx); commit != nil {
		if err := s.applySwitchCommitTx(ctx, tx, sessionID, commit); err != nil {
			return err
		}
		commit.applied = true
	}
	return checkpointResponseRunFenceTx(ctx, tx, sessionID, rev)
}

func switchCommitFrom(ctx context.Context) *SwitchCommit {
	commit, _ := ctx.Value(switchCommitKey{}).(*SwitchCommit)
	return commit
}

func (s *SQLiteStore) applySwitchCommitTx(ctx context.Context, tx transcriptTx, sessionID string, commit *SwitchCommit) error {
	if commit.Session != nil {
		if commit.Session.ID != sessionID {
			return fmt.Errorf("model switch of session %q written to session %q", commit.Session.ID, sessionID)
		}
		if err := s.saveSwitchedSessionTx(ctx, tx, commit); err != nil {
			return fmt.Errorf("save model switch: %w", err)
		}
	}
	if commit.Opening != nil {
		if err := s.settleSwitchMarkerTx(ctx, tx, sessionID, commit.Opening); err != nil {
			return fmt.Errorf("settle opening model switch: %w", err)
		}
	}
	if len(commit.Context) == 0 {
		return nil
	}
	if err := s.openContextTx(ctx, tx, sessionID, commit); err != nil {
		return fmt.Errorf("open context of model switch: %w", err)
	}
	return nil
}

// saveSwitchedSessionTx saves only what a switch decides. The rest of
// commit.Session was read before this transaction and may be out of date, for
// example the title. commit.Session gets the values that were saved.
func (s *SQLiteStore) saveSwitchedSessionTx(ctx context.Context, tx transcriptTx, commit *SwitchCommit) error {
	target := commit.Session
	row := tx.QueryRowContext(ctx, "SELECT "+s.sessionSelectCols()+" FROM sessions WHERE id = ?", target.ID)
	saved, err := scanSessionRow(row, s.hasGeneratedTitles, s.hasCacheWriteTokens, s.hasCompactionSeq, s.hasCompactionCount, s.hasTitleSkippedAt, s.hasLastTotalTokens, s.hasLastMessageCount)
	if err != nil {
		return err
	}
	if saved == nil {
		return ErrNotFound
	}
	saved.Provider, saved.ProviderKey, saved.Model = target.Provider, target.ProviderKey, target.Model
	saved.ReasoningEffort, saved.ReasoningMode = target.ReasoningEffort, target.ReasoningMode
	saved.LastTotalTokens, saved.LastMessageCount, saved.LastContextWindow = target.LastTotalTokens, target.LastMessageCount, target.LastContextWindow
	if !commit.ModelOnly {
		saved.Agent, saved.Tools, saved.CWD, saved.WorktreeDir = target.Agent, target.Tools, target.CWD, target.WorktreeDir
		saved.ProjectName = target.ProjectName
	}
	if err := s.update(ctx, tx, saved, commit.WithContextEstimate); err != nil {
		return err
	}
	*target = *saved
	return nil
}

func (s *SQLiteStore) openContextTx(ctx context.Context, tx transcriptTx, sessionID string, commit *SwitchCommit) error {
	if !s.hasCompactionSeq {
		return errors.New("session database has no context boundary")
	}
	anchor, first := commit.BeforeID, 0
	if anchor == 0 {
		anchor, first = commit.AfterID, 1
	}
	var sequence, boundary int
	var opened sql.NullTime
	if err := tx.QueryRowContext(ctx, `SELECT m.sequence, m.created_at, COALESCE(s.compaction_seq, -1) FROM messages m JOIN sessions s ON s.id = m.session_id WHERE m.id = ? AND m.session_id = ?`,
		anchor, sessionID).Scan(&sequence, &opened, &boundary); err != nil {
		return fmt.Errorf("find where the context starts: %w", err)
	}
	if first += sequence; first < boundary {
		return errors.New("the conversation was compacted during the switch")
	}

	rows := append([]Message(nil), commit.Context...)
	for i := range rows {
		rows[i].CreatedAt = opened.Time
	}
	parts, err := prepareReplacementMessageParts(rows, s.cfg.StripImageBase64)
	if err != nil {
		return err
	}
	// Sequences are unique, so move the later rows out of the way before
	// renumbering them.
	parked := -(first + len(rows)) - 1
	for _, step := range []struct {
		query string
		args  []any
	}{
		{`UPDATE messages SET sequence = -(sequence + ?) - 1 WHERE session_id = ? AND sequence >= ?`, []any{len(rows), sessionID, first}},
		{`UPDATE messages SET sequence = -sequence - 1 WHERE session_id = ? AND sequence <= ?`, []any{sessionID, parked}},
	} {
		if _, err := tx.ExecContext(ctx, step.query, step.args...); err != nil {
			return fmt.Errorf("move later rows: %w", err)
		}
	}
	if err := insertReplacementMessagesTx(ctx, tx, sessionID, rows, parts, 0, first, true); err != nil {
		return err
	}
	return compactiondb.Advance(ctx, tx, sessionID, first, commit.CacheRoutingID, s.hasCompactionCount, s.hasCacheRoutingID && commit.CacheRoutingID != "")
}

// settleOrphanedSwitchesTx gives status to a switch that responseID started and
// never settled, and to the changes made after it in that turn, which depended on
// it. A switch that took effect was settled when it was committed.
func (s *SQLiteStore) settleOrphanedSwitchesTx(ctx context.Context, tx *sql.Tx, sessionID, responseID, status string) (changed bool, err error) {
	if !s.hasMessageStreamIdentity {
		return false, nil
	}
	rows, err := queryMessages(ctx, tx, "load orphaned model switches", `SELECT `+s.messageSelectCols()+` FROM messages WHERE session_id = ? AND response_id = ? AND role = 'event' ORDER BY sequence`, sessionID, responseID)
	if err != nil {
		return false, err
	}
	for _, row := range rows {
		msg := row.ToLLMMessage()
		marker, ok := core.ParseModelSwapMarker(msg)
		if !ok || !changed && marker.Status != core.ModelSwapStarted {
			continue
		}
		marker.Status, marker.DisplayText = status, ""
		settled := NewMessage(sessionID, core.ModelSwapEventMessage(marker), row.Sequence)
		settled.ID = row.ID
		if err := s.settleSwitchMarkerTx(ctx, tx, sessionID, settled); err != nil {
			return false, fmt.Errorf("settle unfinished model switch: %w", err)
		}
		changed = true
	}
	return changed, nil
}

func (s *SQLiteStore) settleSwitchMarkerTx(ctx context.Context, tx sqliteExecer, sessionID string, settled *Message) error {
	parts, err := settled.PartsJSONForStorage(s.cfg.StripImageBase64)
	if err != nil {
		return fmt.Errorf("encode model switch: %w", err)
	}
	result, err := tx.ExecContext(ctx, `UPDATE messages SET parts = ?, text_content = ? WHERE id = ? AND session_id = ? AND role = 'event'`, parts, settled.TextContent, settled.ID, sessionID)
	if err != nil {
		return err
	}
	if n, err := result.RowsAffected(); err != nil {
		return err
	} else if n != 1 {
		return ErrNotFound
	}
	return nil
}

// keptOnUndo reports whether msg records a switch that is still in effect once
// its turn is undone: undo restores the conversation, not the earlier model.
func keptOnUndo(msg Message) bool {
	marker, ok := core.ParseModelSwapMarker(msg.ToLLMMessage())
	return ok && (marker.Status == "" || marker.Status == core.ModelSwapSucceeded)
}

// splitUndoSuffix separates the rows undo removes from the ones it keeps.
func splitUndoSuffix(suffix []Message) (removed []Message, keptIDs string, err error) {
	kept := []int64{}
	for _, msg := range suffix {
		if keptOnUndo(msg) {
			kept = append(kept, msg.ID)
		} else {
			removed = append(removed, msg)
		}
	}
	data, err := json.Marshal(kept)
	return removed, string(data), err
}

// openingBriefingSQL matches a handover briefing up to the sequence given as
// argument. Where one opens the active context, possibly after the system
// prompt, it is no more a prompt than a compaction summary is.
const openingBriefingSQL = `(sequence <= ? AND substr(COALESCE(text_content, ''), 1, 17) = '[Agent Handover: ')`

// nextSequenceKeepingRedo returns the first sequence after next that no undone
// row needs when it is restored.
func (s *SQLiteStore) nextSequenceKeepingRedo(ctx context.Context, exec sqliteQueryExecer, sessionID string, next int) (int, error) {
	if !s.hasTranscriptRev {
		return next, nil
	}
	var reserved int
	if err := exec.QueryRowContext(ctx, `SELECT COALESCE(MAX(json_extract(row.value, '$.sequence')), -1) FROM session_redo r, json_each(r.suffix) row WHERE r.session_id = ?`, sessionID).Scan(&reserved); err != nil {
		return 0, fmt.Errorf("find sequences of undone rows: %w", err)
	}
	return max(next, reserved+1), nil
}
