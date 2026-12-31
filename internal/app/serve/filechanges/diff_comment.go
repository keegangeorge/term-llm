package filechanges

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
)

// Limits of one diff comment.
const (
	DiffCommentMaxPathBytes        = 1024
	DiffCommentMaxLineBytes        = 8 * 1024
	DiffCommentMaxInstructionBytes = 8 * 1024
	DiffCommentMaxPayloadBytes     = 32 * 1024
)

// ParseDiffComment reads and validates a comment a user left on a diff line.
func ParseDiffComment(raw json.RawMessage) (*core.DiffComment, error) {
	var comment core.DiffComment
	if err := json.Unmarshal(raw, &comment); err != nil {
		return nil, fmt.Errorf("invalid diff_comment metadata: %w", err)
	}
	comment.ID = strings.TrimSpace(comment.ID)
	comment.ParentID = strings.TrimSpace(comment.ParentID)
	comment.Path = strings.TrimSpace(comment.Path)
	var scopeOK bool
	comment.Scope, scopeOK = NormalizeScope(comment.Scope)
	comment.Side = strings.ToLower(strings.TrimSpace(comment.Side))
	comment.Instruction = strings.TrimSpace(comment.Instruction)
	if comment.ID == "" || len(comment.ID) > 200 {
		return nil, fmt.Errorf("diff_comment.id is required and must be at most 200 characters")
	}
	if len(comment.ParentID) > 200 {
		return nil, fmt.Errorf("diff_comment.parent_id must be at most 200 characters")
	}
	if comment.Path == "" || len(comment.Path) > DiffCommentMaxPathBytes {
		return nil, fmt.Errorf("diff_comment.path is required and must be at most %d bytes", DiffCommentMaxPathBytes)
	}
	if !scopeOK {
		return nil, fmt.Errorf("diff_comment.scope must be one of %s", ScopeNames())
	}
	if comment.Side != "old" && comment.Side != "new" {
		return nil, fmt.Errorf("diff_comment.side must be old or new")
	}
	if comment.Line <= 0 {
		return nil, fmt.Errorf("diff_comment.line must be positive")
	}
	_, turnScope := ScopeRunWindow(comment.Scope)
	if turnScope && comment.FileChangeSeq <= 0 {
		return nil, fmt.Errorf("diff_comment.file_change_seq must be positive for %s", comment.Scope)
	}
	if !turnScope && comment.FileChangeSeq != 0 {
		return nil, fmt.Errorf("diff_comment.file_change_seq must be zero for Git diff scopes")
	}
	if len(comment.LineText) > DiffCommentMaxLineBytes {
		return nil, fmt.Errorf("diff_comment.line_text must be at most %d bytes", DiffCommentMaxLineBytes)
	}
	if comment.Instruction == "" || len(comment.Instruction) > DiffCommentMaxInstructionBytes {
		return nil, fmt.Errorf("diff_comment.instruction is required and must be at most %d bytes", DiffCommentMaxInstructionBytes)
	}
	if len(comment.ContextBefore) > 4 || len(comment.ContextAfter) > 4 {
		return nil, fmt.Errorf("diff_comment context is limited to four lines on each side")
	}
	totalBytes := len(comment.ID) + len(comment.ParentID) + len(comment.Path) + len(comment.Scope) + len(comment.Side) + len(comment.LineText) + len(comment.Instruction)
	for _, contextLines := range [][]core.DiffCommentContextLine{comment.ContextBefore, comment.ContextAfter} {
		for i := range contextLines {
			contextLines[i].Side = strings.ToLower(strings.TrimSpace(contextLines[i].Side))
			if contextLines[i].Side != "old" && contextLines[i].Side != "new" || contextLines[i].Line <= 0 {
				return nil, fmt.Errorf("diff_comment context lines require an old/new side and positive line")
			}
			if len(contextLines[i].Text) > DiffCommentMaxLineBytes {
				return nil, fmt.Errorf("diff_comment context line text must be at most %d bytes", DiffCommentMaxLineBytes)
			}
			totalBytes += len(contextLines[i].Side) + len(contextLines[i].Text)
		}
	}
	if totalBytes > DiffCommentMaxPayloadBytes {
		return nil, fmt.Errorf("diff_comment text payload must be at most %d bytes", DiffCommentMaxPayloadBytes)
	}
	return &comment, nil
}
