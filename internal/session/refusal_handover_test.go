package session

import (
	"context"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestPersistRefusalHandoverAtomic(t *testing.T) {
	for _, name := range []string{"success", "write failure"} {
		t.Run(name, func(t *testing.T) {
			f := newSwitchCommitFixture(t, false)
			must.NoErr(t, f.store.UpdateContextEstimate(t.Context(), f.id, 130, 5, 200))
			before, rows, rev := f.snapshot(t)
			if name == "write failure" {
				must.NoErr(t, must.ErrOf(f.store.db.ExecContext(t.Context(), `CREATE TRIGGER reject_target_model BEFORE UPDATE OF model ON sessions WHEN NEW.model='b' BEGIN SELECT RAISE(ABORT,'injected model update failure'); END`)))
			}
			change := engine.RuntimeSwitch{TargetProvider: mockprovider.NewMockProvider("Display"), PreviousProvider: "old", PreviousModel: before.Model, Provider: "target", Model: "b", BoundaryID: "b1", Refusal: &core.RefusalError{Type: core.RefusalTypePolicy, Explanation: "flagged"}}
			msg, err := PersistRefusalHandover(t.Context(), f.store, f.id, change)
			sess, after, newRev := f.snapshot(t)
			if name == "write failure" {
				if err == nil || msg != nil || newRev != rev || len(rows) != len(after) || sess.ProviderKey != before.ProviderKey || sess.Model != before.Model {
					t.Fatalf("write failure did not roll back: %v %+v", err, sess)
				}
				return
			}
			must.NoErr(t, err)
			if msg == nil || len(after) != len(rows)+1 || sess.ProviderKey != "target" || sess.Provider != "Display" || sess.Model != "b" || sess.ReasoningEffort != "" || sess.LastTotalTokens != 0 || sess.LastContextWindow != 0 {
				t.Fatalf("handover session = %+v; message = %+v", sess, msg)
			}
			marker, ok := core.ParseModelSwapMarker(after[len(rows)].ToLLMMessage())
			if !ok || marker.BoundaryID != "b1" || marker.Refusal == nil || marker.Refusal.Message != "flagged" {
				t.Fatalf("marker = %+v", marker)
			}
		})
	}
}

// Simulate a workspace edit after the handover read but before its transaction.
type workspaceUpdateStore struct{ Store }

func (s workspaceUpdateStore) AddMessage(ctx context.Context, id string, msg *Message) error {
	row, err := s.Get(ctx, id)
	if err != nil {
		return err
	}
	row.CWD = "new-dir"
	if err := s.Update(ctx, row); err != nil {
		return err
	}
	return s.Store.AddMessage(ctx, id, msg)
}

func TestPersistRefusalHandoverPreservesWorkspaceEdit(t *testing.T) {
	f := newSwitchCommitFixture(t, false)
	_, err := PersistRefusalHandover(t.Context(), workspaceUpdateStore{f.store}, f.id, engine.RuntimeSwitch{
		PreviousProvider: "old", PreviousModel: "a", Provider: "target", Model: "b", BoundaryID: "b1",
		Refusal: &core.RefusalError{Type: core.RefusalTypePolicy},
	})
	must.NoErr(t, err)
	after, _, _ := f.snapshot(t)
	if after.CWD != "new-dir" || after.Model != "b" {
		t.Fatalf("workspace/model after handover = %q/%q", after.CWD, after.Model)
	}
}
