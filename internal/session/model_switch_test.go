package session

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

const (
	switchTestResponse = "resp_switch"
	switchTestOwner    = "switch-owner"
	switchTestPrompt   = "continue with the new model"
	switchTestBriefing = "[Agent Handover: @old -> @new]\n\nBriefing for the next model."
)

type switchCommitFixture struct {
	store    *SQLiteStore
	id       string
	marker   Message
	promptID int64
}

func newSwitchCommitFixture(t *testing.T, prefilled bool) switchCommitFixture {
	t.Helper()
	store := newTestStore(t)
	id := NewID()
	must.NoErr(t, store.Create(t.Context(), &Session{ID: id, Provider: "old", ProviderKey: "old", Model: "old-model", ReasoningEffort: "low", Mode: ModeChat, Origin: OriginWeb, CompactionSeq: -1}))
	f := switchCommitFixture{store: store, id: id}
	prompt := core.UserText(switchTestPrompt)
	prompt.ClientMessageID = "switch-prompt"
	input := []core.Message{core.UserText("old question"), core.AssistantText("old answer"), prompt}
	if prefilled {
		input = append(input, core.AssistantText("prefilled answer"))
	}
	for _, msg := range input {
		row := NewMessage(id, msg, -1)
		must.NoErr(t, store.AddMessage(t.Context(), id, row))
		if msg.ClientMessageID != "" {
			f.promptID = row.ID
		}
	}
	f.marker = f.appendMarker(t, switchTestResponse, core.ModelSwapStarted)
	must.NoErr(t, store.AddMessage(t.Context(), id, NewMessage(id, core.AssistantText("target answer"), -1)))
	return f
}

func (f switchCommitFixture) appendMarker(t *testing.T, responseID, status string) Message {
	t.Helper()
	row := NewMessage(f.id, core.ModelSwapEventMessage(core.ModelSwapMarker{
		FromProvider: "old", FromModel: "old-model", FromEffort: "low", ToProvider: "new", ToModel: "new-model", ToEffort: "high",
		Strategy: "handover", Status: status, BoundaryID: responseID + ":switch",
	}), -1)
	row.ResponseID = responseID
	must.NoErr(t, f.store.AddMessage(t.Context(), f.id, row))
	return *row
}

func (f switchCommitFixture) snapshot(t *testing.T) (*Session, []Message, int64) {
	t.Helper()
	ctx := t.Context()
	meta, err := f.store.Get(ctx, f.id)
	must.NoErr(t, err)
	rows, err := f.store.GetMessages(ctx, f.id, 0, 0)
	must.NoErr(t, err)
	rev, err := f.store.TranscriptRev(ctx, f.id)
	must.NoErr(t, err)
	return meta, rows, rev
}

func (f switchCommitFixture) handover(t *testing.T) *SwitchCommit {
	t.Helper()
	meta, err := f.store.Get(t.Context(), f.id)
	must.NoErr(t, err)
	meta.Provider, meta.ProviderKey, meta.Model, meta.ReasoningEffort = "new", "new", "new-model", "high"
	briefing := NewMessage(f.id, core.UserText(switchTestBriefing), -1)
	ack := NewMessage(f.id, core.AssistantText("briefing received"), -1)
	ack.CompactionTail = true
	return &SwitchCommit{Session: meta, BeforeID: f.promptID, Context: []Message{*briefing, *ack}}
}

func (f switchCommitFixture) settle(ctx context.Context, status string, commit *SwitchCommit) (int64, error) {
	marker, _ := core.ParseModelSwapMarker(f.marker.ToLLMMessage())
	marker.Status, marker.DisplayText = status, ""
	row := NewMessage(f.id, core.ModelSwapEventMessage(marker), f.marker.Sequence)
	row.ID, row.ResponseID, row.TurnIndex = f.marker.ID, f.marker.ResponseID, f.marker.TurnIndex
	return f.store.UpdateStreamingMessageWithTranscriptRev(WithSwitchCommit(ctx, commit), f.id, row, true)
}

func requireStoredSwitchStatus(t *testing.T, row Message, want string) {
	t.Helper()
	if marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); !ok || marker.Status != want {
		t.Fatalf("row %d switch = %+v, want status %q", row.ID, marker, want)
	}
}

func TestSwitchCommitRollsBackTranscriptAndSessionOnError(t *testing.T) {
	for _, name := range []string{"expired-run-lease", "session-update-failure", "missing-input", "compacted-meanwhile"} {
		t.Run(name, func(t *testing.T) {
			f := newSwitchCommitFixture(t, true)
			ctx := t.Context()
			before, beforeRows, beforeRev := f.snapshot(t)
			commit := f.handover(t)
			var wantError string
			switch name {
			case "expired-run-lease":
				lease := admitAttentionRun(t, f.store, ctx, f.id, switchTestResponse, switchTestOwner, beforeRev)
				must.NoErr(t, must.ErrOf(f.store.db.ExecContext(ctx, `UPDATE serve_response_lifecycle SET lease_expires_at=0 WHERE response_id=?`, lease.ResponseID)))
				ctx = WithResponseRunFence(ctx, ResponseRunFence{ResponseID: lease.ResponseID, OwnerInstanceID: switchTestOwner, FencingToken: lease.FencingToken})
			case "session-update-failure":
				must.NoErr(t, must.ErrOf(f.store.db.ExecContext(ctx, `CREATE TRIGGER reject_target_model BEFORE UPDATE OF model ON sessions WHEN NEW.model='new-model' BEGIN SELECT RAISE(ABORT,'injected model update failure'); END`)))
				wantError = "injected model update failure"
			case "missing-input":
				commit.BeforeID = 1 << 40
				wantError = "find where the context starts"
			case "compacted-meanwhile":
				must.NoErr(t, must.ErrOf(f.store.db.ExecContext(ctx, `UPDATE sessions SET compaction_seq=? WHERE id=?`, len(beforeRows)-1, f.id)))
				before, beforeRows, beforeRev = f.snapshot(t)
				wantError = "compacted during the switch"
			}
			_, err := f.settle(ctx, core.ModelSwapSucceeded, commit)
			if (wantError == "" && !errors.Is(err, ErrResponseRunLeaseLost)) || (wantError != "" && (err == nil || !strings.Contains(err.Error(), wantError))) {
				t.Fatalf("switch commit error = %v, want %s", err, name)
			}
			after, afterRows, afterRev := f.snapshot(t)
			if !reflect.DeepEqual(beforeRows, afterRows) {
				t.Errorf("failed commit changed transcript rows or sequences: before=%+v after=%+v", beforeRows, afterRows)
			}
			if !reflect.DeepEqual(before, after) || afterRev != beforeRev {
				t.Errorf("failed commit changed session or revision: before=%+v (rev %d) after=%+v (rev %d)", before, beforeRev, after, afterRev)
			}
		})
	}
}

func TestSwitchCommitInsertsBriefingBeforeInputWithoutReplacingRows(t *testing.T) {
	f := newSwitchCommitFixture(t, true)
	ctx := t.Context()
	_, before, startRev := f.snapshot(t)
	lease := admitAttentionRun(t, f.store, ctx, f.id, switchTestResponse, switchTestOwner, startRev)
	fenced := WithResponseRunFence(ctx, ResponseRunFence{ResponseID: lease.ResponseID, OwnerInstanceID: switchTestOwner, FencingToken: lease.FencingToken, DurableOutputCount: 2})
	rev, err := f.settle(fenced, core.ModelSwapSucceeded, f.handover(t))
	must.NoErr(t, err)

	meta, after, storedRev := f.snapshot(t)
	want := []string{"old question", "old answer", switchTestBriefing, "briefing received", switchTestPrompt, "prefilled answer", "", "target answer"}
	if len(after) != len(want) || meta.Model != "new-model" || meta.ProviderKey != "new" || meta.ReasoningEffort != "high" || meta.CompactionSeq != 2 || storedRev != rev || rev != startRev+1 {
		t.Fatalf("commit = %d rows, model=%s/%s effort=%s boundary=%d rev=%d (returned %d, started %d)", len(after), meta.ProviderKey, meta.Model, meta.ReasoningEffort, meta.CompactionSeq, storedRev, rev, startRev)
	}
	for i, row := range after {
		if row.Sequence != i || (want[i] != "" && row.TextContent != want[i]) {
			t.Errorf("row %d: sequence=%d text=%q, want sequence=%d text=%q", i, row.Sequence, row.TextContent, i, want[i])
		}
	}
	for i, row := range before {
		j := i
		if i >= meta.CompactionSeq {
			j += 2
		}
		if after[j].ID != row.ID || after[j].TurnIndex != row.TurnIndex || after[j].ClientMessageID != row.ClientMessageID {
			t.Errorf("row at old sequence %d lost its identity: before=%+v after=%+v", i, row, after[j])
		}
	}
	requireStoredSwitchStatus(t, after[6], core.ModelSwapSucceeded)
	active, err := LoadActiveMessages(ctx, f.store, meta)
	must.NoErr(t, err)
	if !reflect.DeepEqual(active, after[2:]) {
		t.Fatalf("active context does not start with the briefing: %+v", active)
	}
	attention, err := f.store.FinalizeResponseRun(ctx, ResponseRunTerminal{ResponseID: lease.ResponseID, OwnerInstanceID: switchTestOwner, FencingToken: lease.FencingToken, Outcome: ResponseRunCompleted})
	must.NoErr(t, err)
	if attention.FinalRev != rev {
		t.Fatalf("lifecycle checkpoint = %d, want committed transcript revision %d", attention.FinalRev, rev)
	}
}

func TestUndoRedoModelSwitchTurnPreservesAppliedSelection(t *testing.T) {
	for _, status := range []string{core.ModelSwapSucceeded, core.ModelSwapFailed} {
		t.Run(status, func(t *testing.T) {
			f := newSwitchCommitFixture(t, false)
			ctx := t.Context()
			var commit *SwitchCommit
			if status == core.ModelSwapSucceeded {
				commit = f.handover(t)
			}
			must.NoErr(t, must.ErrOf(f.settle(ctx, status, commit)))
			before, rows, _ := f.snapshot(t)
			state, err := f.store.TranscriptMutationState(ctx, f.id)
			must.NoErr(t, err)
			undo, err := f.store.UndoLastUserTurn(ctx, f.id, state)
			must.NoErr(t, err)
			if undo.UserText != switchTestPrompt {
				t.Fatalf("undo composer = %q, want %q", undo.UserText, switchTestPrompt)
			}
			meta, afterUndo, _ := f.snapshot(t)
			wantUndo := rows[:2]
			if status == core.ModelSwapSucceeded {
				// The briefing and applied marker stay; only the prompt and answer leave.
				wantUndo = append(append([]Message(nil), rows[:4]...), rows[5])
			}
			if !reflect.DeepEqual(afterUndo, wantUndo) || meta.Model != before.Model || meta.ReasoningEffort != before.ReasoningEffort || meta.CompactionSeq != before.CompactionSeq {
				t.Fatalf("undo changed switch state: model=%q effort=%q boundary=%d rows=%+v", meta.Model, meta.ReasoningEffort, meta.CompactionSeq, afterUndo)
			}
			if status == core.ModelSwapSucceeded {
				if _, err := f.store.UndoLastUserTurn(ctx, f.id, undo.TranscriptMutationState); !errors.Is(err, ErrNothingToUndo) {
					t.Fatalf("second undo tried to undo a briefing or archived prompt: %v", err)
				}
			}
			must.NoErr(t, must.ErrOf(f.store.RedoLastUserTurn(ctx, f.id, undo.TranscriptMutationState)))
			meta, restored, _ := f.snapshot(t)
			if !reflect.DeepEqual(rows, restored) || meta.Model != before.Model || meta.ReasoningEffort != before.ReasoningEffort || meta.CompactionSeq != before.CompactionSeq {
				t.Fatalf("redo did not restore the original transcript and runtime: model=%q effort=%q boundary=%d rows=%+v", meta.Model, meta.ReasoningEffort, meta.CompactionSeq, restored)
			}
		})
	}
}

func TestEndedRunSettlesOnlyItsUncommittedSwitch(t *testing.T) {
	for _, method := range []string{"finalize", "recover-expired"} {
		t.Run(method, func(t *testing.T) {
			for _, committed := range []bool{false, true} {
				name := "started"
				if committed {
					name = "applied"
				}
				t.Run(name, func(t *testing.T) {
					ctx := t.Context()
					f := newSwitchCommitFixture(t, false)
					other := f.appendMarker(t, "another-response", core.ModelSwapStarted)
					_, _, startRev := f.snapshot(t)
					lease := admitAttentionRun(t, f.store, ctx, f.id, switchTestResponse, switchTestOwner, startRev)
					if committed {
						fenced := WithResponseRunFence(ctx, ResponseRunFence{ResponseID: lease.ResponseID, OwnerInstanceID: switchTestOwner, FencingToken: lease.FencingToken})
						must.NoErr(t, must.ErrOf(f.settle(fenced, core.ModelSwapSucceeded, f.handover(t))))
					}
					_, _, beforeRev := f.snapshot(t)
					var attention AttentionState
					wantOutcome := ResponseRunFailed
					if method == "recover-expired" {
						wantOutcome = ResponseRunOrphaned
						must.NoErr(t, must.ErrOf(f.store.db.ExecContext(ctx, `UPDATE serve_response_lifecycle SET lease_expires_at=0 WHERE response_id=?`, lease.ResponseID)))
						recovered, err := f.store.RecoverExpiredResponseRuns(ctx, 10)
						must.NoErr(t, err)
						if len(recovered) != 1 {
							t.Fatalf("recovered runs = %+v, want exactly the expired run", recovered)
						}
						attention = recovered[0]
					} else {
						var err error
						attention, err = f.store.FinalizeResponseRun(ctx, ResponseRunTerminal{ResponseID: lease.ResponseID, OwnerInstanceID: switchTestOwner, FencingToken: lease.FencingToken, Outcome: wantOutcome, FinalRev: beforeRev, DurableOutputCount: 1})
						must.NoErr(t, err)
					}
					meta, rows, rev := f.snapshot(t)
					wantStatus, wantModel, wantRev := core.ModelSwapFailed, "old-model", beforeRev+1
					if method == "recover-expired" {
						wantStatus = core.ModelSwapInterrupted
					}
					if committed {
						wantStatus, wantModel, wantRev = core.ModelSwapSucceeded, "new-model", beforeRev
					}
					if rev != wantRev || attention.FinalRev != wantRev || attention.ResponseID != lease.ResponseID || attention.Outcome != wantOutcome || meta.Model != wantModel {
						t.Errorf("settlement left model=%q rev=%d attention=%+v; want model=%q rev=%d outcome=%q", meta.Model, rev, attention, wantModel, wantRev, wantOutcome)
					}
					found := 0
					for _, row := range rows {
						switch row.ID {
						case f.marker.ID:
							found++
							requireStoredSwitchStatus(t, row, wantStatus)
						case other.ID:
							found++
							requireStoredSwitchStatus(t, row, core.ModelSwapStarted)
						}
					}
					if found != 2 {
						t.Fatalf("settlement did not preserve both marker rows: rows=%+v", rows)
					}
				})
			}
		})
	}
}

func TestSwitchCommitKeepsConcurrentTitle(t *testing.T) {
	f := newSwitchCommitFixture(t, false)
	commit := f.handover(t)
	must.NoErr(t, must.ErrOf(f.store.db.ExecContext(t.Context(), `UPDATE sessions SET name='renamed meanwhile' WHERE id=?`, f.id)))
	must.NoErr(t, must.ErrOf(f.settle(t.Context(), core.ModelSwapSucceeded, commit)))
	meta, _, _ := f.snapshot(t)
	if meta.Name != "renamed meanwhile" || meta.Model != "new-model" || commit.Session.Name != meta.Name {
		t.Fatalf("after commit name=%q model=%q, commit reports name=%q", meta.Name, meta.Model, commit.Session.Name)
	}
}

func TestSwitchCommitOpensContextAfterRow(t *testing.T) {
	f := newSwitchCommitFixture(t, false)
	_, before, _ := f.snapshot(t)
	commit := f.handover(t)
	commit.BeforeID, commit.AfterID = 0, before[len(before)-1].ID
	must.NoErr(t, must.ErrOf(f.settle(t.Context(), core.ModelSwapSucceeded, commit)))
	meta, rows, _ := f.snapshot(t)
	active, err := LoadActiveMessages(t.Context(), f.store, meta)
	must.NoErr(t, err)
	if len(rows) != len(before)+2 || meta.CompactionSeq != len(before) || !reflect.DeepEqual(active, rows[len(before):]) || active[0].TextContent != switchTestBriefing {
		t.Fatalf("boundary=%d active=%+v", meta.CompactionSeq, active)
	}
	for i, row := range before {
		if rows[i].ID != row.ID || rows[i].Sequence != row.Sequence {
			t.Fatalf("archived row %d changed: %+v -> %+v", i, row, rows[i])
		}
	}
}

func TestIdleSwitchKeepsRedo(t *testing.T) {
	f := newSwitchCommitFixture(t, false)
	ctx := t.Context()
	must.NoErr(t, must.ErrOf(f.settle(ctx, core.ModelSwapFailed, nil)))
	_, before, _ := f.snapshot(t)
	state, err := f.store.TranscriptMutationState(ctx, f.id)
	must.NoErr(t, err)
	must.NoErr(t, must.ErrOf(f.store.UndoLastUserTurn(ctx, f.id, state)))
	meta, _, _ := f.snapshot(t)
	meta.Model = "idle-model"
	idle := NewMessage(f.id, core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: "old-model", ToModel: "idle-model", Status: core.ModelSwapSucceeded, BoundaryID: "idle_1:model-swap"}), -1)
	must.NoErr(t, f.store.AddMessage(WithSwitchCommit(ctx, &SwitchCommit{Session: meta, KeepRedo: true}), f.id, idle))
	state, err = f.store.TranscriptMutationState(ctx, f.id)
	must.NoErr(t, err)
	must.NoErr(t, must.ErrOf(f.store.RedoLastUserTurn(ctx, f.id, state)))
	meta, rows, _ := f.snapshot(t)
	if meta.Model != "idle-model" || len(rows) != len(before)+1 {
		t.Fatalf("redo after an idle switch: model=%q, %d rows, want %d", meta.Model, len(rows), len(before)+1)
	}
	for i, row := range rows {
		if row.Sequence < 0 || i > 0 && row.Sequence <= rows[i-1].Sequence {
			t.Fatalf("rows out of order after redo: %+v", rows)
		}
	}
}

func TestEndedRunSettlesChangesMadeDuringUncommittedSwitch(t *testing.T) {
	f := newSwitchCommitFixture(t, false)
	ctx := t.Context()
	nested := NewMessage(f.id, core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: "new-model", ToModel: "nested-model", Status: core.ModelSwapSucceeded, BoundaryID: switchTestResponse + ":model-switch:1"}), -1)
	nested.ResponseID = switchTestResponse
	must.NoErr(t, f.store.AddMessage(ctx, f.id, nested))
	_, _, rev := f.snapshot(t)
	lease := admitAttentionRun(t, f.store, ctx, f.id, switchTestResponse, switchTestOwner, rev)
	must.NoErr(t, must.ErrOf(f.store.FinalizeResponseRun(ctx, ResponseRunTerminal{ResponseID: lease.ResponseID, OwnerInstanceID: switchTestOwner, FencingToken: lease.FencingToken, Outcome: ResponseRunFailed, FinalRev: rev})))
	_, rows, _ := f.snapshot(t)
	settled := 0
	for _, row := range rows {
		if row.ID == f.marker.ID || row.ID == nested.ID {
			settled++
			requireStoredSwitchStatus(t, row, core.ModelSwapFailed)
		}
	}
	if settled != 2 {
		t.Fatalf("rows = %+v", rows)
	}
}
