package runtime

import (
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/run"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
)

func TestProgressiveRefusalHandoverAndUsage(t *testing.T) {
	ctx := t.Context()
	store := sessiontest.New(t)
	sess := &session.Session{ID: session.NewID(), Provider: "old", ProviderKey: "old", Model: "a", Mode: session.ModeChat, CompactionSeq: -1}
	must.NoErr(t, store.Create(ctx, sess))
	target := mockprovider.NewMockProvider("target")
	req := WithProgressivePersistence(run.Request{}, engine.NewEngine(target, nil), store, sess)
	must.NoErr(t, req.OnTurnCompleted(ctx, 0, []core.Message{core.AssistantText("first")}, core.TurnMetrics{InputTokens: 21}))
	must.NoErr(t, req.OnRuntimeSwitch(ctx, engine.RuntimeSwitch{TargetProvider: target, PreviousProvider: "old", PreviousModel: "a", Provider: "target", Model: "b", BoundaryID: "id", Refusal: &core.RefusalError{Type: core.RefusalTypePolicy}}))
	must.NoErr(t, req.OnTurnCompleted(ctx, 1, []core.Message{core.AssistantText("second")}, core.TurnMetrics{InputTokens: 34}))
	rows, err := store.GetMessages(ctx, sess.ID, 0, 0)
	must.NoErr(t, err)
	if len(rows) != 3 || rows[1].Role != core.RoleEvent || rows[2].TextContent != "second" {
		t.Fatalf("rows = %+v", rows)
	}
	usage, err := store.ListModelUsage(ctx, sess.ID)
	must.NoErr(t, err)
	got := map[string]int{}
	for _, entry := range usage {
		got[entry.Model] = entry.InputTokens
	}
	if got["a"] != 21 || got["b"] != 34 {
		t.Fatalf("usage=%v", got)
	}
}
