package sessioncost

import (
	"math"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
)

func TestChildCostsByRecordedModel(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	ctx, store := t.Context(), sessiontest.New(t)
	must.NoErr(t, store.Create(ctx, &session.Session{ID: "root", Model: pricedModel, Provider: "debug"}))
	sonnet := row("claude-sonnet-4-6", 1, core.BillingSubscription)
	sonnet.WebSearchRequests = 2
	alias := reported(1, 1.25)
	alias.Model = "local-alias"
	alias.Billing.PriceModel = pricedModel
	unknown := row(session.UnknownUsageModel, 1, core.BillingUnknown)
	cases := []struct {
		id      string
		rows    []session.ModelUsage
		want    float64 // negative means no known price
		partial bool
	}{
		{"switched", []session.ModelUsage{sonnet, reported(1, 1.25)}, 8.02, false},
		{"price-key", []session.ModelUsage{alias, delegated(sonnet)}, 8.02, false},
		{"missing-row", []session.ModelUsage{sonnet}, 3.02, true},
		{"mixed", []session.ModelUsage{sonnet, unknown}, 3.02, true},
		{"unknown", []session.ModelUsage{unknown}, -1, true},
		{"legacy", nil, 10, false},
	}
	for _, tc := range cases {
		must.NoErr(t, store.Create(ctx, &session.Session{ID: tc.id, ParentID: "root", IsSubagent: true, Model: pricedModel, Provider: "debug", InputTokens: 2_000_000}))
		for _, entry := range tc.rows {
			must.NoErr(t, store.RecordModelUsage(ctx, tc.id, entry))
		}
	}
	children, err := store.List(ctx, session.ListOptions{ParentID: "root"})
	must.NoErr(t, err)
	costs := ForChildren(ctx, store, "root", children)
	for _, tc := range cases {
		got := costs[tc.id]
		if got.Partial != tc.partial || (got.USD == nil) != (tc.want < 0) || got.USD != nil && math.Abs(*got.USD-tc.want) > 1e-9 {
			t.Errorf("%s: known=%g, nil=%t partial=%t, want %g partial=%t", tc.id, got.Known(), got.USD == nil, got.Partial, tc.want, tc.partial)
		}
	}
}
