package sessioncost

import (
	"context"
	"log"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/usage"
)

// ForChildren prices the counters recorded on each displayed child, not its
// subtree. Read all model rows and their matching totals in one snapshot.
func ForChildren(ctx context.Context, store session.Store, parentID string, children []session.SessionSummary) map[string]APIValue {
	if len(children) == 0 {
		return nil
	}
	tree, _, err := session.UsageTree(ctx, store, parentID, false)
	var searches map[string]int
	if err != nil {
		log.Printf("[serve] child model usage unavailable for %s: %v", parentID, err)
		searches, _ = session.ChildWebSearches(ctx, store, parentID)
	}
	nodes := make(map[string]*session.UsageTreeSession)
	for i := range tree {
		if n := &tree[i]; n.ParentID == parentID && len(n.Usage) > 0 {
			nodes[n.ID] = n
		}
	}
	r := rollup{prices: usage.NewPricingFetcher(), unpriced: map[string]bool{}}
	costs := make(map[string]APIValue, len(children))
	for _, child := range children {
		if n := nodes[child.ID]; n != nil {
			own, recorded := r.priceSession(n)
			costs[child.ID] = own.plus(recorded).cost().APIValue
			continue
		}
		// Before attribution a delegate ran one model throughout. Keep unknown
		// prices distinct from zero, even for children with no tokens yet.
		u := core.Usage{
			InputTokens: child.InputTokens, OutputTokens: child.OutputTokens,
			CachedInputTokens: child.CachedInputTokens, CacheWriteTokens: child.CacheWriteTokens,
			WebSearchRequests: searches[child.ID],
			Billing:           RowBilling(child.Provider, child.Model, session.ModelUsage{Model: child.Model, Kind: session.ModelUsageMain}),
		}
		if usd, priced := r.listPrice(child.Model, u); priced {
			costs[child.ID] = APIValue{USD: &usd, Partial: err != nil}
		} else {
			costs[child.ID] = APIValue{Partial: true}
		}
	}
	return costs
}
