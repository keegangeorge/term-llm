package extinstall

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"

	"golang.org/x/sync/singleflight"

	"github.com/term-llm/term-llm/internal/app/serve/wire"
	"github.com/term-llm/term-llm/internal/extensions"
)

// Catalog results are cached so browsing doesn't run into GitHub's search
// rate limit (10 requests a minute without a token).
const (
	catalogTTL = 30 * time.Minute
	// catalogMinRefresh ignores Refresh on results younger than this, so
	// repeated clicks can't spend the search quota.
	catalogMinRefresh = time.Minute
	catalogEntries    = 32
)

// errCatalogSetup marks a local configuration problem, not a GitHub failure.
var errCatalogSetup = errors.New("extension search is not configured")

// BrowseResult is one catalog search.
type BrowseResult struct {
	Query     string               `json:"query"`
	Topic     string               `json:"topic"`
	Listings  []extensions.Listing `json:"listings"`
	FetchedAt time.Time            `json:"fetched_at"`
}

// catalogCache holds recent searches. The lock only guards the map; searches
// run outside it, and identical searches in flight share one request.
type catalogCache struct {
	mu      sync.Mutex
	entries map[string]BrowseResult
	flight  singleflight.Group
}

func (c *catalogCache) get(query string) (BrowseResult, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	hit, ok := c.entries[query]
	return hit, ok
}

func (c *catalogCache) put(result BrowseResult) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = map[string]BrowseResult{}
	}
	if _, ok := c.entries[result.Query]; !ok && len(c.entries) >= catalogEntries {
		oldest := ""
		for k, v := range c.entries {
			if oldest == "" || v.FetchedAt.Before(c.entries[oldest].FetchedAt) {
				oldest = k
			}
		}
		delete(c.entries, oldest)
	}
	c.entries[result.Query] = result
}

// Browse searches GitHub for extensions with the catalog topic. Results for
// the same query are reused for catalogTTL; refresh searches again unless the
// cached result is under catalogMinRefresh old.
func (s *Service) Browse(ctx context.Context, query string, refresh bool) (BrowseResult, error) {
	query, err := extensions.NormalizeCatalogQuery(query)
	if err != nil {
		return BrowseResult{}, err
	}
	now := s.Store.clock()
	if hit, ok := s.catalog.get(query); ok {
		age := now.Sub(hit.FetchedAt)
		if age < catalogMinRefresh || (!refresh && age < catalogTTL) {
			return hit, nil
		}
	}
	catalog := s.Catalog
	if catalog == nil {
		gh, err := extensions.NewGitHubFetcher()
		if err != nil {
			return BrowseResult{}, fmt.Errorf("%w: %v", errCatalogSetup, err)
		}
		catalog = gh
	}
	// The shared search outlives any one request, so a client that goes away
	// doesn't fail the others waiting on it; the fetcher bounds its own time.
	v, err, _ := s.catalog.flight.Do(query, func() (any, error) {
		listings, err := catalog.SearchCatalog(context.WithoutCancel(ctx), query)
		if err != nil {
			return nil, err
		}
		result := BrowseResult{Query: query, Topic: extensions.CatalogTopic, Listings: listings, FetchedAt: s.Store.clock()}
		s.catalog.put(result)
		return result, nil
	})
	if err != nil {
		return BrowseResult{}, err
	}
	return v.(BrowseResult), nil
}

func (s *Service) handleBrowse(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Query   string `json:"query"`
		Refresh bool   `json:"refresh"`
	}
	if !request(w, r, &body) {
		return
	}
	result, err := s.Browse(r.Context(), body.Query, body.Refresh)
	switch {
	case err == nil:
		wire.WriteJSON(w, http.StatusOK, result)
	case errors.Is(err, extensions.ErrBadCatalogQuery):
		wire.WriteOpenAIError(w, http.StatusBadRequest, "invalid_request", err.Error())
	case errors.Is(err, extensions.ErrCatalogRateLimited):
		wire.WriteOpenAIError(w, http.StatusServiceUnavailable, "extension_browse_rate_limited", err.Error())
	case errors.Is(err, errCatalogSetup):
		wire.WriteOpenAIError(w, http.StatusInternalServerError, "extension_browse", err.Error())
	default:
		wire.WriteOpenAIError(w, http.StatusBadGateway, "extension_browse", err.Error())
	}
}
