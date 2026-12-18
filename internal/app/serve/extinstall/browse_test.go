package extinstall

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/extensions"
)

type fakeCatalog struct {
	mu    sync.Mutex
	calls int
	err   error
	// block holds searches for this query until closed.
	block      string
	release    chan struct{}
	inProgress chan struct{}
}

func (f *fakeCatalog) SearchCatalog(_ context.Context, query string) ([]extensions.Listing, error) {
	f.mu.Lock()
	f.calls++
	f.mu.Unlock()
	if query == f.block {
		close(f.inProgress)
		<-f.release
	}
	return []extensions.Listing{{Source: "someone/" + query}}, f.err
}

func TestBrowseCachesPerQuery(t *testing.T) {
	now := time.Unix(1000, 0)
	cat := &fakeCatalog{}
	s := &Service{Catalog: cat, Store: Store{Now: func() time.Time { return now }}}
	for _, q := range []string{"glow", " GLOW ", "glow"} {
		if _, err := s.Browse(context.Background(), q, false); err != nil {
			t.Fatal(err)
		}
	}
	if cat.calls != 1 {
		t.Fatalf("calls = %d, want 1", cat.calls)
	}
	if _, err := s.Browse(context.Background(), "glow", true); err != nil || cat.calls != 1 {
		t.Fatalf("early refresh searched again: calls = %d, err = %v", cat.calls, err)
	}
	now = now.Add(catalogMinRefresh)
	if _, err := s.Browse(context.Background(), "glow", true); err != nil || cat.calls != 2 {
		t.Fatalf("refresh: calls = %d, err = %v", cat.calls, err)
	}
	now = now.Add(catalogTTL)
	if _, err := s.Browse(context.Background(), "glow", false); err != nil || cat.calls != 3 {
		t.Fatalf("expiry: calls = %d, err = %v", cat.calls, err)
	}
}

func TestBrowseDoesNotCacheErrorsOrBadQueries(t *testing.T) {
	cat := &fakeCatalog{err: errors.New("rate limited")}
	s := &Service{Catalog: cat}
	for range 2 {
		if _, err := s.Browse(context.Background(), "glow", false); err == nil {
			t.Fatal("error swallowed")
		}
	}
	if cat.calls != 2 {
		t.Fatalf("calls = %d, want 2", cat.calls)
	}
	if _, err := s.Browse(context.Background(), "user:someone", false); !errors.Is(err, extensions.ErrBadCatalogQuery) || cat.calls != 2 {
		t.Fatalf("bad query: err = %v, calls = %d", err, cat.calls)
	}
}

func TestBrowseEvictsOldestQuery(t *testing.T) {
	now := time.Unix(1000, 0)
	cat := &fakeCatalog{}
	s := &Service{Catalog: cat, Store: Store{Now: func() time.Time { now = now.Add(time.Second); return now }}}
	for i := range catalogEntries + 1 {
		if _, err := s.Browse(context.Background(), string(rune('a'+i%26))+string(rune('a'+i/26)), false); err != nil {
			t.Fatal(err)
		}
	}
	if len(s.catalog.entries) != catalogEntries {
		t.Fatalf("entries = %d", len(s.catalog.entries))
	}
	if _, ok := s.catalog.entries["aa"]; ok {
		t.Fatal("oldest query kept")
	}
}

func TestSlowSearchDoesNotBlockCachedResults(t *testing.T) {
	cat := &fakeCatalog{block: "slow", release: make(chan struct{}), inProgress: make(chan struct{})}
	s := &Service{Catalog: cat}
	if _, err := s.Browse(context.Background(), "fast", false); err != nil {
		t.Fatal(err)
	}
	done := make(chan error)
	go func() { _, err := s.Browse(context.Background(), "slow", false); done <- err }()
	<-cat.inProgress
	hit := make(chan error)
	go func() { _, err := s.Browse(context.Background(), "fast", false); hit <- err }()
	select {
	case err := <-hit:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cached search waited on a slow one")
	}
	close(cat.release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestBrowseHandlerStatusCodes(t *testing.T) {
	for _, tc := range []struct {
		name  string
		query string
		err   error
		code  int
	}{
		{"ok", "glow", nil, http.StatusOK},
		{"bad query", "user:x", nil, http.StatusBadRequest},
		{"rate limited", "glow", extensions.ErrCatalogRateLimited, http.StatusServiceUnavailable},
		{"github down", "glow", errors.New("GitHub returned 500"), http.StatusBadGateway},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &Service{Catalog: &fakeCatalog{err: tc.err}}
			req := httptest.NewRequest(http.MethodPost, "/admin/extensions/browse", strings.NewReader(`{"query":"`+tc.query+`"}`))
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			s.handleBrowse(w, req)
			if w.Code != tc.code {
				t.Fatalf("code = %d, want %d: %s", w.Code, tc.code, w.Body)
			}
		})
	}
	w := httptest.NewRecorder()
	(&Service{}).handleBrowse(w, httptest.NewRequest(http.MethodGet, "/admin/extensions/browse", nil))
	if w.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET: %d", w.Code)
	}
}
