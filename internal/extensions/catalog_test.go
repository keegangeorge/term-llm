package extensions

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func catalogServer(t *testing.T, search string, manifests map[string]string) (*GitHubFetcher, *[]string) {
	t.Helper()
	var queries []string
	mux := http.NewServeMux()
	mux.HandleFunc("/search/repositories", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer tok" {
			t.Errorf("search sent auth %q", r.Header.Get("Authorization"))
		}
		queries = append(queries, r.URL.Query().Get("q"))
		_, _ = w.Write([]byte(search))
	})
	mux.HandleFunc("/raw/", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("token sent to the raw host")
		}
		body, ok := manifests[strings.TrimPrefix(r.URL.Path, "/raw/")]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(body))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return &GitHubFetcher{HTTP: srv.Client(), BaseURL: srv.URL, Token: "tok", RawBaseURL: srv.URL + "/raw"}, &queries
}

const catalogSearch = `{"items":[
 {"name":"term-llm-glow","owner":{"login":"someone"},"description":"Soft \u001b[2Jglow","stargazers_count":12,"license":{"spdx_id":"MIT"}},
 {"name":"extensions","owner":{"login":"term-llm"},"description":"Official","stargazers_count":5},
 {"name":"forked","owner":{"login":"other"},"fork":true},
 {"name":"old","owner":{"login":"other"},"archived":true},
 {"name":"bad name","owner":{"login":"other"}},
 {"name":"broken","owner":{"login":"other"}}
]}`

func TestSearchCatalogListsTopicRepositories(t *testing.T) {
	f, queries := catalogServer(t, catalogSearch, map[string]string{
		"someone/term-llm-glow/HEAD/extension.yaml": "title: Glow\nformat_version: 1\ncss: style.css\njs: main.js\n",
		"other/broken/HEAD/extension.yaml":          "title: Broken\n",
	})
	listings, err := f.SearchCatalog(context.Background(), "  soft   glow ")
	if err != nil {
		t.Fatal(err)
	}
	if got := (*queries)[0]; got != "topic:term-llm-extension fork:false archived:false in:name,description,readme soft glow" {
		t.Fatalf("query = %q", got)
	}
	if len(listings) != 3 {
		t.Fatalf("listings = %+v", listings)
	}
	glow, official, broken := listings[0], listings[1], listings[2]
	if glow.Source != "someone/term-llm-glow" || glow.Manifest == nil || !glow.Manifest.JS || !glow.ManifestChecked || glow.License != "MIT" || glow.Official {
		t.Fatalf("glow = %+v", glow)
	}
	if strings.ContainsRune(glow.Description, 0x1b) {
		t.Fatalf("control characters kept: %q", glow.Description)
	}
	if !official.Official || official.Manifest != nil || official.ManifestError != "no extension.yaml at the repository root" {
		t.Fatalf("official = %+v", official)
	}
	if broken.Manifest != nil || !strings.Contains(broken.ManifestError, "invalid") {
		t.Fatalf("broken = %+v", broken)
	}
}

func TestSearchCatalogLowercasesOperators(t *testing.T) {
	f, queries := catalogServer(t, `{"items":[]}`, nil)
	if _, err := f.SearchCatalog(context.Background(), "glow OR NOT dark"); err != nil {
		t.Fatal(err)
	}
	if got := (*queries)[0]; !strings.HasSuffix(got, " glow or not dark") {
		t.Fatalf("query = %q", got)
	}
}

func TestSearchCatalogRejectsQualifiers(t *testing.T) {
	f, queries := catalogServer(t, `{"items":[]}`, nil)
	for _, q := range []string{"user:someone", "topic:other", "a OR b\"", strings.Repeat("a", 65)} {
		if _, err := f.SearchCatalog(context.Background(), q); err == nil {
			t.Fatalf("%q accepted", q)
		}
	}
	if len(*queries) != 0 {
		t.Fatalf("searched GitHub: %v", *queries)
	}
}

func TestSearchCatalogWithoutRawHostSkipsManifests(t *testing.T) {
	f, _ := catalogServer(t, catalogSearch, nil)
	f.RawBaseURL = ""
	listings, err := f.SearchCatalog(context.Background(), "")
	if err != nil {
		t.Fatal(err)
	}
	if listings[0].Manifest != nil || listings[0].ManifestChecked || listings[0].ManifestError == "" {
		t.Fatalf("listing = %+v", listings[0])
	}
}

func TestSearchCatalogReportsRateLimits(t *testing.T) {
	for _, code := range []int{http.StatusForbidden, http.StatusTooManyRequests} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "slow down", code)
		}))
		f := &GitHubFetcher{HTTP: srv.Client(), BaseURL: srv.URL}
		if _, err := f.SearchCatalog(context.Background(), ""); !errors.Is(err, ErrCatalogRateLimited) {
			t.Fatalf("%d: err = %v", code, err)
		}
		srv.Close()
	}
}

func TestNewGitHubFetcherReadsRawFilesOnlyFromGitHub(t *testing.T) {
	t.Setenv("GITHUB_TOKEN", "")
	t.Setenv("GITHUB_API_URL", "")
	f, err := NewGitHubFetcher()
	if err != nil || f.RawBaseURL != githubRawBase {
		t.Fatalf("default: %v %q", err, f.RawBaseURL)
	}
	// A GitHub Enterprise token must never reach raw.githubusercontent.com.
	t.Setenv("GITHUB_API_URL", "https://ghe.example.com/api/v3")
	f, err = NewGitHubFetcher()
	if err != nil || f.RawBaseURL != "" {
		t.Fatalf("custom: %v %q", err, f.RawBaseURL)
	}
}
