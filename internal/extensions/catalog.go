package extensions

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode"

	"gopkg.in/yaml.v3"

	"github.com/term-llm/term-llm/internal/providerhttp"
)

// CatalogTopic is the GitHub topic that lists a repository in Settings →
// Extensions → Browse.
const CatalogTopic = "term-llm-extension"

const (
	githubRawBase = "https://raw.githubusercontent.com"
	// catalogSize caps the results of one search.
	catalogSize = 50
	// maxSearchBytes bounds the search response.
	maxSearchBytes = 2 << 20
	// maxListingManifestBytes matches the scanner's manifest limit.
	maxListingManifestBytes = 64 << 10
	// manifestFetches bounds concurrent manifest downloads per search.
	manifestFetches = 6
	// searchTimeout and manifestTimeout bound one search and one manifest
	// read; Browse is interactive, so a slow GitHub should fail fast.
	searchTimeout   = 20 * time.Second
	manifestTimeout = 5 * time.Second
)

// validCatalogQuery allows plain search words. Anything else could add GitHub
// search qualifiers that widen the search beyond the topic.
var validCatalogQuery = regexp.MustCompile(`^[\p{L}\p{N} ._-]{0,64}$`)

var (
	// ErrBadCatalogQuery rejects searches that aren't plain words.
	ErrBadCatalogQuery = errors.New("search with letters, numbers, spaces, dots, dashes or underscores (at most 64 characters)")
	// ErrCatalogRateLimited means GitHub refused the search for now.
	ErrCatalogRateLimited = errors.New("GitHub is rate limiting extension searches; try again in a minute, or set GITHUB_TOKEN on the server")
)

// manifestNotChecked marks listings whose manifest wasn't read, so they can
// still be installed through the preview.
const manifestNotChecked = "extension.yaml not checked"

// ListingManifest is the part of a listed repository's extension.yaml that
// Browse shows. Text is cleaned of control characters and capped.
type ListingManifest struct {
	Title       string `json:"title"`
	Description string `json:"description,omitempty"`
	CSS         bool   `json:"css,omitempty"`
	JS          bool   `json:"js,omitempty"`
	Icons       bool   `json:"icons,omitempty"`
	Database    bool   `json:"database,omitempty"`
}

// Listing is one repository found by a catalog search. Everything in it comes
// from the repository and is untrusted text; installing still goes through
// the full preview and safety checks.
type Listing struct {
	Source      string `json:"source"`
	URL         string `json:"url"`
	Description string `json:"description,omitempty"`
	Stars       int    `json:"stars"`
	License     string `json:"license,omitempty"`
	// Official is a label from the owner name only. Install checks it properly.
	Official bool `json:"official"`
	// Manifest is the root extension.yaml, when the repository has a valid one.
	Manifest *ListingManifest `json:"manifest,omitempty"`
	// ManifestError says why Manifest is missing.
	ManifestError string `json:"manifest_error,omitempty"`
	// ManifestChecked is false when the manifest wasn't read at all, for
	// example with a custom GITHUB_API_URL.
	ManifestChecked bool `json:"manifest_checked"`
}

// Catalog searches GitHub for extensions.
type Catalog interface {
	SearchCatalog(ctx context.Context, query string) ([]Listing, error)
}

// NormalizeCatalogQuery collapses whitespace and lowercases, which also turns
// GitHub's AND, OR and NOT operators into plain words. It rejects anything
// that isn't a plain search.
func NormalizeCatalogQuery(query string) (string, error) {
	query = strings.ToLower(strings.Join(strings.Fields(query), " "))
	if !validCatalogQuery.MatchString(query) {
		return "", ErrBadCatalogQuery
	}
	return query, nil
}

type searchResponse struct {
	Items []struct {
		Name        string `json:"name"`
		Description string `json:"description"`
		Stars       int    `json:"stargazers_count"`
		Fork        bool   `json:"fork"`
		Archived    bool   `json:"archived"`
		Owner       struct {
			Login string `json:"login"`
		} `json:"owner"`
		License *struct {
			SPDXID string `json:"spdx_id"`
		} `json:"license"`
	} `json:"items"`
}

// SearchCatalog lists public, non-fork, non-archived repositories with the
// catalog topic, most starred first, and reads each one's root extension.yaml.
func (f *GitHubFetcher) SearchCatalog(ctx context.Context, query string) ([]Listing, error) {
	query, err := NormalizeCatalogQuery(query)
	if err != nil {
		return nil, err
	}
	found, err := f.searchRepositories(ctx, query)
	if err != nil {
		return nil, err
	}
	listings := make([]Listing, 0, len(found.Items))
	for _, item := range found.Items {
		owner := item.Owner.Login
		if item.Fork || item.Archived || !validOwner.MatchString(owner) || !validRepo.MatchString(item.Name) {
			continue
		}
		l := Listing{
			Source:      owner + "/" + item.Name,
			URL:         "https://github.com/" + owner + "/" + item.Name,
			Description: catalogText(item.Description, 300),
			Stars:       item.Stars,
			Official:    strings.EqualFold(owner, OfficialOwner),
		}
		if item.License != nil && item.License.SPDXID != "NOASSERTION" {
			l.License = catalogText(item.License.SPDXID, 40)
		}
		listings = append(listings, l)
	}
	f.readListingManifests(ctx, listings)
	return listings, nil
}

func (f *GitHubFetcher) searchRepositories(ctx context.Context, query string) (*searchResponse, error) {
	q := "topic:" + CatalogTopic + " fork:false archived:false"
	if query != "" {
		// READMEs usually say what an extension does better than its description.
		q += " in:name,description,readme " + query
	}
	params := url.Values{"q": {q}, "sort": {"stars"}, "order": {"desc"}, "per_page": {fmt.Sprint(catalogSize)}}
	ctx, cancel := context.WithTimeout(ctx, searchTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, f.BaseURL+"/search/repositories?"+params.Encode(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")
	if f.Token != "" {
		req.Header.Set("Authorization", "Bearer "+f.Token)
	}
	resp, err := f.client().Do(req)
	if err != nil {
		return nil, fmt.Errorf("search GitHub for extensions: %w", err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
	case http.StatusForbidden, http.StatusTooManyRequests:
		providerhttp.ReadBodyAndClose(resp, 4<<10)
		return nil, ErrCatalogRateLimited
	default:
		providerhttp.ReadBodyAndClose(resp, 4<<10)
		return nil, fmt.Errorf("search GitHub for extensions: GitHub returned %s", resp.Status)
	}
	var found searchResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxSearchBytes)).Decode(&found); err != nil {
		return nil, fmt.Errorf("search GitHub for extensions: %w", err)
	}
	return &found, nil
}

func (f *GitHubFetcher) client() *http.Client {
	if f.HTTP != nil {
		return f.HTTP
	}
	return http.DefaultClient
}

// readListingManifests fills in each listing's root manifest. Raw files are
// fetched from raw.githubusercontent.com, which doesn't count against the API
// rate limit; with a custom GITHUB_API_URL there is no known raw host, so
// listings are left unchecked.
func (f *GitHubFetcher) readListingManifests(ctx context.Context, listings []Listing) {
	raw := f.RawBaseURL
	sem := make(chan struct{}, manifestFetches)
	var wg sync.WaitGroup
	for i := range listings {
		l := &listings[i]
		if raw == "" {
			l.ManifestError = manifestNotChecked
			continue
		}
		select {
		case sem <- struct{}{}:
		case <-ctx.Done():
			l.ManifestError = manifestNotChecked
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			l.ManifestChecked = true
			m, err := f.listingManifest(ctx, raw, l.Source)
			if err != nil {
				l.ManifestError = err.Error()
				return
			}
			l.Manifest = m
		}()
	}
	wg.Wait()
}

func (f *GitHubFetcher) listingManifest(ctx context.Context, raw, source string) (*ListingManifest, error) {
	owner, repo, _ := strings.Cut(source, "/")
	endpoint := raw + "/" + url.PathEscape(owner) + "/" + url.PathEscape(repo) + "/HEAD/extension.yaml"
	ctx, cancel := context.WithTimeout(ctx, manifestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	// No token: listings are public repositories, and the raw host is not the
	// API host the token is meant for.
	resp, err := f.client().Do(req)
	if err != nil {
		return nil, errors.New("extension.yaml could not be read")
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return nil, errors.New("no extension.yaml at the repository root")
	}
	if resp.StatusCode != http.StatusOK {
		return nil, errors.New("extension.yaml could not be read")
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxListingManifestBytes+1))
	if err != nil || len(b) > maxListingManifestBytes {
		return nil, errors.New("extension.yaml could not be read")
	}
	e := Entry{}
	if err := yaml.Unmarshal(b, &e.Manifest); err != nil {
		return nil, errors.New("extension.yaml is not valid YAML")
	}
	if err := validateExtensionManifest(&e); err != nil {
		return nil, fmt.Errorf("extension.yaml is invalid: %w", err)
	}
	m := e.Manifest
	return &ListingManifest{
		Title:       catalogText(m.Title, 100),
		Description: catalogText(m.Description, 300),
		CSS:         m.CSS != "",
		JS:          m.JS != "",
		Icons:       m.Icons != "",
		Database:    m.Database,
	}, nil
}

// catalogText drops control characters and caps length in runes.
func catalogText(s string, limit int) string {
	s = strings.Map(func(r rune) rune {
		if unicode.IsControl(r) || unicode.Is(unicode.Bidi_Control, r) {
			return -1
		}
		return r
	}, strings.TrimSpace(s))
	if r := []rune(s); len(r) > limit {
		return string(r[:limit-1]) + "…"
	}
	return s
}
