package proxy

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/proxyprofile"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/webtest"
)

func TestOnRefusalDiscoveryUsesCurrentCallerGrants(t *testing.T) {
	s := testService(t)
	cookie, csrf := loginAdmin(t, s)
	chat, _ := routePresetByID("openai-compatible")
	embed, _ := routePresetByID("openai-embeddings")
	routeFor := func(preset routePreset, id string) Route {
		r := preset.NewRoute(id, id, "")
		r.Upstream = "https://" + id + ".example.test/v1"
		return r
	}
	proxyResponse[map[string]int64](t, adminRequest(s, http.MethodPut, "config", map[string]any{
		"revision": s.snap.revision,
		"routes": []Route{
			routeFor(chat, "source"), routeFor(chat, "restricted"), routeFor(chat, "fallback"), routeFor(embed, "vectors"),
		},
		"providers": map[string]Provider{"source": {}, "restricted": {}, "fallback": {}, "vectors": {}},
		"provider_config_yaml": map[string]string{
			"source": `model: primary
on_refusal:
  cyber: restricted:restricted-model
  policy: vectors
  default: fallback
models:
  - id: primary
    on_refusal: {policy: missing-provider, default: restricted:restricted-model}
  - id: alternate
    on_refusal: fallback
`,
			"restricted": "model: restricted-model\n",
			"fallback":   "model: backup\n",
			"vectors":    "model: embedding-model\n",
		},
	}, cookie, csrf), http.StatusOK)
	limited := caller(t, s, "source", "fallback", "vectors")
	fullGrants := []string{"source", "restricted", "fallback", "vectors"}
	full, fullToken, err := s.store.createCaller("full", fullGrants, s.snap)
	must.NoErr(t, err)
	otherFull := caller(t, s, fullGrants...)

	check := func(label, token, caps, restrictedTarget string) {
		t.Helper()
		req := httptest.NewRequest(http.MethodGet, "/_proxy/client/v2/providers", nil)
		req.Header.Set("Authorization", "Bearer "+token)
		req.Header.Set(proxyprofile.ClassificationDiscoveryHeader, caps)
		rr := webtest.Serve(s.ServeHTTP, req)
		out := proxyResponse[struct {
			Providers []clientProviderInfo `json:"providers"`
		}](t, rr, http.StatusOK)
		body := rr.Body.String()
		if strings.Contains(body, "missing-provider") || (restrictedTarget == "off" && strings.Contains(body, "restricted")) {
			t.Fatalf("%s: leaked an unavailable target: %s", label, body)
		}
		var source *proxyprofile.ClientProviderConfig
		var hasVectors bool
		for _, p := range out.Providers {
			switch p.ID {
			case "source":
				source = p.Config
			case "vectors":
				hasVectors = true
			}
		}
		if source == nil || len(source.Models) != 2 {
			t.Fatalf("%s: source config or model entries lost: %s", label, body)
		}
		if caps == "" {
			if strings.Contains(body, `"on_refusal"`) {
				t.Fatalf("%s: exposed on_refusal without negotiation: %s", label, body)
			}
			return
		}
		if !hasVectors {
			t.Fatalf("%s: granted embedding provider missing from discovery: %s", label, body)
		}
		checkBlock := func(where string, got *proxyprofile.ClientOnRefusal, want proxyprofile.ClientOnRefusal) {
			t.Helper()
			if got == nil || *got != want {
				t.Errorf("%s %s: on_refusal = %+v, want %+v", label, where, got, want)
			}
		}
		checkBlock("provider", source.OnRefusal, proxyprofile.ClientOnRefusal{Cyber: restrictedTarget, Policy: "off", Default: "fallback"})
		checkBlock("primary", source.Models[0].OnRefusal, proxyprofile.ClientOnRefusal{Policy: "off", Default: restrictedTarget})
		checkBlock("alternate", source.Models[1].OnRefusal, proxyprofile.ClientOnRefusal{Default: "fallback"})
	}

	caps := proxyprofile.OnRefusalDiscoveryCapability + ", " + proxyprofile.EmbeddingNamesCapability
	check("legacy", fullToken, "", "")
	check("limited", limited, caps, "off")
	check("full after legacy and limited discovery", fullToken, caps, "restricted:restricted-model")
	proxyResponse[map[string]bool](t, adminRequest(s, http.MethodPut, "callers", map[string]any{
		"id": full.ID, "revision": s.snap.revision,
		"provider_changes": []map[string]any{{"id": "restricted", "approved": false}},
	}, cookie, csrf), http.StatusOK)
	check("revoked target grant", fullToken, caps, "off")
	check("other full caller after revocation", otherFull, caps, "restricted:restricted-model")
}
