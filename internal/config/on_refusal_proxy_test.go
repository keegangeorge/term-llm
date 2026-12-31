package config

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/testutil/must"
)

// What a proxy advertises can change at any time. A handover target it stopped
// serving, or stopped allowing, must not keep term-llm from starting.
func TestOnRefusalTargetMissingFromProxyDoesNotBlockLoad(t *testing.T) {
	for _, tc := range []struct {
		name, target string
		anthropic    map[string]any
	}{
		{name: "built-in not advertised", target: "anthropic:claude-opus-5-6"},
		{name: "custom provider not advertised", target: "gone_from_proxy:model-1"},
		{name: "model outside the proxy's allowlist", target: "anthropic:claude-opus-5-6",
			anthropic: map[string]any{"type": "anthropic", "allowed_models": []string{"claude-sonnet-4-6"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetProxyDiscoveryCache()
			t.Cleanup(resetProxyDiscoveryCache)
			providers := []map[string]any{{
				"id": "chatgpt", "family": "inference",
				"routes": []map[string]any{{"name": "chatgpt", "local_prefix": "/chatgpt/"}},
			}}
			if tc.anthropic != nil {
				providers = append(providers, map[string]any{
					"id": "anthropic", "family": "inference", "config": tc.anthropic,
					"routes": []map[string]any{{"name": "anthropic", "local_prefix": "/anthropic/"}},
				})
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{"revision": 1, "providers": providers})
			}))
			defer srv.Close()
			home := t.TempDir()
			t.Setenv("XDG_CONFIG_HOME", home)
			writeTestConfig(t, home, "proxy:\n  url: "+srv.URL+"\n  token: scoped-discovery-client-token-0123456789\nproviders:\n  chatgpt:\n    on_refusal: "+tc.target+"\n")

			cfg, err := LoadWithoutCredentials()
			must.NoErr(t, err)
			provider, model, ok := cfg.RefusalHandoverTarget("chatgpt", "gpt-6.2-sol", "cyber")
			if !ok || provider+":"+model != tc.target {
				t.Fatalf("target = %s:%s, %v", provider, model, ok)
			}
			if tc.anthropic != nil && !strings.Contains(strings.Join(cfg.Providers["anthropic"].AllowedModels, ","), "claude-sonnet-4-6") {
				t.Fatalf("fixture did not apply the proxy's allowlist: %v", cfg.Providers["anthropic"].AllowedModels)
			}
		})
	}
}
