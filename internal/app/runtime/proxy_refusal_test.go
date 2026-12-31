package runtime

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/proxyprofile"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestNewRefusalHandoverFromProxyDiscovery(t *testing.T) {
	const token = "runtime-refusal-discovery-token-0123456789"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/_proxy/client/v2/providers" {
			t.Errorf("unexpected HTTP request: %s %s", r.Method, r.URL.Path)
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer "+token ||
			!proxyprofile.DiscoveryCapabilities(r.Header)[proxyprofile.OnRefusalDiscoveryCapability] {
			t.Error("discovery request did not authenticate and negotiate on-refusal")
			http.Error(w, "missing discovery authorization or capability", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"revision":1,"providers":[
			{"id":"refusal_source","family":"inference","routes":[{"name":"refusal_source","local_prefix":"/source/","profile":"openai-compatible"}],
			 "config":{"model":"source-model","models":[{"id":"source-model","on_refusal":{"cyber":"refusal_proxy:target-model","policy":"refusal_local:local-model","default":"refusal_proxy"}}]}},
			{"id":"refusal_proxy","family":"inference","routes":[{"name":"refusal_proxy","local_prefix":"/target/","profile":"openai-compatible"}],
			 "config":{"model":"default-target-model","models":["target-model","default-target-model"]}},
			{"id":"refusal_local","family":"inference","routes":[{"name":"refusal_local","local_prefix":"/unselected/","profile":"openai-compatible"}],
			 "config":{"model":"local-model"}}
		]}`)
	}))
	defer srv.Close()

	home := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", home)
	dir := filepath.Join(home, "term-llm")
	must.NoErr(t, os.Mkdir(dir, 0o700))
	marker := filepath.Join(home, "local-credential-used")
	yaml := fmt.Sprintf(`default_provider: refusal_source
proxy:
  url: %s
  token: %s
  providers: [refusal_source, refusal_proxy]
providers:
  refusal_local:
    type: openai_compatible
    base_url: %s/direct
    api_key: '$(touch "%s"; echo local-key)'
`, srv.URL, token, srv.URL, marker)
	must.NoErr(t, os.WriteFile(filepath.Join(dir, "config.yaml"), []byte(yaml), 0o600))
	cfg, err := config.LoadWithoutCredentials()
	must.NoErr(t, err)
	if cfg.Providers["refusal_proxy"].ProxyBinding != srv.URL+"/target" || cfg.Providers["refusal_local"].ProxyBinding != "" {
		t.Fatal("fixture must bind the remote target but leave the local target unbound")
	}

	resolve := NewRefusalHandover(cfg)
	if resolve == nil {
		t.Fatal("expected a resolver for the discovered model rule")
	}
	policy := &core.RefusalError{Type: core.RefusalTypePolicy}
	target, err := resolve(t.Context(), "refusal_source", "source-model", policy)
	must.NoErr(t, err)
	if target != nil {
		t.Fatalf("unbound policy target must block local and default fallback, got %s:%s", target.ProviderKey, target.Model)
	}
	cyber := &core.RefusalError{Type: core.RefusalTypeCyber}
	target, err = resolve(t.Context(), "refusal_source", "source-model", cyber)
	must.NoErr(t, err)
	if target == nil || target.Provider == nil || target.ProviderKey != "refusal_proxy" || target.Model != "target-model" {
		t.Fatalf("expected a built same-proxy target refusal_proxy:target-model, got %+v", target)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("local credential command should not run: stat error = %v", err)
	}
}
