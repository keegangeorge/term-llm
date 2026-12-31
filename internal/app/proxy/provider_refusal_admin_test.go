package proxy

import (
	"net/http"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/app/proxy/providerplan"
	"github.com/term-llm/term-llm/internal/app/proxy/routeconfig"
	"github.com/term-llm/term-llm/internal/proxyprofile"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/webtest"
)

func TestProviderRefusalAdminSaveAndPreview(t *testing.T) {
	s := testService(t)
	cookie, csrf := loginAdmin(t, s)
	configure(t, s, Config{Routes: []Route{{
		Name: "demo", LocalPrefix: "/demo/", Upstream: "https://demo.example.test/v1", Enabled: true,
	}}}, nil)
	revision := s.snap.revision

	for _, tc := range []struct{ name, yaml string }{
		{"provider self", "on_refusal: demo\n"},
		{"model self", "models:\n  - id: primary\n    on_refusal: demo:primary\n"},
		{"model self via default alias", "model: friendly\nmodels:\n  - id: primary\n    alias: friendly\n    on_refusal: demo\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := proxyResponse[struct{ Error string }](t, adminRequest(s, http.MethodPut, "provider-config", map[string]any{
				"revision": revision, "provider": "demo", "yaml": tc.yaml,
			}, cookie, csrf), http.StatusBadRequest)
			if !strings.Contains(res.Error, "on_refusal") {
				t.Fatalf("unexpected rejection: %s", res.Error)
			}
		})
	}

	// An unconfigured target may be saved, and handing off to another model
	// on this provider is not a self-reference.
	const draft = `model: primary
on_refusal:
  policy: false
  default: missing:unlisted
models:
  - id: primary
    on_refusal: demo:alternate
  - id: alternate
    on_refusal: demo
`
	assertRefusal := func(cfg *proxyprofile.ClientProviderConfig) {
		t.Helper()
		if cfg == nil || cfg.OnRefusal == nil || *cfg.OnRefusal != (proxyprofile.ClientOnRefusal{Policy: "off", Default: "missing:unlisted"}) {
			t.Fatalf("missing or incorrect provider on_refusal: %+v", cfg)
		}
		if len(cfg.Models) != 2 || cfg.Models[0].ID != "primary" || cfg.Models[0].OnRefusal == nil ||
			*cfg.Models[0].OnRefusal != (proxyprofile.ClientOnRefusal{Default: "demo:alternate"}) {
			t.Fatalf("missing or incorrect model on_refusal: %+v", cfg.Models)
		}
	}
	preview := proxyResponse[providerplan.ClientConfigValidation](t, adminRequest(s, http.MethodPost, "provider-config/validate", map[string]string{
		"yaml": draft,
	}, cookie, csrf), http.StatusOK)
	assertRefusal(&preview.Config)
	assertRefusal(preview.Advertised)
	if preview.AdvertisedYAML == "" || preview.AdvertisedYAML != preview.ConfigYAML {
		t.Fatalf("advertised YAML lost draft fields:\n%s", preview.AdvertisedYAML)
	}

	saved := proxyResponse[struct {
		Config     *proxyprofile.ClientProviderConfig `json:"config"`
		ConfigYAML string                             `json:"config_yaml"`
	}](t, adminRequest(s, http.MethodPut, "provider-config", map[string]any{
		"revision": revision, "provider": "demo", "yaml": preview.ConfigYAML,
	}, cookie, csrf), http.StatusOK)
	assertRefusal(saved.Config)
	if saved.ConfigYAML != preview.ConfigYAML {
		t.Fatalf("saved YAML differs from the preview:\n%s", saved.ConfigYAML)
	}

	must.NoErr(t, s.Close())
	reopened, err := Open(s.opts)
	must.NoErr(t, err)
	defer reopened.Close()
	cookie, csrf = loginAdmin(t, reopened)
	export := adminRequest(reopened, http.MethodGet, "export", nil, cookie, csrf)
	webtest.Status(t, export, http.StatusOK)
	cfg, err := routeconfig.Decode(export.Body.Bytes())
	must.NoErr(t, err, "decode exported YAML after reopening")
	assertRefusal(cfg.Providers["demo"].Client)
}
