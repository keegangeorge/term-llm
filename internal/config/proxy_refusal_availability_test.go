package config

import (
	"testing"

	"github.com/term-llm/term-llm/internal/proxyprofile"
)

func TestDiscoveredRefusalHandoverAvailability(t *testing.T) {
	const (
		sourceModel   = "source-model"
		targetModel   = "target-model"
		providerRoute = "openai:provider-fallback"
		modelRoute    = "openai:model-fallback"
	)
	for _, tc := range []struct {
		name, target, proxy, local string
		missing                    bool
		hints                      *proxyprofile.ClientProviderConfig
		want                       bool
	}{
		{name: "same proxy", want: true},
		{name: "models list is not an allowlist", want: true, hints: &proxyprofile.ClientProviderConfig{
			Models: []proxyprofile.ClientModelEntry{{ID: "listed-model"}},
		}},
		{name: "unadvertised", missing: true},
		{name: "gated", target: "cursor-bin"},
		{name: "direct", proxy: "  direct: [anthropic]\n"},
		{name: "excluded by proxy selection", proxy: "  providers: [chatgpt, openai]\n"},
		{name: "local credentials only", missing: true, proxy: "  providers: [chatgpt, openai]\n",
			local: "providers:\n  anthropic: {api_key: test-local-key}\n"},
		{name: "different proxy", missing: true, target: "claude-bin", proxy: "  providers: [chatgpt, openai]\n",
			local: "providers:\n  claude-bin:\n    proxy: {url: 'https://other-proxy.example.test/claude', token: test-other-proxy-token-0123456789}\n"},
		{name: "disabled", local: "providers:\n  anthropic: {enabled: false}\n"},
		{name: "outside provider allowlist", hints: &proxyprofile.ClientProviderConfig{
			AllowedModels: []string{"allowed-model"},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			target := tc.target
			if target == "" {
				target = "anthropic"
			}
			source := familyProvider("chatgpt", "inference", familyRoute("chatgpt", "chatgpt", "/chatgpt/"))
			source.Config = &proxyprofile.ClientProviderConfig{
				OnRefusal: &proxyprofile.ClientOnRefusal{Default: providerRoute},
				Models: []proxyprofile.ClientModelEntry{{
					ID:        sourceModel,
					OnRefusal: &proxyprofile.ClientOnRefusal{Cyber: target + ":" + targetModel, Policy: "off", Default: modelRoute},
				}},
			}
			fallback := familyProvider("openai", "inference", familyRoute("openai", "openai", "/openai/"))
			payload := proxyDiscoveryPayload{Providers: []proxyDiscoveredProvider{source, fallback}}
			if !tc.missing {
				p := familyProvider(target, "inference", familyRoute(target, target, "/"+target+"/"))
				p.Config = tc.hints
				payload.Providers = append(payload.Providers, p)
			}
			cfg, _ := loadFamilyProxy(t, payload, tc.proxy, tc.local)
			checkTarget := func(model, refusal, want string) {
				t.Helper()
				provider, gotModel, ok := cfg.RefusalHandoverTarget("chatgpt", model, refusal)
				if ok != (want != "") || ok && provider+":"+gotModel != want {
					t.Errorf("handover for %s/%s = (%q, %q, %v), want %q", model, refusal, provider, gotModel, ok, want)
				}
			}
			checkTarget("unlisted-source-model", "cyber", providerRoute)
			checkTarget(sourceModel, "", modelRoute)
			checkTarget(sourceModel, "policy", "")
			// A present but unusable cyber route must not fall through to
			// the usable model default or the provider-level block.
			want := ""
			if tc.want {
				want = target + ":" + targetModel
			}
			checkTarget(sourceModel, "cyber", want)
		})
	}
}

func TestDiscoveredRefusalRequiresUsableDefault(t *testing.T) {
	source := familyProvider("chatgpt", "inference", familyRoute("chatgpt", "chatgpt", "/chatgpt/"))
	source.Config = &proxyprofile.ClientProviderConfig{OnRefusal: &proxyprofile.ClientOnRefusal{
		Cyber: "custom", Policy: "debug:model", Default: "opencode-go",
	}}
	payload := proxyDiscoveryPayload{Providers: []proxyDiscoveredProvider{
		source,
		familyProvider("custom", "inference", familyRoute("custom", "openai-compatible", "/custom/")),
		familyProvider("debug", "inference", familyRoute("debug", "openai-compatible", "/debug/")),
		familyProvider("opencode-go", "inference", familyRoute("opencode-go", "opencode-go", "/opencode-go/")),
	}}
	cfg, _ := loadFamilyProxy(t, payload, "", "")
	for _, kind := range []string{"cyber", "policy"} {
		if p, m, ok := cfg.RefusalHandoverTarget("chatgpt", "test", kind); ok {
			t.Errorf("unexpected handover for %s: %s:%s", kind, p, m)
		}
	}
	if p, m, ok := cfg.RefusalHandoverTarget("chatgpt", "test", ""); !ok || p != "opencode-go" || m != DefaultProviderModel(p) {
		t.Errorf("expected the default OpenCode Go model, got %s:%s", p, m)
	}
}
