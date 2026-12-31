package config

import (
	"bytes"
	"os"
	"testing"

	"github.com/term-llm/term-llm/internal/proxyprofile"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func loadProxyRefusalFixture(t *testing.T, local string) *Config {
	t.Helper()
	source := familyProvider("openai", "inference", familyRoute("openai", "openai", "/openai/"))
	source.Config = &proxyprofile.ClientProviderConfig{
		Type:      ProviderTypeOpenAI,
		OnRefusal: &proxyprofile.ClientOnRefusal{Default: "anthropic:remote-provider"},
		Models: []proxyprofile.ClientModelEntry{
			{ID: "source-model", Alias: "remote-alias", OnRefusal: &proxyprofile.ClientOnRefusal{Cyber: "anthropic:remote-model"}},
			{ID: "disabled-model", OnRefusal: &proxyprofile.ClientOnRefusal{Default: "off"}},
		},
	}
	target := familyProvider("anthropic", "inference", familyRoute("anthropic", "anthropic", "/anthropic/"))
	cfg, _ := loadFamilyProxy(t, proxyDiscoveryPayload{Providers: []proxyDiscoveredProvider{source, target}}, "  providers: [openai, anthropic]\n", local)
	return cfg
}

func TestProxyRefusalPrecedence(t *testing.T) {
	const localProvider = "providers:\n  openai:\n"
	const providerTarget = "    on_refusal: anthropic:local-provider\n"
	const localModels = "    models:\n      - id: source-model\n        alias: friendly\n        reasoning_efforts: [high]\n"
	for _, tc := range []struct {
		name, local, model    string
		wantCyber, wantPolicy string
	}{
		{"discovered provider", "", "other-model", "remote-provider", "remote-provider"},
		{"discovered model", "", "remote-alias-high", "remote-model", ""},
		{"discovered model off", "", "disabled-model", "", ""},
		{"local model metadata retains discovered block", localProvider + localModels, "friendly-high", "remote-model", ""},
		{"local provider beats discovered model", localProvider + providerTarget, "source-model", "local-provider", "local-provider"},
		{"local provider off beats discovered model", localProvider + "    on_refusal: off\n", "source-model", "", ""},
		{"local model replaces local provider", localProvider + providerTarget + localModels + "        on_refusal: {cyber: 'anthropic:local-model'}\n", "friendly-high", "local-model", ""},
		{"local model off beats local provider", localProvider + providerTarget + localModels + "        on_refusal: false\n", "friendly-high", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := loadProxyRefusalFixture(t, tc.local)
			for kind, want := range map[string]string{"cyber": tc.wantCyber, "policy": tc.wantPolicy} {
				provider, model, ok := cfg.RefusalHandoverTarget("openai", tc.model, kind)
				if ok != (want != "") || ok && (provider != "anthropic" || model != want) {
					t.Errorf("handover for %s/%s = (%q, %q, %t), want anthropic model %q (empty means no handover)", tc.model, kind, provider, model, ok, want)
				}
			}
		})
	}
}

func TestProxyRefusalRuntimeOnly(t *testing.T) {
	cfg := loadProxyRefusalFixture(t, "")
	if _, _, ok := cfg.RefusalHandoverTarget("openai", "source-model", "cyber"); !ok {
		t.Fatal("runtime config did not pick up the discovered handover")
	}
	path, err := FindConfigFile()
	must.NoErr(t, err)
	original, err := os.ReadFile(path)
	must.NoErr(t, err)
	if err := Save(cfg); err == nil {
		t.Fatal("Save accepted materialized proxy config")
	}
	saved, err := os.ReadFile(path)
	must.NoErr(t, err)
	if !bytes.Equal(saved, original) {
		t.Fatal("Save changed the local configuration")
	}
	snapshot, err := LoadSetupSnapshot(path, saved)
	must.NoErr(t, err)
	if snapshot.HasRefusalRoutes() {
		t.Fatal("the local configuration contains discovered handover rules")
	}
}
