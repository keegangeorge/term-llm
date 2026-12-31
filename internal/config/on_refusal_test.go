package config

import (
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestOnRefusalDecodeLookupAndOverrides(t *testing.T) {
	home := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", home)
	writeTestConfig(t, home, `
providers:
  chatgpt:
    model: gpt-6.2-sol
    on_refusal:
      cyber: claude-bin:opus-max
      policy: anthropic
      default: grok:grok-4.7-high
    models:
      - id: gpt-6.3-astra
        on_refusal: off
      - id: gpt-6.2-codex
        alias: codex
        reasoning_efforts: [low, high]
        on_refusal:
          cyber: anthropic:claude-opus-4-6
      - id: gpt-6.2-no-cyber
        on_refusal:
          cyber: off
          default: grok:grok-4.7-high
      - id: gpt-6.2-bool-off
        on_refusal: false
  openai:
    model: gpt-5
    on_refusal: claude-bin:sonnet-high
  anthropic:
    model: claude-sonnet-4-6
    on_refusal:
      cyber: false
      default: grok
  grok:
    model: grok-4.7-high
  claude-bin:
    model: opus-max
`)
	cfg, err := loadUnresolved()
	must.NoErr(t, err)

	tests := []struct {
		name         string
		provider     string
		model        string
		refusalType  string
		wantProvider string
		wantModel    string
		wantOK       bool
	}{
		{"provider cyber", "chatgpt", "gpt-6.2-sol", "cyber", "claude-bin", "opus-max", true},
		{"provider default model when omitted", "chatgpt", "", "cyber", "claude-bin", "opus-max", true},
		{"provider policy provider-only uses default model", "chatgpt", "gpt-6.2-sol", "policy", "anthropic", "claude-sonnet-4-6", true},
		{"provider default fallback for empty type", "chatgpt", "gpt-6.2-sol", "", "grok", "grok-4.7-high", true},
		{"provider cyber effort variant inherits provider block", "chatgpt", "gpt-6.2-sol-medium", "cyber", "claude-bin", "opus-max", true},
		{"model off exact", "chatgpt", "gpt-6.3-astra", "cyber", "", "", false},
		{"model off effort variant", "chatgpt", "gpt-6.3-astra-high", "cyber", "", "", false},
		{"model off blocks default too", "chatgpt", "gpt-6.3-astra-xhigh", "", "", "", false},
		{"model bool false disables block", "chatgpt", "gpt-6.2-bool-off", "cyber", "", "", false},
		{"model partial block replaces provider block (cyber matches)", "chatgpt", "codex-high", "cyber", "anthropic", "claude-opus-4-6", true},
		{"model partial block replaces provider block (policy does not inherit)", "chatgpt", "codex-high", "policy", "", "", false},
		{"model partial block replaces provider block (default does not inherit)", "chatgpt", "gpt-6.2-codex", "", "", "", false},
		{"key off disables cyber without falling back to default", "chatgpt", "gpt-6.2-no-cyber", "cyber", "", "", false},
		{"key off still allows default for other types", "chatgpt", "gpt-6.2-no-cyber", "policy", "grok", "grok-4.7-high", true},
		{"key bool false disables cyber without falling back", "anthropic", "claude-sonnet-4-6", "cyber", "", "", false},
		{"key bool false allows default for policy", "anthropic", "claude-sonnet-4-6", "policy", "grok", "grok-4.7-high", true},
		{"string shorthand acts as default for cyber", "openai", "gpt-5", "cyber", "claude-bin", "sonnet-high", true},
		{"string shorthand acts as default for empty", "openai", "gpt-5", "", "claude-bin", "sonnet-high", true},
		{"unconfigured provider", "grok", "grok-4.7-high", "cyber", "", "", false},
		{"unknown provider", "missing", "m", "cyber", "", "", false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotP, gotM, ok := cfg.RefusalHandoverTarget(tc.provider, tc.model, tc.refusalType)
			if ok != tc.wantOK || gotP != tc.wantProvider || gotM != tc.wantModel {
				t.Fatalf("RefusalHandoverTarget(%q, %q, %q) = (%q, %q, %v), want (%q, %q, %v)",
					tc.provider, tc.model, tc.refusalType, gotP, gotM, ok, tc.wantProvider, tc.wantModel, tc.wantOK)
			}
		})
	}
}

func TestOnRefusalValidationErrors(t *testing.T) {
	cases := []struct {
		name    string
		yaml    string
		wantSub string
	}{
		{
			name:    "unknown key on provider",
			yaml:    "providers:\n  chatgpt:\n    on_refusal:\n      bogus: anthropic:claude-opus-4-6\n",
			wantSub: "providers.chatgpt.on_refusal",
		},
		{
			name:    "unknown key on model",
			yaml:    "providers:\n  chatgpt:\n    models:\n      - id: gpt-6.3-astra\n        on_refusal:\n          bogus: anthropic:claude-opus-4-6\n",
			wantSub: "providers.chatgpt.models.gpt-6.3-astra.on_refusal",
		},
		{
			name:    "boolean true rejected",
			yaml:    "providers:\n  chatgpt:\n    on_refusal: true\n",
			wantSub: "providers.chatgpt.on_refusal",
		},
		{
			name:    "boolean true key rejected",
			yaml:    "providers:\n  chatgpt:\n    on_refusal:\n      cyber: true\n",
			wantSub: "providers.chatgpt.on_refusal",
		},
		{
			name:    "empty string rejected",
			yaml:    "providers:\n  chatgpt:\n    on_refusal: \"\"\n",
			wantSub: "providers.chatgpt.on_refusal",
		},
		{
			name:    "malformed target trailing colon",
			yaml:    "providers:\n  chatgpt:\n    on_refusal: \"anthropic:\"\n",
			wantSub: "providers.chatgpt.on_refusal.default",
		},
		{
			name:    "unknown target provider",
			yaml:    "providers:\n  chatgpt:\n    on_refusal:\n      cyber: nonexistent:model-1\n",
			wantSub: "providers.chatgpt.on_refusal.cyber",
		},
		{
			name:    "disabled target provider",
			yaml:    "providers:\n  chatgpt:\n    on_refusal: anthropic:claude-opus-4-6\n  anthropic:\n    enabled: false\n",
			wantSub: "providers.chatgpt.on_refusal.default",
		},
		{
			name:    "provider_discovery config rejects undeclared target provider",
			yaml:    "provider_discovery: config\nproviders:\n  chatgpt:\n    on_refusal: anthropic:claude-opus-4-6\n",
			wantSub: "providers.chatgpt.on_refusal.default",
		},
		{
			name:    "target model disallowed by target provider allowed_models",
			yaml:    "providers:\n  chatgpt:\n    on_refusal:\n      cyber: claude-bin:opus-max\n  claude-bin:\n    allowed_models: [sonnet]\n",
			wantSub: "providers.chatgpt.on_refusal.cyber",
		},
		{
			name:    "target default model disallowed by target provider allowed_models",
			yaml:    "providers:\n  chatgpt:\n    on_refusal: claude-bin\n  claude-bin:\n    model: opus-max\n    allowed_models: [sonnet]\n",
			wantSub: "providers.chatgpt.on_refusal.default",
		},
		{
			name:    "provider self-target explicit model",
			yaml:    "providers:\n  chatgpt:\n    model: gpt-6.2-sol\n    on_refusal: chatgpt:gpt-6.2-sol\n",
			wantSub: "providers.chatgpt.on_refusal.default",
		},
		{
			name:    "provider self-target provider-only",
			yaml:    "providers:\n  chatgpt:\n    on_refusal: chatgpt\n",
			wantSub: "providers.chatgpt.on_refusal.default",
		},
		{
			name:    "model self-target",
			yaml:    "providers:\n  chatgpt:\n    models:\n      - id: gpt-6.3-astra\n        on_refusal:\n          cyber: chatgpt:gpt-6.3-astra\n",
			wantSub: "providers.chatgpt.models.gpt-6.3-astra.on_refusal.cyber",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("XDG_CONFIG_HOME", home)
			writeTestConfig(t, home, tc.yaml)
			_, err := loadUnresolved()
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("loadUnresolved() err = %v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

func TestOnRefusalAllowsEffortVariantOfAllowedModelAndDifferentModelOnSameProvider(t *testing.T) {
	home := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", home)
	writeTestConfig(t, home, `
providers:
  chatgpt:
    model: gpt-6.2-sol
    on_refusal:
      cyber: claude-bin:opus-max
      policy: chatgpt:gpt-6.3-astra
  claude-bin:
    allowed_models: [opus]
`)
	cfg, err := loadUnresolved()
	must.NoErr(t, err)

	p, m, ok := cfg.RefusalHandoverTarget("chatgpt", "gpt-6.2-sol", "cyber")
	if !ok || p != "claude-bin" || m != "opus-max" {
		t.Fatalf("cyber = (%q, %q, %v)", p, m, ok)
	}
	// If already running the same-provider target model, lookup avoids self-handover.
	if p, m, ok := cfg.RefusalHandoverTarget("chatgpt", "gpt-6.3-astra", "policy"); ok {
		t.Fatalf("expected no self-handover when already on target model, got (%q, %q)", p, m)
	}
}

func TestOnRefusalKnownKeysAndSaveRoundTrip(t *testing.T) {
	for _, key := range []string{
		"providers.chatgpt.on_refusal",
		"providers.chatgpt.on_refusal.cyber",
		"providers.chatgpt.on_refusal.policy",
		"providers.chatgpt.on_refusal.default",
	} {
		if !IsKnownKey(key) {
			t.Fatalf("IsKnownKey(%q) = false, want true", key)
		}
	}

	home := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", home)
	writeTestConfig(t, home, `
default_provider: chatgpt
providers:
  chatgpt:
    model: gpt-6.2-sol
    on_refusal:
      cyber: claude-bin:opus-max
      policy: off
      default: grok:grok-4.7-high
  openai:
    model: gpt-5
    on_refusal: anthropic:claude-opus-4-6
  grok:
    model: grok-4.7-high
    on_refusal: off
  claude-bin:
    model: opus-max
  anthropic:
    model: claude-opus-4-6
`)
	cfg, err := loadUnresolved()
	must.NoErr(t, err)
	must.NoErr(t, Save(cfg))

	reloaded, err := loadUnresolved()
	must.NoErr(t, err)

	if p, m, ok := reloaded.RefusalHandoverTarget("chatgpt", "gpt-6.2-sol", "cyber"); !ok || p != "claude-bin" || m != "opus-max" {
		t.Fatalf("reloaded chatgpt cyber = (%q, %q, %v)", p, m, ok)
	}
	if p, m, ok := reloaded.RefusalHandoverTarget("chatgpt", "gpt-6.2-sol", "policy"); ok {
		t.Fatalf("reloaded chatgpt policy should stay off, got (%q, %q)", p, m)
	}
	if p, m, ok := reloaded.RefusalHandoverTarget("chatgpt", "gpt-6.2-sol", ""); !ok || p != "grok" || m != "grok-4.7-high" {
		t.Fatalf("reloaded chatgpt default = (%q, %q, %v)", p, m, ok)
	}
	if p, m, ok := reloaded.RefusalHandoverTarget("openai", "gpt-5", "cyber"); !ok || p != "anthropic" || m != "claude-opus-4-6" {
		t.Fatalf("reloaded openai shorthand = (%q, %q, %v)", p, m, ok)
	}
	if reloaded.Providers["grok"].OnRefusal == nil || !reloaded.Providers["grok"].OnRefusal.Disabled {
		t.Fatalf("reloaded grok on_refusal = %+v, want Disabled=true", reloaded.Providers["grok"].OnRefusal)
	}

	// Setup saving a fresh Config must preserve existing providers.<name>.on_refusal.
	fresh := &Config{
		DefaultProvider: "chatgpt",
		Providers: map[string]ProviderConfig{
			"chatgpt": {Model: "gpt-6.2-sol"},
		},
	}
	must.NoErr(t, Save(fresh))
	preserved, err := loadUnresolved()
	must.NoErr(t, err)
	if p, m, ok := preserved.RefusalHandoverTarget("chatgpt", "gpt-6.2-sol", "cyber"); !ok || p != "claude-bin" || m != "opus-max" {
		t.Fatalf("preserved chatgpt cyber = (%q, %q, %v)", p, m, ok)
	}
}

func TestSavePreservesModelRefusalOverrides(t *testing.T) {
	home := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", home)
	writeTestConfig(t, home, `
providers:
  chatgpt:
    model: regular
    on_refusal: claude-bin:opus-max
    models:
      - regular
      - id: custom
        alias: local
        context_window: 64000
        reasoning_efforts: [high]
        on_refusal: off
`)
	cfg, err := loadUnresolved()
	must.NoErr(t, err)
	setup := &Config{Providers: map[string]ProviderConfig{"chatgpt": {Model: "regular"}}}
	for _, save := range []*Config{cfg, setup} {
		must.NoErr(t, Save(save))
		loaded, err := loadUnresolved()
		must.NoErr(t, err)
		entry, ok := ModelConfigForProviderModel(loaded, "chatgpt", "local-high")
		if !ok || entry.ID != "custom" || entry.ContextWindow != 64000 || entry.OnRefusal == nil || !entry.OnRefusal.Disabled {
			t.Fatalf("lost model metadata: %+v", entry)
		}
		if _, _, ok := loaded.RefusalHandoverTarget("chatgpt", "local-high", "policy"); ok {
			t.Fatal("model inherited provider handover despite opt-out")
		}
		if got := strings.Join(loaded.Providers["chatgpt"].Models, ","); got != "regular,local,local-high" {
			t.Fatalf("models = %s", got)
		}
	}
}
