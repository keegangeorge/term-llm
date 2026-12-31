package runtime

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestBuildRefusalHandoverTargetResolvesConfigAndSettings(t *testing.T) {
	cfg := &config.Config{
		AutoCompact: true,
		Providers: map[string]config.ProviderConfig{
			"openai": {
				Model: "gpt-6.3-astra",
				OnRefusal: &config.RefusalHandoverConfig{
					Cyber:   "anthropic:claude-sonnet-4-6",
					Default: "custom_target:custom-model",
				},
				ModelConfigs: []config.ProviderModelConfig{
					{
						ID: "gpt-6.3-astra",
						OnRefusal: &config.RefusalHandoverConfig{
							Cyber: "anthropic:claude-opus-4-6",
						},
					},
				},
			},
			"anthropic": {
				APIKey:      "test-anthropic-key",
				Model:       "claude-sonnet-4-6",
				ServiceTier: "fast",
				VisionVia:   "openai:gpt-4.1",
			},
			"custom_target": {
				Type:   config.ProviderTypeOpenAICompat,
				URL:    "http://127.0.0.1:1/v1/chat/completions",
				APIKey: "test-custom-key",
				Model:  "custom-model",
			},
		},
	}

	// Effort variant matches base model entry and builds target with settings.
	resolver := NewRefusalHandover(cfg)
	// Mutate original cfg after creating resolver to confirm deep cloning.
	cfg.Providers["openai"].ModelConfigs[0].OnRefusal.Cyber = "off"

	target, err := resolver(context.Background(), "openai", "gpt-6.3-astra-high", &core.RefusalError{
		Provider:    "openai",
		Type:        core.RefusalTypeCyber,
		Code:        "cyber_policy",
		Explanation: "cyber policy violation",
	})
	must.NoErr(t, err)
	if target == nil {
		t.Fatal("expected handover target, got nil")
	}
	if target.Provider == nil {
		t.Fatal("expected non-nil Provider")
	}
	if target.ProviderKey != "anthropic" || target.Model != "claude-opus-4-6" {
		t.Fatalf("target = %s:%s, want anthropic:claude-opus-4-6", target.ProviderKey, target.Model)
	}
	if target.ReasoningEffort != "" || target.Responses != nil {
		t.Fatalf("expected cleared reasoning/responses options, got effort=%q responses=%+v", target.ReasoningEffort, target.Responses)
	}
	if !target.ServiceTierSet || target.ServiceTier != core.ServiceTierFast {
		t.Fatalf("service tier = (%q, %v), want (%q, true)", target.ServiceTier, target.ServiceTierSet, core.ServiceTierFast)
	}
	if target.IndirectVision == nil || !*target.IndirectVision {
		t.Fatalf("IndirectVision = %v, want true", target.IndirectVision)
	}
	if target.AutoCompact == nil || !*target.AutoCompact {
		t.Fatalf("AutoCompact = %v, want true", target.AutoCompact)
	}

	// Model block replaces provider block: policy refusal on gpt-6.3-astra has no fallback to provider default.
	none, err := resolver(context.Background(), "openai", "gpt-6.3-astra-high", &core.RefusalError{
		Provider:    "openai",
		Type:        core.RefusalTypePolicy,
		Code:        "invalid_prompt",
		Explanation: "flagged",
	})
	must.NoErr(t, err)
	if none != nil {
		t.Fatalf("expected nil target when model block omits policy/default, got %+v", none)
	}

	// Another model on openai falls back to provider's default target (without vision_via or service_tier).
	fallbackTarget, err := resolver(context.Background(), "openai", "gpt-5.2", &core.RefusalError{
		Provider:    "openai",
		Type:        core.RefusalTypePolicy,
		Code:        "invalid_prompt",
		Explanation: "flagged",
	})
	must.NoErr(t, err)
	if fallbackTarget == nil || fallbackTarget.ProviderKey != "custom_target" || fallbackTarget.Model != "custom-model" {
		t.Fatalf("fallbackTarget = %+v, want custom_target:custom-model", fallbackTarget)
	}
	if fallbackTarget.ServiceTierSet || fallbackTarget.ServiceTier != "" {
		t.Fatalf("unexpected service tier on custom_target: (%q, %v)", fallbackTarget.ServiceTier, fallbackTarget.ServiceTierSet)
	}
	if fallbackTarget.IndirectVision == nil || *fallbackTarget.IndirectVision {
		t.Fatalf("IndirectVision = %v, want false", fallbackTarget.IndirectVision)
	}
}

func TestBuildRefusalHandoverTargetReturnsBuildErrorWhenTargetCannotStart(t *testing.T) {
	// Case 1: target provider is disallowed by its own allowed_models.
	cfgAllowed := &config.Config{
		Providers: map[string]config.ProviderConfig{
			"openai": {
				Model:     "gpt-5.2",
				OnRefusal: &config.RefusalHandoverConfig{Cyber: "anthropic:claude-opus-4-6"},
			},
			"anthropic": {
				APIKey:        "test-key",
				AllowedModels: []string{"claude-sonnet-4-6"},
			},
		},
	}
	target, err := BuildRefusalHandoverTarget(context.Background(), cfgAllowed, "openai", "gpt-5.2", &core.RefusalError{
		Provider: "openai",
		Type:     core.RefusalTypeCyber,
		Code:     "cyber_policy",
	})
	if err == nil || !strings.Contains(err.Error(), "allowed_models") {
		t.Fatalf("expected allowed_models error, got target=%+v err=%v", target, err)
	}

	// Case 2: target provider is missing credentials (fails without prompting).
	t.Setenv("ANTHROPIC_API_KEY", "")
	cfgMissingCred := &config.Config{
		Providers: map[string]config.ProviderConfig{
			"openai": {
				Model:     "gpt-5.2",
				OnRefusal: &config.RefusalHandoverConfig{Default: "anthropic:claude-sonnet-4-6"},
			},
			"anthropic": {},
		},
	}
	target, err = BuildRefusalHandoverTarget(context.Background(), cfgMissingCred, "openai", "gpt-5.2", &core.RefusalError{
		Provider: "openai",
		Type:     core.RefusalTypeCyber,
	})
	if err == nil {
		t.Fatalf("expected credential error, got target=%+v", target)
	}

	// Case 3: cancelled context returns context error before building.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	target, err = BuildRefusalHandoverTarget(ctx, cfgAllowed, "openai", "gpt-5.2", &core.RefusalError{
		Provider: "openai",
		Type:     core.RefusalTypeCyber,
	})
	if err != context.Canceled || target != nil {
		t.Fatalf("cancelled ctx = (%+v, %v), want (nil, context.Canceled)", target, err)
	}
}

func TestNewEngineInstallsConfiguredRefusalHandover(t *testing.T) {
	cfg := &config.Config{
		Providers: map[string]config.ProviderConfig{
			"openai": {
				Model:     "gpt-5.2",
				OnRefusal: &config.RefusalHandoverConfig{Default: "anthropic:claude-sonnet-4-6"},
			},
			"anthropic": {APIKey: "test-key"},
		},
	}
	e := NewEngine(mockprovider.NewMockProvider("openai"), cfg)
	if e.RefusalHandover() == nil {
		t.Fatal("configured engine has no refusal resolver")
	}
	if NewEngine(mockprovider.NewMockProvider("openai"), &config.Config{}).RefusalHandover() != nil {
		t.Fatal("unconfigured engine should not install a resolver")
	}
}

func TestConfigBuilderToEngineRefusalHandoverEndToEnd(t *testing.T) {
	var srcHits, dstHits atomic.Int32
	srcSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		srcHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"type":"invalid_request_error","code":"cyber_policy","message":"Blocked by cyber safety policy"}}`)
	}))
	defer srcSrv.Close()

	dstSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dstHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		fmt.Fprintf(w, "data: %s\n\n", `{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"target-model","choices":[{"index":0,"delta":{"content":"resolved via config handover"},"finish_reason":null}]}`)
		fmt.Fprintf(w, "data: %s\n\n", `{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"target-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`)
		fmt.Fprintf(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer dstSrv.Close()

	cfg := &config.Config{
		DefaultProvider: "openai",
		Providers: map[string]config.ProviderConfig{
			"openai": {
				APIKey:  "src-key",
				BaseURL: srcSrv.URL,
				Model:   "gpt-6.3-astra",
				OnRefusal: &config.RefusalHandoverConfig{
					Cyber: "fallback_compat:target-model",
				},
			},
			"fallback_compat": {
				Type:   config.ProviderTypeOpenAICompat,
				URL:    dstSrv.URL + "/v1/chat/completions",
				APIKey: "dst-key",
				Model:  "target-model",
			},
		},
	}

	srcProvider, err := llm.NewProviderWithoutLogin(CloneConfig(cfg), "openai", "gpt-6.3-astra")
	must.NoErr(t, err)
	eng := NewEngine(srcProvider, cfg)

	stream, err := eng.Stream(context.Background(), core.Request{
		Model:    "gpt-6.3-astra",
		Messages: []core.Message{core.UserText("audit binary")},
	})
	must.NoErr(t, err)
	defer stream.Close()

	var sawSwitch bool
	var out strings.Builder
	for {
		ev, err := stream.Recv()
		if err == io.EOF {
			break
		}
		must.NoErr(t, err)
		if ev.Type == core.EventModelSwitch {
			sawSwitch = true
			if ev.PreviousProvider != "openai" || ev.Provider != "fallback_compat" || ev.Model != "target-model" || ev.Refusal == nil || ev.Refusal.Type != core.RefusalTypeCyber {
				t.Fatalf("unexpected EventModelSwitch: %+v", ev)
			}
		}
		if ev.Type == core.EventTextDelta {
			out.WriteString(ev.Text)
		}
	}
	if srcHits.Load() != 1 || dstHits.Load() != 1 {
		t.Fatalf("hits src=%d dst=%d, want 1/1", srcHits.Load(), dstHits.Load())
	}
	if !sawSwitch || out.String() != "resolved via config handover" {
		t.Fatalf("sawSwitch=%v out=%q", sawSwitch, out.String())
	}
}
