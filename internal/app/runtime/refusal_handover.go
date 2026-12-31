package runtime

import (
	"context"
	"strings"

	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
)

// CleanupEngineProvider releases the provider the host owns at shutdown.
// An engine borrowed by a platform turn may have replaced the original instance.
func CleanupEngineProvider(eng *engine.Engine, original core.Provider) {
	if eng != nil {
		if active := eng.Provider(); active != nil {
			original = active
		}
	}
	if cleaner, ok := original.(engine.ProviderCleaner); ok {
		cleaner.CleanupMCP()
	}
}

func hasRefusalRoutes(cfg *config.Config) bool {
	for _, pc := range cfg.Providers {
		if pc.OnRefusal != nil && !pc.OnRefusal.Disabled {
			return true
		}
		for _, model := range pc.ModelConfigs {
			if model.OnRefusal != nil && !model.OnRefusal.Disabled {
				return true
			}
		}
	}
	return false
}

// NewRefusalHandover snapshots configured routes. No target provider is built
// until a refusal matches a route.
func NewRefusalHandover(cfg *config.Config) engine.RefusalHandoverFunc {
	if cfg == nil || !hasRefusalRoutes(cfg) {
		return nil
	}
	snapshot := CloneConfig(cfg)
	return func(ctx context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return BuildRefusalHandoverTarget(ctx, snapshot, provider, model, refusal)
	}
}

// BuildRefusalHandoverTarget resolves the configured refusal-handover target
// for (provider, model, refusal) and builds its provider without triggering
// interactive login. Returns (nil, nil) when no handover is configured.
func BuildRefusalHandoverTarget(ctx context.Context, cfg *config.Config, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
	if cfg == nil || refusal == nil {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	targetProvider, targetModel, ok := cfg.RefusalHandoverTarget(provider, model, refusal.Type)
	if !ok {
		return nil, nil
	}

	callCfg := CloneConfig(cfg)
	pc := callCfg.Providers[targetProvider]
	resolvedModel := strings.TrimSpace(targetModel)
	if resolvedModel == "" {
		resolvedModel = strings.TrimSpace(pc.Model)
	}
	if resolvedModel == "" {
		resolvedModel = config.DefaultProviderModel(string(config.InferProviderType(targetProvider, pc.Type)))
	}

	built, err := llm.NewProviderWithoutLogin(callCfg, targetProvider, targetModel)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		if cleaner, ok := built.(engine.ProviderCleaner); ok {
			cleaner.CleanupMCP()
		}
		return nil, err
	}

	serviceTier := core.NormalizeServiceTier(pc.ServiceTier)
	indirectVision := config.VisionViaForProviderModel(callCfg, targetProvider, resolvedModel) != ""
	autoCompact := callCfg.AutoCompact
	return &engine.RefusalHandoverTarget{
		Provider:       built,
		ProviderKey:    targetProvider,
		Model:          resolvedModel,
		ServiceTier:    serviceTier,
		ServiceTierSet: serviceTier != "",
		IndirectVision: &indirectVision,
		AutoCompact:    &autoCompact,
	}, nil
}
