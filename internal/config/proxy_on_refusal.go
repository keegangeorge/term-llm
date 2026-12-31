package config

import (
	"slices"
	"strings"

	"github.com/term-llm/term-llm/internal/proxyclient"
	"github.com/term-llm/term-llm/internal/proxyprofile"
)

// proxyRefusalSnapshot keeps discovered policy separate from local config so
// it cannot be serialized or validated as a local override.
type proxyRefusalSnapshot struct {
	provider    *RefusalHandoverConfig
	models      []ProviderModelConfig
	localModels bool
}

func newProxyRefusalSnapshot(discovered proxyprofile.ClientProviderConfig, localModels bool) *proxyRefusalSnapshot {
	snap := &proxyRefusalSnapshot{
		provider:    refusalBlockFromProxy(discovered.OnRefusal),
		localModels: localModels,
	}
	if !slices.ContainsFunc(discovered.Models, func(m proxyprofile.ClientModelEntry) bool {
		return m.OnRefusal != nil && (strings.TrimSpace(m.ID) != "" || (!localModels && strings.TrimSpace(m.Alias) != ""))
	}) {
		if snap.provider == nil {
			return nil
		}
		return snap
	}
	for _, m := range discovered.Models {
		id, alias := strings.TrimSpace(m.ID), strings.TrimSpace(m.Alias)
		if localModels {
			alias = "" // Replaced remote aliases must not match local model names.
		}
		if id == "" && alias == "" {
			continue
		}
		// Keep entries without blocks so an exact match still wins over an
		// effort-variant match of another model.
		snap.models = append(snap.models, ProviderModelConfig{
			ID:               id,
			Alias:            alias,
			ReasoningEfforts: slices.Clone(m.ReasoningEfforts),
			OnRefusal:        refusalBlockFromProxy(m.OnRefusal),
		})
	}
	return snap
}

func refusalBlockFromProxy(block *proxyprofile.ClientOnRefusal) *RefusalHandoverConfig {
	if block == nil {
		return nil
	}
	return &RefusalHandoverConfig{Cyber: block.Cyber, Policy: block.Policy, Default: block.Default}
}

func discoveredRefusalBlock(pc ProviderConfig, effectiveModel string) *RefusalHandoverConfig {
	snap := pc.proxyRefusal
	if snap == nil {
		return nil
	}
	var upstreamBase string
	if snap.localModels && len(snap.models) != 0 {
		local, effort, ok := matchModelConfig(pc.ModelConfigs, effectiveModel)
		if !ok {
			local, ok = matchRefusalModelConfig(pc.ModelConfigs, effectiveModel)
			if ok {
				_, effort, _ = splitKnownEffortSuffix(effectiveModel)
			}
		}
		if id := strings.TrimSpace(local.ID); ok && id != "" {
			effectiveModel = id
			if effort != "" {
				upstreamBase = id
				effectiveModel += "-" + effort
			}
		}
	}
	entry, found := matchRefusalModelConfig(snap.models, effectiveModel)
	if !found && upstreamBase != "" {
		entry, found = matchRefusalModelConfig(snap.models, upstreamBase)
	}
	if found && entry.OnRefusal != nil {
		return entry.OnRefusal
	}
	return snap.provider
}

// proxyRefusalTargetAvailable confines discovered handovers to active routes
// from this config's global proxy. Local handover rules use their own policy.
func (c *Config) proxyRefusalTargetAvailable(sourceProvider, targetProvider, resolvedModel string) bool {
	if resolvedModel == "" || !c.Proxy.materialized || c.Proxy.URL == "" {
		return false
	}
	if !c.activeGlobalProxyInference(sourceProvider) || !c.activeGlobalProxyInference(targetProvider) {
		return false
	}
	pc := c.Providers[targetProvider]
	return len(pc.AllowedModels) == 0 || isModelAllowedByProviderConfig(c, targetProvider, pc, resolvedModel)
}

func (c *Config) activeGlobalProxyInference(name string) bool {
	// These names are special-cased by the inference factory before it reads
	// the configured binding. Neither can use a discovered inference route.
	if name == "debug" || name == "gemini-cli" {
		return false
	}
	pc, ok := c.Providers[name]
	if !ok || pc.Proxy != nil || c.ProviderDisabled(name) || c.ProviderProxyUnavailable(name) || c.ProviderNotEnabledError(name) != nil {
		return false
	}
	// Discovery sets both fields to the global root plus a validated route
	// prefix. The route boundary excludes lookalike hosts and sibling paths.
	prefix, underRoot := strings.CutPrefix(pc.ProxyBinding, c.Proxy.URL)
	if !underRoot || !validProxyLocalPrefix(prefix+"/") || pc.BaseURL != pc.ProxyBinding {
		return false
	}
	binding, registered := proxyclient.Lookup(pc.ProxyBinding)
	return registered && proxyclient.SameRoot(binding.Root, pc.ProxyBinding)
}
