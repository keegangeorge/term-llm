package runtime

import (
	"maps"

	"github.com/term-llm/term-llm/internal/config"
)

// CloneConfig returns a run-local config copy, including maps mutated by
// credential resolution.
func CloneConfig(src *config.Config) *config.Config {
	if src == nil {
		return &config.Config{}
	}
	clone := *src
	if src.Providers != nil {
		clone.Providers = make(map[string]config.ProviderConfig, len(src.Providers))
		for name, pc := range src.Providers {
			// Deep copy the slice/pointer fields so per-run provider/model
			// overrides never mutate the shared base config (mirrors the
			// deep-copy discipline in spawn_runner.go). A shallow copy would
			// alias Models and UseNativeSearch across runs.
			pc.Env, pc.Headers = maps.Clone(pc.Env), maps.Clone(pc.Headers)
			if pc.AllowedModels != nil {
				pc.AllowedModels = append([]string{}, pc.AllowedModels...)
			}
			if pc.Models != nil {
				pc.Models = append([]string(nil), pc.Models...)
			}
			if pc.ModelConfigs != nil {
				pc.ModelConfigs = append([]config.ProviderModelConfig(nil), pc.ModelConfigs...)
				for i := range pc.ModelConfigs {
					pc.ModelConfigs[i].ReasoningEfforts = append([]string(nil), pc.ModelConfigs[i].ReasoningEfforts...)
					pc.ModelConfigs[i].OnRefusal = pc.ModelConfigs[i].OnRefusal.Clone()
				}
			}
			pc.OnRefusal = pc.OnRefusal.Clone()
			if pc.UseNativeSearch != nil {
				v := *pc.UseNativeSearch
				pc.UseNativeSearch = &v
			}
			clone.Providers[name] = pc
		}
	}
	if src.Agents.Preferences != nil {
		clone.Agents.Preferences = make(map[string]config.AgentPreference, len(src.Agents.Preferences))
		for name, pref := range src.Agents.Preferences {
			clone.Agents.Preferences[name] = cloneAgentPreference(pref)
		}
	}
	return &clone
}
