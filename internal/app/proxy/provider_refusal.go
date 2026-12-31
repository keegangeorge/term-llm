package proxy

import (
	"github.com/term-llm/term-llm/internal/providerspec"
	"github.com/term-llm/term-llm/internal/proxyprofile"
)

// refusalTargetGrants derives eligible provider IDs from the same routes that
// discovery will return, after checking their enablement, grants and visibility.
func refusalTargetGrants(providers []clientProviderInfo) map[string]bool {
	granted := make(map[string]bool)
	for _, provider := range providers {
		if provider.Family != "inference" {
			continue
		}
		for _, route := range provider.Routes {
			if id := refusalTargetProvider(provider, route.Profile); id != "" {
				granted[id] = true
			}
		}
	}
	return granted
}

func refusalTargetProvider(provider clientProviderInfo, profile string) string {
	if profile == "" {
		// Unprofiled inference routes use the declared or built-in type,
		// defaulting to OpenAI-compatible, as in client proxy binding.
		kind := providerspec.TypeOpenAICompat
		if provider.Config != nil && provider.Config.Type != "" {
			kind = provider.Config.Type
		} else if builtin, ok := providerspec.Lookup(provider.ID); ok {
			kind = builtin.Type
		}
		p, _ := proxyprofile.ForProvider(kind)
		if p.ID != "" && p.Gate == "" {
			return provider.ID
		}
		return ""
	}
	p, ok := proxyprofile.ByID(profile)
	if !ok || p.Gate != "" || !proxyprofile.InferenceCapable(p) {
		return ""
	}
	if p.Parent != "" && provider.ID == p.Parent {
		return p.ID // e.g. a grok-bin grant does not make grok eligible.
	}
	return provider.ID
}
