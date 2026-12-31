package providerplan

import (
	"fmt"
	"strings"

	"github.com/term-llm/term-llm/internal/providerspec"
	"github.com/term-llm/term-llm/internal/proxyprofile"
)

func validateInferenceClient(provider string, cfg proxyprofile.ClientProviderConfig) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	// Check obvious self references, not target availability or authorization,
	// which can change independently of the provider config.
	if err := validateRefusalBlock(&cfg, provider, cfg.Model, "on_refusal", cfg.OnRefusal); err != nil {
		return err
	}
	for i, m := range cfg.Models {
		if m.OnRefusal == nil {
			continue
		}
		path := fmt.Sprintf("models[%d].on_refusal", i)
		if err := validateRefusalBlock(&cfg, provider, m.DisplayName(), path, m.OnRefusal); err != nil {
			return err
		}
	}
	return nil
}

func validateRefusalBlock(cfg *proxyprofile.ClientProviderConfig, provider, sourceModel, path string, block *proxyprofile.ClientOnRefusal) error {
	if block == nil {
		return nil
	}
	sourceModel = refusalModelID(sourceModel, cfg.Models)
	for _, rule := range []struct{ key, target string }{
		{"cyber", block.Cyber}, {"policy", block.Policy}, {"default", block.Default},
	} {
		if rule.target == "" || strings.EqualFold(strings.TrimSpace(rule.target), "off") {
			continue
		}
		targetProvider, targetModel, hasModel, err := providerspec.ParseRefusalTarget(rule.target)
		if err != nil {
			return fmt.Errorf("%s.%s: %w", path, rule.key, err)
		}
		if !strings.EqualFold(targetProvider, provider) {
			continue
		}
		// A model override can refer to a different default on the same provider.
		if !hasModel {
			targetModel = cfg.Model
		}
		if refusalModelID(targetModel, cfg.Models) == sourceModel {
			return fmt.Errorf("%s.%s: target %q is the same model it is configured on", path, rule.key, rule.target)
		}
	}
	return nil
}

func refusalModelID(model string, entries []proxyprofile.ClientModelEntry) string {
	model = strings.TrimSpace(model)
	if model == "" {
		return model
	}
	for _, entry := range entries {
		id := strings.TrimSpace(entry.ID)
		if id == model || strings.TrimSpace(entry.Alias) == model {
			if id != "" {
				return id
			}
			break
		}
	}
	return model
}
