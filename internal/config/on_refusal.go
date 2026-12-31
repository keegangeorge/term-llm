package config

import (
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"

	"github.com/term-llm/term-llm/internal/providerspec"
)

// RefusalHandoverConfig configures provider:model handover targets when a
// provider's safety system refuses a request. On a model entry, any non-nil
// block replaces the provider's entire block.
type RefusalHandoverConfig struct {
	Disabled bool   `mapstructure:"-" yaml:"-"`
	Cyber    string `mapstructure:"cyber" yaml:"cyber,omitempty"`
	Policy   string `mapstructure:"policy" yaml:"policy,omitempty"`
	Default  string `mapstructure:"default" yaml:"default,omitempty"`

	decodeErr error
}

// Clone returns a shallow copy of c, or nil when c is nil.
func (c *RefusalHandoverConfig) Clone() *RefusalHandoverConfig {
	if c == nil {
		return nil
	}
	cp := *c
	return &cp
}

// MarshalYAML renders on_refusal in its most compact round-trippable form.
func (c RefusalHandoverConfig) MarshalYAML() (any, error) {
	if c.Disabled {
		return "off", nil
	}
	if c.Cyber == "" && c.Policy == "" {
		if c.Default == "" {
			return map[string]string{}, nil
		}
		if isRefusalOff(c.Default) {
			return "off", nil
		}
		return c.Default, nil
	}
	type refusalYAML struct {
		Cyber   string `yaml:"cyber,omitempty"`
		Policy  string `yaml:"policy,omitempty"`
		Default string `yaml:"default,omitempty"`
	}
	return refusalYAML{Cyber: c.Cyber, Policy: c.Policy, Default: c.Default}, nil
}

func isRefusalOff(s string) bool {
	return strings.EqualFold(strings.TrimSpace(s), "off")
}

func refusalHandoverDecodeHook() func(from, to reflect.Type, data any) (any, error) {
	return func(_, to reflect.Type, data any) (any, error) {
		if to != reflect.TypeFor[RefusalHandoverConfig]() {
			return data, nil
		}
		return parseRefusalHandover(data), nil
	}
}

func modelOnRefusalFromMap(m map[string]any) *RefusalHandoverConfig {
	raw, ok := lookupMapValue(m, "on_refusal")
	if !ok || raw == nil {
		return nil
	}
	parsed := parseRefusalHandover(raw)
	return &parsed
}

func parseRefusalHandover(data any) RefusalHandoverConfig {
	if existing, ok := data.(RefusalHandoverConfig); ok {
		return existing
	}
	if existing, ok := data.(*RefusalHandoverConfig); ok {
		if existing == nil {
			return RefusalHandoverConfig{}
		}
		return *existing
	}
	switch val := data.(type) {
	case bool:
		if !val {
			return RefusalHandoverConfig{Disabled: true}
		}
		return RefusalHandoverConfig{decodeErr: fmt.Errorf(`must be "off", a provider[:model] target, or a mapping of cyber, policy, and default; got true`)}
	case string:
		trimmed := strings.TrimSpace(val)
		if trimmed == "" {
			return RefusalHandoverConfig{decodeErr: fmt.Errorf(`must be "off" or a non-empty provider[:model] target`)}
		}
		if isRefusalOff(trimmed) {
			return RefusalHandoverConfig{Disabled: true}
		}
		return RefusalHandoverConfig{Default: trimmed}
	}

	fields, ok := mapFromAny(data)
	if !ok {
		return RefusalHandoverConfig{decodeErr: fmt.Errorf(`must be "off", a provider[:model] target, or a mapping of cyber, policy, and default; got %#v`, data)}
	}
	var out RefusalHandoverConfig
	for _, key := range slices.Sorted(maps.Keys(fields)) {
		normKey := strings.ToLower(strings.TrimSpace(key))
		val, err := parseRefusalHandoverEntry(normKey, fields[key])
		if err != nil {
			out.decodeErr = err
			return out
		}
		switch normKey {
		case "cyber":
			out.Cyber = val
		case "policy":
			out.Policy = val
		case "default":
			out.Default = val
		default:
			out.decodeErr = fmt.Errorf("unknown key %q; expected cyber, policy, or default", key)
			return out
		}
	}
	return out
}

func parseRefusalHandoverEntry(key string, raw any) (string, error) {
	switch key {
	case "cyber", "policy", "default":
	default:
		return "", fmt.Errorf("unknown key %q; expected cyber, policy, or default", key)
	}
	switch v := raw.(type) {
	case bool:
		if !v {
			return "off", nil
		}
		return "", fmt.Errorf("%s: must be \"off\" or a provider[:model] target; got true", key)
	case string:
		trimmed := strings.TrimSpace(v)
		if trimmed == "" {
			return "", fmt.Errorf("%s: must be \"off\" or a non-empty provider[:model] target", key)
		}
		if isRefusalOff(trimmed) {
			return "off", nil
		}
		return trimmed, nil
	default:
		return "", fmt.Errorf("%s: must be \"off\" or a provider[:model] target; got %#v", key, raw)
	}
}

func (c *Config) validateOnRefusal() error {
	if c == nil {
		return nil
	}
	for _, name := range slices.Sorted(maps.Keys(c.Providers)) {
		provider := c.Providers[name]
		basePath := "providers." + name
		if err := c.validateRefusalBlock(provider.OnRefusal, basePath+".on_refusal", name, nil); err != nil {
			return err
		}
		for i := range provider.ModelConfigs {
			entry := &provider.ModelConfigs[i]
			modelPath := basePath + ".models." + entry.DisplayName() + ".on_refusal"
			if err := c.validateRefusalBlock(entry.OnRefusal, modelPath, name, entry); err != nil {
				return err
			}
		}
	}
	return nil
}

func (c *Config) validateRefusalBlock(block *RefusalHandoverConfig, path, srcProvider string, srcEntry *ProviderModelConfig) error {
	if block == nil {
		return nil
	}
	if block.decodeErr != nil {
		return fmt.Errorf("%s: %w", path, block.decodeErr)
	}
	if block.Disabled {
		return nil
	}
	entries := []struct {
		key string
		raw string
	}{
		{"cyber", block.Cyber},
		{"policy", block.Policy},
		{"default", block.Default},
	}
	for _, item := range entries {
		if item.raw == "" || isRefusalOff(item.raw) {
			continue
		}
		entryPath := path + "." + item.key
		if err := c.validateRefusalTarget(entryPath, item.raw, srcProvider, srcEntry); err != nil {
			return err
		}
	}
	return nil
}

func (c *Config) validateRefusalTarget(path, raw, srcProvider string, srcEntry *ProviderModelConfig) error {
	targetProvider, targetModel, hasModel, err := providerspec.ParseRefusalTarget(raw)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if targetProvider == "gemini-cli" {
		return fmt.Errorf("%s: provider %q is no longer supported", path, targetProvider)
	}
	_, builtin := BuiltinProvider(targetProvider)
	targetPC, declared := c.Providers[targetProvider]
	if c.ProviderDisabled(targetProvider) {
		return fmt.Errorf("%s: provider %q is disabled in config (providers.%s.enabled: false)", path, targetProvider, targetProvider)
	}
	// A proxy can stop advertising a provider or change its allowlist at any
	// time. That fails the handover, which reports it, and never config loading.
	proxied := c.Proxy.URL != "" || targetPC.ProxyBinding != ""
	if !proxied {
		if !builtin && targetProvider != "debug" && !declared {
			return fmt.Errorf("%s: unknown provider %q", path, targetProvider)
		}
		if err := c.ProviderNotEnabledError(targetProvider); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
	}

	effectiveTargetModel := targetModel
	if effectiveTargetModel == "" {
		effectiveTargetModel = effectiveProviderDefaultModel(c, targetProvider)
	}

	if targetPC.ProxyBinding == "" && len(targetPC.AllowedModels) > 0 {
		if effectiveTargetModel == "" || !isModelAllowedByProviderConfig(c, targetProvider, targetPC, effectiveTargetModel) {
			return fmt.Errorf("%s: model %q is not allowed by providers.%s.allowed_models (allowed: %s)",
				path, targetProvider+":"+effectiveTargetModel, targetProvider, strings.Join(targetPC.AllowedModels, ", "))
		}
	}

	if targetProvider == strings.ToLower(strings.TrimSpace(srcProvider)) {
		if srcEntry == nil {
			srcDefault := effectiveProviderDefaultModel(c, srcProvider)
			if !hasModel || (srcDefault != "" && sameProviderModel(c, srcProvider, srcDefault, effectiveTargetModel)) {
				return fmt.Errorf("%s: target %q is the same model it is configured on", path, raw)
			}
		} else if targetMatchesModelEntry(c, srcProvider, *srcEntry, effectiveTargetModel) {
			return fmt.Errorf("%s: target %q is the same model it is configured on", path, raw)
		}
	}
	return nil
}

// HasRefusalRoutes reports whether config has local or discovered refusal blocks
// that may need a runtime handover resolver.
func (c *Config) HasRefusalRoutes() bool {
	if c == nil {
		return false
	}
	for _, pc := range c.Providers {
		if pc.proxyRefusal != nil || (pc.OnRefusal != nil && !pc.OnRefusal.Disabled) {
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

// RefusalHandoverTarget looks up the configured handover (provider, model) for
// a refused request on (provider, model) with the given normalized refusalType
// ("cyber", "policy", or ""). Local blocks take precedence over discovered
// blocks. Effort variants such as "gpt-6.3-astra-high" match a block configured
// for "gpt-6.3-astra".
func (c *Config) RefusalHandoverTarget(provider, model, refusalType string) (targetProvider, targetModel string, ok bool) {
	if c == nil {
		return "", "", false
	}
	provider = strings.ToLower(strings.TrimSpace(provider))
	pc, exists := c.Providers[provider]
	if !exists {
		return "", "", false
	}
	effectiveModel := strings.TrimSpace(model)
	if effectiveModel == "" {
		effectiveModel = effectiveProviderDefaultModel(c, provider)
	}

	block := pc.OnRefusal
	if entry, found := matchRefusalModelConfig(pc.ModelConfigs, effectiveModel); found && entry.OnRefusal != nil {
		block = entry.OnRefusal
	}
	discovered := block == nil
	if discovered {
		block = discoveredRefusalBlock(pc, effectiveModel)
	}
	if block == nil || block.Disabled {
		return "", "", false
	}

	// Only an absent category inherits the default. An explicit off or an
	// unavailable target must end selection, not try another route.
	var raw string
	switch strings.ToLower(strings.TrimSpace(refusalType)) {
	case "cyber":
		raw = block.Cyber
	case "policy":
		raw = block.Policy
	}
	if raw == "" {
		raw = block.Default
	}
	if raw == "" || isRefusalOff(raw) {
		return "", "", false
	}

	tp, tm, _, err := providerspec.ParseRefusalTarget(raw)
	if err != nil {
		return "", "", false
	}
	if tm == "" {
		tm = effectiveProviderDefaultModel(c, tp)
	}
	if tp == provider && effectiveModel != "" && sameProviderModel(c, provider, effectiveModel, tm) {
		return "", "", false
	}
	if discovered && !c.proxyRefusalTargetAvailable(provider, tp, tm) {
		return "", "", false
	}
	return tp, tm, true
}

var refusalKnownEffortSuffixes = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}

func splitKnownEffortSuffix(model string) (base, effort string, ok bool) {
	model = strings.TrimSpace(model)
	lower := strings.ToLower(model)
	for _, suffix := range refusalKnownEffortSuffixes {
		if strings.HasSuffix(lower, "-"+suffix) && len(model) > len(suffix)+1 {
			return model[:len(model)-len(suffix)-1], suffix, true
		}
	}
	return model, "", false
}

// matchRefusalModelConfig matches exact IDs/aliases, declared effort variants,
// and built-in effort suffixes (e.g. gpt-6.3-astra-high -> gpt-6.3-astra).
func matchRefusalModelConfig(entries []ProviderModelConfig, modelName string) (ProviderModelConfig, bool) {
	if entry, _, ok := matchModelConfig(entries, modelName); ok {
		return entry, true
	}
	base, effort, ok := splitKnownEffortSuffix(modelName)
	if !ok {
		return ProviderModelConfig{}, false
	}
	for _, entry := range entries {
		if !providerModelConfigMatchesExact(entry, base) {
			continue
		}
		if len(entry.ReasoningEfforts) == 0 {
			return entry, true
		}
		for _, declared := range entry.ReasoningEfforts {
			if strings.EqualFold(strings.TrimSpace(declared), effort) {
				return entry, true
			}
		}
	}
	return ProviderModelConfig{}, false
}

func effectiveProviderDefaultModel(cfg *Config, provider string) string {
	provider = strings.ToLower(strings.TrimSpace(provider))
	if cfg == nil {
		return DefaultProviderModel(provider)
	}
	pc := cfg.Providers[provider]
	if m := strings.TrimSpace(pc.Model); m != "" {
		return m
	}
	return DefaultProviderModel(string(InferProviderType(provider, pc.Type)))
}

func sameProviderModel(cfg *Config, provider, a, b string) bool {
	a = strings.TrimSpace(a)
	b = strings.TrimSpace(b)
	if a == "" || b == "" {
		return false
	}
	if a == b {
		return true
	}
	ua := UpstreamModelForProviderModel(cfg, provider, a)
	ub := UpstreamModelForProviderModel(cfg, provider, b)
	return ua != "" && ua == ub
}

func targetMatchesModelEntry(cfg *Config, provider string, entry ProviderModelConfig, targetModel string) bool {
	targetModel = strings.TrimSpace(targetModel)
	if targetModel == "" {
		return false
	}
	if providerModelConfigMatchesExact(entry, targetModel) {
		return true
	}
	upstreamTarget := UpstreamModelForProviderModel(cfg, provider, targetModel)
	if id := strings.TrimSpace(entry.ID); id != "" && upstreamTarget == id {
		return true
	}
	if alias := strings.TrimSpace(entry.Alias); alias != "" && targetModel == alias {
		return true
	}
	return false
}

func isModelAllowedByProviderConfig(cfg *Config, provider string, pc ProviderConfig, selected string) bool {
	selected = strings.TrimSpace(selected)
	selectedUpstream := UpstreamModelForProviderModel(cfg, provider, selected)
	for _, rawAllowed := range pc.AllowedModels {
		allowed := strings.TrimSpace(rawAllowed)
		if allowed == "" {
			continue
		}
		allowedUpstream := UpstreamModelForProviderModel(cfg, provider, allowed)
		if selected == allowed || selectedUpstream == allowed || selectedUpstream == allowedUpstream {
			return true
		}
		// An explicitly effort-suffixed allowlist entry is literal, not a family.
		if _, _, suffixed := splitKnownEffortSuffix(allowedUpstream); suffixed {
			continue
		}
		if entry, ok := ModelConfigForProviderModel(cfg, provider, allowed); ok && len(entry.ReasoningEfforts) > 0 {
			for _, effort := range entry.ReasoningEfforts {
				effort = strings.TrimSpace(effort)
				if effort != "" && (selectedUpstream == allowedUpstream+"-"+effort || selected == allowed+"-"+effort) {
					return true
				}
			}
			continue
		}
		if base, _, ok := splitKnownEffortSuffix(selectedUpstream); ok && base == allowedUpstream {
			return true
		}
		if base, _, ok := splitKnownEffortSuffix(selected); ok && base == allowed {
			return true
		}
	}
	return false
}
