package proxyprofile

import (
	"slices"
	"strings"

	"github.com/term-llm/term-llm/internal/providerspec"
)

// AdvertisedFor projects a preview for the given discovery capabilities,
// without filtering targets by client grants. Proxy-only headers are omitted.
func (c *ClientProviderConfig) AdvertisedFor(caps map[string]bool) *ClientProviderConfig {
	return c.advertisedFor(caps, nil)
}

// AdvertisedForGrants projects live discovery. Only granted inference
// providers are eligible; a nil or empty grant set permits no targets.
func (c *ClientProviderConfig) AdvertisedForGrants(caps, granted map[string]bool) *ClientProviderConfig {
	return c.advertisedFor(caps, func(id string) bool { return granted[id] })
}

func (c *ClientProviderConfig) advertisedFor(caps map[string]bool, allowed func(string) bool) *ClientProviderConfig {
	if c == nil {
		return nil
	}
	// Never redact in-place: the published snapshot is shared by all callers.
	out := *c
	out.Headers = nil
	out.Models = slices.Clone(c.Models)
	if !caps[StallGuardDiscoveryCapability] {
		out.StallGuard = nil
		for i := range out.Models {
			out.Models[i].StallGuard = nil
		}
	}
	refusal := caps[OnRefusalDiscoveryCapability]
	out.OnRefusal = projectOnRefusal(out.OnRefusal, refusal, allowed)
	for i := range out.Models {
		out.Models[i].OnRefusal = projectOnRefusal(out.Models[i].OnRefusal, refusal, allowed)
	}
	if out.IsZero() {
		return nil
	}
	return &out
}

func projectOnRefusal(block *ClientOnRefusal, supported bool, allowed func(string) bool) *ClientOnRefusal {
	if !supported || block == nil {
		return nil
	}
	if allowed == nil {
		return block // Admin preview.
	}
	project := func(raw string) string {
		if raw == "" {
			return ""
		}
		if strings.EqualFold(strings.TrimSpace(raw), "off") {
			return "off"
		}
		if provider, _, _, err := providerspec.ParseRefusalTarget(raw); err == nil && allowed(provider) {
			return raw
		}
		// Omitting the entry could activate the default or a less-specific block.
		return "off"
	}
	return &ClientOnRefusal{
		Cyber:   project(block.Cyber),
		Policy:  project(block.Policy),
		Default: project(block.Default),
	}
}
