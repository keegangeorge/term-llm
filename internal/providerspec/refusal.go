package providerspec

import (
	"fmt"
	"strings"
	"unicode"
)

// ParseRefusalTarget splits a provider[:model] handover target. Model IDs may
// contain colons. Availability and authorization depend on the calling client.
func ParseRefusalTarget(raw string) (provider, model string, hasModel bool, err error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", "", false, fmt.Errorf("target must not be empty")
	}
	p, m, hasColon := strings.Cut(trimmed, ":")
	p = strings.ToLower(strings.TrimSpace(p))
	if p == "" || strings.IndexFunc(p, unicode.IsSpace) >= 0 {
		return "", "", false, fmt.Errorf("invalid target %q: expected provider or provider:model", raw)
	}
	if hasColon {
		m = strings.TrimSpace(m)
		if m == "" || strings.IndexFunc(m, unicode.IsSpace) >= 0 {
			return "", "", false, fmt.Errorf("invalid target %q: model must be non-empty without whitespace", raw)
		}
	}
	return p, m, hasColon, nil
}
