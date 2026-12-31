package proxyprofile

import (
	"strings"

	"github.com/term-llm/term-llm/internal/providerspec"
	"gopkg.in/yaml.v3"
)

// ClientOnRefusal is a complete proxy-distributed refusal handover block.
// An unset rule may use Default; a rule set to "off" explicitly disables handover.
type ClientOnRefusal struct {
	Cyber   string `json:"cyber,omitempty" yaml:"cyber,omitempty"`
	Policy  string `json:"policy,omitempty" yaml:"policy,omitempty"`
	Default string `json:"default,omitempty" yaml:"default,omitempty"`
}

func (r *ClientOnRefusal) UnmarshalYAML(node *yaml.Node) error {
	var out ClientOnRefusal
	switch node.Kind {
	case yaml.ScalarNode:
		target, err := decodeRefusalYAMLTarget(node, "on_refusal.default")
		if err != nil {
			return err
		}
		out.Default = target
	case yaml.MappingNode:
		if err := out.decodeYAMLMapping(node); err != nil {
			return err
		}
		if len(node.Content) == 0 {
			out.Default = "off"
		}
	default:
		return fieldErr("on_refusal", "on_refusal must be a provider[:model] target, off, false, or a mapping of cyber, policy, and default")
	}
	if err := out.validate("on_refusal"); err != nil {
		return err
	}
	*r = out
	return nil
}

func (r *ClientOnRefusal) decodeYAMLMapping(node *yaml.Node) error {
	if node.ShortTag() != "!!map" || len(node.Content)%2 != 0 {
		return fieldErr("on_refusal", "on_refusal must be a mapping of cyber, policy, and default")
	}
	for i := 0; i < len(node.Content); i += 2 {
		key := node.Content[i]
		if key.Kind != yaml.ScalarNode || key.ShortTag() != "!!str" {
			return fieldErr("on_refusal", "on_refusal keys must be cyber, policy, or default")
		}
		path := "on_refusal." + key.Value
		var dst *string
		switch key.Value {
		case "cyber":
			dst = &r.Cyber
		case "policy":
			dst = &r.Policy
		case "default":
			dst = &r.Default
		default:
			return fieldErr(path, "unknown on_refusal key %q; expected cyber, policy, or default", key.Value)
		}
		if *dst != "" {
			return fieldErr(path, "duplicate on_refusal key %q", key.Value)
		}
		target, err := decodeRefusalYAMLTarget(node.Content[i+1], path)
		if err != nil {
			return err
		}
		*dst = target
	}
	return nil
}

func decodeRefusalYAMLTarget(node *yaml.Node, path string) (string, error) {
	if node.Kind == yaml.ScalarNode {
		switch node.ShortTag() {
		case "!!str":
			target := strings.TrimSpace(node.Value)
			if strings.EqualFold(target, "off") {
				return "off", nil
			}
			if target != "" {
				return target, nil
			}
		case "!!bool":
			if strings.EqualFold(node.Value, "false") {
				return "off", nil
			}
		}
	}
	return "", fieldErr(path, "%s must be off, false, or a non-empty provider[:model] target", path)
}

func (r ClientOnRefusal) MarshalYAML() (any, error) {
	if r.Cyber == "" && r.Policy == "" && r.Default != "" {
		return r.Default, nil
	}
	type refusalYAML ClientOnRefusal
	return refusalYAML(r), nil
}

func (r *ClientOnRefusal) validate(prefix string) error {
	if r == nil {
		return nil
	}
	if *r == (ClientOnRefusal{}) {
		return fieldErr(prefix, "%s must specify a target or be off", prefix)
	}
	for _, rule := range []struct{ key, target string }{
		{"cyber", r.Cyber}, {"policy", r.Policy}, {"default", r.Default},
	} {
		if rule.target == "" || strings.EqualFold(strings.TrimSpace(rule.target), "off") {
			continue
		}
		if _, _, _, err := providerspec.ParseRefusalTarget(rule.target); err != nil {
			path := prefix + "." + rule.key
			return fieldErr(path, "%s: %v", path, err)
		}
	}
	return nil
}
