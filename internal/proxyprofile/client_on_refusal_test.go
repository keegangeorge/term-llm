package proxyprofile

import (
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"github.com/term-llm/term-llm/internal/testutil/must"
	"gopkg.in/yaml.v3"
)

func TestClientOnRefusalRoundTrip(t *testing.T) {
	const input = `on_refusal: opencode-go:deepseek-v4.1-flash-max
models:
  - id: disabled
    on_refusal: off
  - id: also-disabled
    on_refusal: false
  - id: mapped
    on_refusal:
      cyber: false
      policy: alternate:CaseSensitiveModel
      default: alternate
  - inherited`
	cfg, err := ParseClientProviderYAML([]byte(input))
	must.NoErr(t, err)
	want := ClientProviderConfig{
		OnRefusal: &ClientOnRefusal{Default: "opencode-go:deepseek-v4.1-flash-max"},
		Models: []ClientModelEntry{
			{ID: "disabled", OnRefusal: &ClientOnRefusal{Default: "off"}},
			{ID: "also-disabled", OnRefusal: &ClientOnRefusal{Default: "off"}},
			{ID: "mapped", OnRefusal: &ClientOnRefusal{Cyber: "off", Policy: "alternate:CaseSensitiveModel", Default: "alternate"}},
			{ID: "inherited"},
		},
	}
	if !reflect.DeepEqual(cfg, want) {
		t.Fatalf("unexpected YAML decode: %+v", cfg)
	}

	canonical, err := MarshalClientProviderYAML(cfg)
	must.NoErr(t, err)
	var gotYAML, wantYAML any
	must.NoErr(t, yaml.Unmarshal([]byte(canonical), &gotYAML))
	must.NoErr(t, yaml.Unmarshal([]byte(`on_refusal: opencode-go:deepseek-v4.1-flash-max
models:
  - {id: disabled, on_refusal: "off"}
  - {id: also-disabled, on_refusal: "off"}
  - {id: mapped, on_refusal: {cyber: "off", policy: "alternate:CaseSensitiveModel", default: alternate}}
  - inherited`), &wantYAML))
	if !reflect.DeepEqual(gotYAML, wantYAML) {
		t.Fatalf("unexpected canonical YAML:\n%s", canonical)
	}
	reparsedYAML, err := ParseClientProviderYAML([]byte(canonical))
	must.NoErr(t, err)
	if !reflect.DeepEqual(reparsedYAML, want) {
		t.Fatalf("canonical YAML did not round-trip:\n%s", canonical)
	}

	wire, err := json.Marshal(cfg)
	must.NoErr(t, err)
	var gotJSON, wantJSON any
	must.NoErr(t, json.Unmarshal(wire, &gotJSON))
	must.NoErr(t, json.Unmarshal([]byte(`{
  "on_refusal": {"default": "opencode-go:deepseek-v4.1-flash-max"},
  "models": [
    {"id": "disabled", "on_refusal": {"default": "off"}},
    {"id": "also-disabled", "on_refusal": {"default": "off"}},
    {"id": "mapped", "on_refusal": {"cyber": "off", "policy": "alternate:CaseSensitiveModel", "default": "alternate"}},
    "inherited"
  ]
}`), &wantJSON))
	if !reflect.DeepEqual(gotJSON, wantJSON) {
		t.Fatalf("unexpected admin JSON: %s", wire)
	}
	reparsedJSON, err := ParseClientProviderJSON(wire)
	must.NoErr(t, err)
	if !reflect.DeepEqual(reparsedJSON, want) {
		t.Fatalf("admin JSON did not round-trip: %s", wire)
	}
}

func TestImportTermLLMYAMLKeepsClientOnRefusal(t *testing.T) {
	parsed, err := ImportTermLLMProviderYAML([]byte(`on_refusal:
  cyber: alternate:model
  policy: false`))
	must.NoErr(t, err)
	want := ClientOnRefusal{Cyber: "alternate:model", Policy: "off"}
	if parsed.Name != "" || parsed.Config.OnRefusal == nil || *parsed.Config.OnRefusal != want {
		t.Fatalf("bare mapping lost on_refusal: %+v", parsed)
	}
	wrapped, err := ImportTermLLMProviderYAML([]byte(`providers:
  source:
    api_key: local-only
    on_refusal: false
    models:
      - id: model
        on_refusal: alternate:model`))
	must.NoErr(t, err)
	cleaned, err := ParseClientProviderYAML([]byte(wrapped.ConfigYAML))
	must.NoErr(t, err)
	wantCfg := ClientProviderConfig{
		OnRefusal: &ClientOnRefusal{Default: "off"},
		Models:    []ClientModelEntry{{ID: "model", OnRefusal: &ClientOnRefusal{Default: "alternate:model"}}},
	}
	if wrapped.Name != "source" || !reflect.DeepEqual(cleaned, wantCfg) {
		t.Fatalf("Clean paste lost on_refusal: %+v", wrapped)
	}
}

func TestClientOnRefusalRejectsInvalidYAMLAndJSON(t *testing.T) {
	for _, scope := range []struct{ name, yaml, json string }{
		{"provider", "on_refusal: %s", `{"on_refusal": %s}`},
		{"model", "models: [{id: model, on_refusal: %s}]", `{"models": [{"id": "model", "on_refusal": %s}]}`},
	} {
		t.Run(scope.name, func(t *testing.T) {
			for _, value := range []string{`true`, `42`, `[alternate]`, `{unknown: alternate}`, `{cyber: true}`, `{cyber: 42}`, `""`, `"alternate:"`, `{default: "alternate:bad model"}`} {
				if _, err := ParseClientProviderYAML(fmt.Appendf(nil, scope.yaml, value)); err == nil {
					t.Errorf("YAML accepted on_refusal: %s", value)
				}
			}
			for _, value := range []string{`false`, `"alternate"`, `[]`, `null`, `{"unknown":"alternate"}`, `{"Cyber":"alternate"}`, `{"cyber":false}`, `{"cyber":null}`, `{"policy":""}`, `{"default":"alternate:"}`} {
				if _, err := ParseClientProviderJSON(fmt.Appendf(nil, scope.json, value)); err == nil {
					t.Errorf("admin JSON accepted on_refusal: %s", value)
				}
			}
		})
	}
}
