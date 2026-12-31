package inspector

import (
	"charm.land/lipgloss/v2"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/inspect"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/ui"
)

func TestInspectorModelSpeedTiers(t *testing.T) {
	styles := ui.DefaultStyles()
	event := core.ModelSwapEventMessage(core.ModelSwapMarker{
		FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-high-fast",
		ToProvider: "chatgpt", ToModel: "gpt-6.2-sol-high-ultrafast",
	})
	msg := session.NewMessage("test", event, 0)
	m := NewWithConfig([]session.Message{*msg}, 135, 20, styles, nil, &Config{
		ModelInfo: inspect.ModelInfo{Provider: "chatgpt", Model: "gpt-6.2-sol", Effort: "high", ServiceTier: core.ServiceTierUltrafast},
	})
	view := m.View().Content
	fast := lipgloss.NewStyle().Foreground(styles.Theme().Warning).Render("fast")
	ultrafast := lipgloss.NewStyle().Foreground(styles.Theme().Spinner).Render("ultrafast")
	for _, want := range []string{"Provider: ", "chatgpt", "gpt-6.2-sol / high · " + ultrafast,
		"Model switch: chatgpt:gpt-6.2-sol / high · " + fast, "→ chatgpt:gpt-6.2-sol / high · " + ultrafast} {
		if !strings.Contains(view, want) {
			t.Errorf("missing %q in %q", want, view)
		}
	}
}

func TestInspectorAbandonedModelSwitch(t *testing.T) {
	for _, test := range []struct{ status, want string }{
		{"cancelled", "cancelled; restored opus"},
		{"interrupted", "interrupted; continuing on opus"},
	} {
		t.Run(test.status, func(t *testing.T) {
			msg := session.NewMessage("test", core.ModelSwapEventMessage(core.ModelSwapMarker{
				FromModel: "opus", ToModel: "sol", Status: test.status, Strategy: "handover",
			}), 0)
			view := NewWithConfig([]session.Message{*msg}, 135, 20, ui.DefaultStyles(), nil, &Config{}).View().Content
			if !strings.Contains(view, test.want) {
				t.Fatalf("missing %q in %q", test.want, view)
			}
		})
	}
}

func TestInspectorRefusalModelSwitch(t *testing.T) {
	msg := session.NewMessage("test", core.ModelSwapEventMessage(core.ModelSwapMarker{
		FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-medium",
		ToProvider: "claude-bin", ToModel: "opus-max",
		Strategy: "refusal", Status: core.ModelSwapSucceeded,
		Refusal: &core.RefusalDetails{Type: core.RefusalTypeCyber, Code: "cyber_policy", Message: "flagged for cyber risk"},
	}), 0)
	view := ui.StripANSI(NewWithConfig([]session.Message{*msg}, 140, 20, ui.DefaultStyles(), nil, &Config{}).View().Content)
	for _, want := range []string{
		"⚠ chatgpt:gpt-6.2-sol-medium refused this request (cyber): flagged for cyber risk",
		"Model switch: chatgpt:gpt-6.2-sol-medium → claude-bin:opus / max (after refusal)",
	} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q in %q", want, view)
		}
	}
}
