package core

import (
	"cmp"
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
)

const ModelSwapEventType = "model_swap"

// Outcomes of a switch. Older markers have no status and record a switch that
// took effect. Only ModelSwapSucceeded changes the session's model.
const (
	ModelSwapStarted     = "started"
	ModelSwapSucceeded   = "succeeded"
	ModelSwapFailed      = "failed"
	ModelSwapCancelled   = "cancelled"
	ModelSwapInterrupted = "interrupted"
)

// RefusalDetails is the display-safe reason for a provider-initiated refusal.
// It contains no request body or provider transport state.
type RefusalDetails struct {
	Type    string `json:"type,omitempty"`
	Code    string `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
}

// ModelSwapMarker is a durable non-LLM transcript event describing a provider
// or model switch. Store/render layers may persist this, but provider request
// builders must filter RoleEvent messages before sending context to an LLM.
type ModelSwapMarker struct {
	Type         string          `json:"type"`
	FromProvider string          `json:"from_provider,omitempty"`
	FromModel    string          `json:"from_model,omitempty"`
	FromEffort   string          `json:"from_effort,omitempty"`
	FromAgent    string          `json:"from_agent,omitempty"`
	ToProvider   string          `json:"to_provider,omitempty"`
	ToModel      string          `json:"to_model,omitempty"`
	ToEffort     string          `json:"to_effort,omitempty"`
	ToAgent      string          `json:"to_agent,omitempty"`
	Strategy     string          `json:"strategy,omitempty"`
	Status       string          `json:"status,omitempty"`
	BoundaryID   string          `json:"boundary_id,omitempty"`
	DisplayText  string          `json:"display_text,omitempty"`
	Refusal      *RefusalDetails `json:"refusal,omitempty"`
}

// ModelSwapMarker projects a runtime switch identically for live and saved views.
// Same-provider changes omit the provider on the engine event.
func (e Event) ModelSwapMarker(fallbackProvider string) ModelSwapMarker {
	marker := ModelSwapMarker{
		Type: ModelSwapEventType, BoundaryID: e.ModelSwitchBoundaryID, Status: ModelSwapSucceeded,
		FromProvider: cmp.Or(e.PreviousProvider, fallbackProvider), FromModel: e.PreviousModel, FromEffort: e.PreviousReasoningEffort,
		ToProvider: cmp.Or(e.Provider, fallbackProvider), ToModel: cmp.Or(e.Model, e.Text), ToEffort: e.ReasoningEffort,
	}
	if r := e.Refusal; r != nil {
		marker.Strategy = "refusal"
		marker.Refusal = &RefusalDetails{Type: r.Type, Code: r.Code, Message: r.Explanation}
	}
	return marker
}

func refusalLabel(r *RefusalDetails) string {
	if r != nil && r.Type != "" {
		return " (" + r.Type + ")"
	}
	return ""
}

// RefusalNotice is the compact single-line form for notifications.
func RefusalNotice(marker ModelSwapMarker) string {
	from := formatProviderModelEffort(marker.FromProvider, marker.FromModel, marker.FromEffort)
	to := formatProviderModelEffort(marker.ToProvider, marker.ToModel, marker.ToEffort)
	return fmt.Sprintf("⚠ %s refused this request%s → %s", from, refusalLabel(marker.Refusal), to)
}

func formatRefusal(from string, r *RefusalDetails) string {
	text := "⚠ " + from + " refused this request" + refusalLabel(r)
	explanation := strings.Map(func(c rune) rune {
		if unicode.IsControl(c) {
			return ' '
		}
		return c
	}, r.Message)
	message := []rune(strings.Join(strings.Fields(explanation), " "))
	if len(message) > 120 {
		message = append(message[:119], '…')
	}
	if len(message) > 0 {
		text += ": " + string(message)
	}
	return text
}

// ModelSwapEventMessage returns a RoleEvent message suitable for durable
// transcript storage. It intentionally uses a text part containing structured
// JSON so existing session storage schemas can persist it without migration.
func ModelSwapEventMessage(marker ModelSwapMarker) Message {
	marker.Type = ModelSwapEventType
	if strings.TrimSpace(marker.DisplayText) == "" {
		marker.DisplayText = FormatModelSwapMarker(marker)
	}
	data, err := json.Marshal(marker)
	if err != nil {
		data = []byte(fmt.Sprintf(`{"type":"%s","display_text":"%s"}`, ModelSwapEventType, strings.ReplaceAll(marker.DisplayText, `"`, `'`)))
	}
	return Message{Role: RoleEvent, Parts: []Part{{Type: PartText, Text: string(data)}}}
}

// ParseModelSwapMarker extracts a model-swap marker from a durable event
// message.
func ParseModelSwapMarker(msg Message) (ModelSwapMarker, bool) {
	if msg.Role != RoleEvent {
		return ModelSwapMarker{}, false
	}
	for _, part := range msg.Parts {
		if part.Type != PartText || strings.TrimSpace(part.Text) == "" {
			continue
		}
		var marker ModelSwapMarker
		if err := json.Unmarshal([]byte(part.Text), &marker); err != nil {
			continue
		}
		if marker.Type != ModelSwapEventType {
			continue
		}
		if strings.TrimSpace(marker.DisplayText) == "" {
			marker.DisplayText = FormatModelSwapMarker(marker)
		}
		return marker, true
	}
	return ModelSwapMarker{}, false
}

func FormatModelSwapMarker(marker ModelSwapMarker) string {
	from := formatProviderModelEffort(marker.FromProvider, marker.FromModel, marker.FromEffort)
	to := formatProviderModelEffort(marker.ToProvider, marker.ToModel, marker.ToEffort)
	if from == "" {
		from = "previous model"
	}
	if to == "" {
		to = "target model"
	}
	from = formatModelSwapAgent(from, marker.FromAgent)
	to = formatModelSwapAgent(to, marker.ToAgent)
	strategy := strings.TrimSpace(marker.Strategy)
	status := strings.TrimSpace(marker.Status)
	switch status {
	case ModelSwapFailed, ModelSwapCancelled, ModelSwapInterrupted:
		return fmt.Sprintf("↔ Model switch %s: %s → %s; restored %s", status, from, to, from)
	case ModelSwapStarted:
		return fmt.Sprintf("↔ Model switch: %s → %s", from, to)
	default:
		if marker.Refusal != nil {
			return fmt.Sprintf("%s\n↔ Model switch: %s → %s (after refusal)", formatRefusal(from, marker.Refusal), from, to)
		}
		if strategy == "handover" {
			return fmt.Sprintf("↔ Model switch: %s → %s (handover)", from, to)
		}
		return fmt.Sprintf("↔ Model switch: %s → %s", from, to)
	}
}

func formatProviderModelEffort(provider, model, effort string) string {
	provider = strings.TrimSpace(provider)
	model = strings.TrimSpace(model)
	effort = strings.TrimSpace(effort)
	base := ""
	switch {
	case provider != "" && model != "":
		base = provider + ":" + model
	case provider != "":
		base = provider
	case model != "":
		base = model
	}
	if effort != "" {
		if base == "" {
			return effort
		}
		return base + " / " + effort
	}
	return base
}

func formatModelSwapAgent(model, agent string) string {
	if agent = strings.TrimSpace(agent); agent != "" {
		return "@" + strings.TrimPrefix(agent, "@") + " " + model
	}
	return model
}
