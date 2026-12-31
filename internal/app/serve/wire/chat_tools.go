package wire

import (
	"encoding/json"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
)

// ChatTool is a tool definition in a Chat Completions request.
type ChatTool struct {
	Type     string            `json:"type"`
	Name     string            `json:"name,omitempty"`
	Function *chatToolFunction `json:"function,omitempty"`
}

type chatToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

// PopulateToolResultNames fills names omitted from tool results in messages,
// using the calls and results in history.
func PopulateToolResultNames(messages []core.Message, history []core.Message) {
	callNameByID := make(map[string]string)
	collectToolNamesByID(callNameByID, history)
	if len(callNameByID) == 0 {
		return
	}
	for i := range messages {
		for j := range messages[i].Parts {
			part := &messages[i].Parts[j]
			if part.Type != core.PartToolResult || part.ToolResult == nil {
				continue
			}
			if strings.TrimSpace(part.ToolResult.Name) != "" {
				continue
			}
			part.ToolResult.Name = callNameByID[strings.TrimSpace(part.ToolResult.ID)]
		}
	}
}

func collectToolNamesByID(callNameByID map[string]string, messages []core.Message) {
	for _, msg := range messages {
		for _, part := range msg.Parts {
			switch part.Type {
			case core.PartToolCall:
				if part.ToolCall == nil {
					continue
				}
				callID := strings.TrimSpace(part.ToolCall.ID)
				name := strings.TrimSpace(part.ToolCall.Name)
				if callID != "" && name != "" {
					callNameByID[callID] = name
				}
			case core.PartToolResult:
				if part.ToolResult == nil {
					continue
				}
				callID := strings.TrimSpace(part.ToolResult.ID)
				name := strings.TrimSpace(part.ToolResult.Name)
				if callID != "" && name != "" {
					callNameByID[callID] = name
				}
			}
		}
	}
}

// ChatToolNames returns the names of the function tools the client offers.
func ChatToolNames(tools []ChatTool) map[string]bool {
	selected := map[string]bool{}
	for _, t := range tools {
		if strings.ToLower(t.Type) != "function" {
			continue
		}
		name := strings.TrimSpace(t.Name)
		if name == "" && t.Function != nil {
			name = strings.TrimSpace(t.Function.Name)
		}
		if name != "" {
			selected[name] = true
		}
	}
	return selected
}

// ChatToolSpecs converts the function tools the client offers.
func ChatToolSpecs(tools []ChatTool) []core.ToolSpec {
	specs := make([]core.ToolSpec, 0, len(tools))
	for _, t := range tools {
		if strings.ToLower(strings.TrimSpace(t.Type)) != "function" {
			continue
		}
		name := strings.TrimSpace(t.Name)
		spec := core.ToolSpec{}
		if t.Function != nil {
			if name == "" {
				name = strings.TrimSpace(t.Function.Name)
			}
			spec.Description = t.Function.Description
			spec.Schema = t.Function.Parameters
		}
		if name == "" {
			continue
		}
		spec.Name = name
		specs = append(specs, spec)
	}
	return specs
}

// ParseToolChoice reads an OpenAI tool_choice, falling back to automatic choice.
func ParseToolChoice(raw json.RawMessage) core.ToolChoice {
	if len(raw) == 0 {
		return core.ToolChoice{Mode: core.ToolChoiceAuto}
	}
	value := strings.TrimSpace(string(raw))
	if value == "" || value == "null" {
		return core.ToolChoice{Mode: core.ToolChoiceAuto}
	}

	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		switch strings.ToLower(strings.TrimSpace(text)) {
		case "none":
			return core.ToolChoice{Mode: core.ToolChoiceNone}
		case "required":
			return core.ToolChoice{Mode: core.ToolChoiceRequired}
		default:
			return core.ToolChoice{Mode: core.ToolChoiceAuto}
		}
	}

	var obj struct {
		Type     string `json:"type"`
		Name     string `json:"name"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil {
		if strings.ToLower(strings.TrimSpace(obj.Type)) == "function" {
			name := strings.TrimSpace(obj.Name)
			if name == "" {
				name = strings.TrimSpace(obj.Function.Name)
			}
			if name != "" {
				return core.ToolChoice{Mode: core.ToolChoiceName, Name: name}
			}
		}
	}
	return core.ToolChoice{Mode: core.ToolChoiceAuto}
}
