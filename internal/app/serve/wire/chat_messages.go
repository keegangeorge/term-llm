package wire

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
)

// ChatCompletionsRequest is the body of a Chat Completions request.
type ChatCompletionsRequest struct {
	Model             string             `json:"model"`
	Messages          []ChatMessage      `json:"messages"`
	Tools             []ChatTool         `json:"tools,omitempty"`
	ToolChoice        json.RawMessage    `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool              `json:"parallel_tool_calls,omitempty"`
	Temperature       *float32           `json:"temperature,omitempty"`
	TopP              *float32           `json:"top_p,omitempty"`
	MaxTokens         int                `json:"max_tokens,omitempty"`
	Stream            bool               `json:"stream,omitempty"`
	StreamOptions     *ChatStreamOptions `json:"stream_options,omitempty"`
}

// ChatStreamOptions asks for extras in a streamed answer.
type ChatStreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

// ChatMessage is one message of a Chat Completions request.
type ChatMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content,omitempty"`
	ToolCalls  []ChatToolCall  `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	Name       string          `json:"name,omitempty"`
}

// ChatToolCall is a function call in an assistant message.
type ChatToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// ParseChatMessages converts a request's messages. replaceHistory reports that they
// are the whole conversation rather than its next turn. parseContent reads the
// content of user and assistant messages.
func ParseChatMessages(msgs []ChatMessage, parseContent func(json.RawMessage) (core.Message, error)) (messages []core.Message, replaceHistory bool, err error) {
	callNameByID := make(map[string]string)
	result := make([]core.Message, 0, len(msgs))
	allToolMessages := len(msgs) > 0
	for _, msg := range msgs {
		if strings.ToLower(strings.TrimSpace(msg.Role)) != "tool" {
			allToolMessages = false
			break
		}
	}
	replaceHistory = len(msgs) > 1 && !allToolMessages

	for _, msg := range msgs {
		role := strings.ToLower(strings.TrimSpace(msg.Role))
		switch role {
		case "system":
			result = append(result, core.SystemText(ExtractMessageText(msg.Content)))
			replaceHistory = true
		case "developer":
			result = append(result, core.Message{Role: core.RoleDeveloper, Parts: []core.Part{{Type: core.PartText, Text: ExtractMessageText(msg.Content)}}})
			replaceHistory = true
		case "user":
			userMsg, err := parseContent(msg.Content)
			if err != nil {
				return nil, false, fmt.Errorf("user message: %w", err)
			}
			result = append(result, userMsg)
		case "assistant":
			assistantMsg, err := parseContent(msg.Content)
			if err != nil {
				return nil, false, fmt.Errorf("assistant message: %w", err)
			}
			parts := append([]core.Part{}, assistantMsg.Parts...)
			for _, tc := range msg.ToolCalls {
				args := tc.Function.Arguments
				if strings.TrimSpace(args) == "" {
					args = "{}"
				}
				callNameByID[tc.ID] = tc.Function.Name
				parts = append(parts, core.Part{
					Type: core.PartToolCall,
					ToolCall: &core.ToolCall{
						ID:        tc.ID,
						Name:      tc.Function.Name,
						Arguments: json.RawMessage(args),
					},
				})
			}
			if len(parts) == 0 {
				continue
			}
			result = append(result, core.Message{Role: core.RoleAssistant, Parts: parts})
			replaceHistory = true
		case "tool":
			callID := strings.TrimSpace(msg.ToolCallID)
			if callID == "" {
				return nil, false, fmt.Errorf("tool message missing tool_call_id")
			}
			name := strings.TrimSpace(msg.Name)
			if name == "" {
				name = callNameByID[callID]
			}
			result = append(result, core.ToolResultMessage(callID, name, ExtractMessageText(msg.Content), nil))
		default:
			return nil, false, fmt.Errorf("unsupported message role: %s", msg.Role)
		}
	}

	return result, replaceHistory, nil
}

// ChatCompletion is the body of a complete Chat Completions answer.
func ChatCompletion(id, model, text string, calls []core.ToolCall, usage core.Usage) map[string]any {
	message := map[string]any{
		"role":    "assistant",
		"content": text,
	}
	finishReason := "stop"
	if len(calls) > 0 {
		finishReason = "tool_calls"
		toolCalls := make([]map[string]any, 0, len(calls))
		for _, call := range calls {
			toolCalls = append(toolCalls, map[string]any{
				"id":   call.ID,
				"type": "function",
				"function": map[string]any{
					"name":      call.Name,
					"arguments": string(call.Arguments),
				},
			})
		}
		message["tool_calls"] = toolCalls
	}

	promptTokens := usage.InputTokens + usage.CachedInputTokens
	totalTokens := promptTokens + usage.OutputTokens

	return map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       message,
			"finish_reason": finishReason,
		}},
		"usage": map[string]any{
			"prompt_tokens":     promptTokens,
			"completion_tokens": usage.OutputTokens,
			"total_tokens":      totalTokens,
			"prompt_tokens_details": map[string]any{
				"cached_tokens":      usage.CachedInputTokens,
				"cache_write_tokens": usage.CacheWriteTokens,
			},
		},
	}
}
