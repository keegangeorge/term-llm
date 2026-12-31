package refusalhandover

import (
	"slices"

	"github.com/term-llm/term-llm/internal/llm/core"
)

// ProviderHistory also covers later turns and cold resumes: only replay items
// created after the last committed refusal belong to the current provider.
func ProviderHistory(messages []core.Message) []core.Message {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != core.RoleEvent {
			continue
		}
		marker, ok := core.ParseModelSwapMarker(messages[i])
		if ok && marker.Refusal != nil && marker.Status == core.ModelSwapSucceeded {
			messages = append(StripProviderReplay(messages[:i:i]), messages[i+1:]...)
			break
		}
	}
	return core.FilterConversationMessages(messages)
}

// StripProviderReplay returns a copy of messages with opaque ProviderReplay
// parts and provider-specific encrypted reasoning metadata removed so a
// different provider can safely continue the transcript. Input slices and
// stored message parts are never mutated.
func StripProviderReplay(messages []core.Message) []core.Message {
	if len(messages) == 0 {
		return messages
	}
	out := make([]core.Message, 0, len(messages))
	for _, msg := range messages {
		cleaned, keep := stripMessageReplay(msg)
		if keep {
			out = append(out, cleaned)
		}
	}
	return out
}

func stripMessageReplay(msg core.Message) (core.Message, bool) {
	if len(msg.Parts) == 0 {
		return msg, true
	}
	parts := make([]core.Part, 0, len(msg.Parts))
	for _, part := range msg.Parts {
		cleaned, keep := stripPartReplay(part)
		if keep {
			parts = append(parts, cleaned)
		}
	}
	if len(parts) == 0 {
		return core.Message{}, false
	}
	msg.Parts = parts
	return msg, true
}

func stripPartReplay(part core.Part) (core.Part, bool) {
	switch part.Type {
	case core.PartProviderReplay:
		return core.Part{}, false

	case core.PartText:
		part.ReasoningEncryptedContent = ""
		part.ReasoningItemID = ""
		part.ReasoningReplayOnly = false
		if part.ReasoningKind == core.ReasoningKindEncrypted {
			part.ReasoningKind = ""
			part.ReasoningContent = ""
			part.ReasoningSummaryParts = nil
			part.ReasoningSummaryTitle = ""
		} else if len(part.ReasoningSummaryParts) > 0 {
			part.ReasoningSummaryParts = slices.Clone(part.ReasoningSummaryParts)
		}
		if part.Text == "" &&
			part.ReasoningContent == "" &&
			len(part.ReasoningSummaryParts) == 0 &&
			part.ReasoningDisplay == nil &&
			part.PromptExcerpt == nil &&
			part.Compaction == nil {
			return core.Part{}, false
		}
		return part, true

	case core.PartToolCall:
		if part.ToolCall != nil && len(part.ToolCall.ThoughtSig) > 0 {
			cp := *part.ToolCall
			cp.ThoughtSig = nil
			part.ToolCall = &cp
		}
		return part, true

	case core.PartToolResult:
		if part.ToolResult != nil && len(part.ToolResult.ThoughtSig) > 0 {
			cp := *part.ToolResult
			cp.ThoughtSig = nil
			part.ToolResult = &cp
		}
		return part, true

	default:
		return part, true
	}
}
