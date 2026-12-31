package serve

import (
	"github.com/term-llm/term-llm/internal/app/serve/wire"
	"github.com/term-llm/term-llm/internal/llm/core"
)

type (
	chatMessage  = wire.ChatMessage
	chatToolCall = wire.ChatToolCall
)

func parseChatMessages(msgs []chatMessage) ([]core.Message, bool, error) {
	return wire.ParseChatMessages(msgs, parseUserMessageContent)
}

func chatCompletionFinalResponse(result serveRunResult, model string) map[string]any {
	return wire.ChatCompletion("chatcmpl_"+randomSuffix(), model, result.Text.String(), result.ToolCalls, result.Usage)
}
