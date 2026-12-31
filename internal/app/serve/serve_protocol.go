package serve

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/term-llm/term-llm/internal/app/serve/filechanges"
	"github.com/term-llm/term-llm/internal/app/serve/wire"
	"github.com/term-llm/term-llm/internal/app/uploads"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
)

type sessionInterruptRequest struct {
	Message            string          `json:"message"`
	Content            json.RawMessage `json:"content"`
	SteeringID         string          `json:"steering_id"`
	ClientMessageID    string          `json:"client_message_id,omitempty"`
	Delivery           string          `json:"delivery,omitempty"`
	ExpectedResponseID string          `json:"expected_response_id,omitempty"`
	ExpectedRunEpoch   int64           `json:"expected_run_epoch,omitempty"`
	DictationFallback  string          `json:"dictation_fallback,omitempty"`
	VoiceHandoverID    string          `json:"voice_handover_id,omitempty"`
}

type sessionRuntimeEffortRequest struct {
	Model           string `json:"model"`
	ReasoningEffort string `json:"reasoning_effort"`
}

type sessionRuntimeGoalRequest struct {
	Action      string `json:"action"`
	Objective   string `json:"objective"`
	TokenBudget *int   `json:"token_budget"`
}

func writeChatStreamChunk(w io.Writer, payload any) error {
	return wire.WriteChatStreamChunk(w, payload)
}

func setSSEHeaders(w http.ResponseWriter) { wire.SetSSEHeaders(w) }

var extractMessageText = wire.ExtractMessageText

func extractItemContent(content json.RawMessage) string {
	return extractMessageText(content)
}

const (
	diffCommentMaxPartsPerMessage       = 25
	diffCommentMaxAggregatePayloadBytes = 256 * 1024
)

// parseUserMessageContent builds a user core.Message from a content field
// that may be a plain string or an array of content parts (input_text, input_image, input_file, input_upload).
// Chat Completions-style text/image_url parts are also accepted.
// Supported image types are sent inline to the LLM and also saved to disk
// so tools can reopen the original upload later. Text-like files also get a
// text fallback so providers without native file support can still read them.
// Other files are saved to disk and referenced by a marker.
//
// Images exceeding 1 MB are resized/compressed only for the inline LLM payload
// to avoid provider errors; the saved ImagePath always points at the original
// uploaded bytes.
func parseUserMessageContent(content json.RawMessage) (core.Message, error) {
	if err := uploads.ValidateAttachmentCount(content); err != nil {
		return core.Message{}, err
	}
	var parts []map[string]json.RawMessage
	if err := json.Unmarshal(content, &parts); err == nil && len(parts) > 0 {
		var llmParts []core.Part
		diffCommentCount := 0
		diffCommentAggregateBytes := 0
		for _, part := range parts {
			partType := strings.ToLower(strings.TrimSpace(jsonString(part["type"])))
			switch partType {
			case "diff_comment":
				diffCommentCount++
				if diffCommentCount > diffCommentMaxPartsPerMessage {
					return core.Message{}, fmt.Errorf("too many diff_comment parts (max %d)", diffCommentMaxPartsPerMessage)
				}
				diffCommentAggregateBytes += len(part["diff_comment"])
				if diffCommentAggregateBytes > diffCommentMaxAggregatePayloadBytes {
					return core.Message{}, fmt.Errorf("diff_comment parts exceed aggregate payload limit (%d bytes)", diffCommentMaxAggregatePayloadBytes)
				}
				comment, err := filechanges.ParseDiffComment(part["diff_comment"])
				if err != nil {
					return core.Message{}, err
				}
				llmParts = append(llmParts, core.Part{Type: core.PartDiffComment, DiffComment: comment})
			case "input_text", "text", "output_text":
				text := jsonString(part["text"])
				if text != "" {
					llmParts = append(llmParts, core.Part{Type: core.PartText, Text: text})
				}
			case "input_upload":
				refPart, err := uploads.ParseReferencePart(part)
				if err != nil {
					return core.Message{}, err
				}
				llmParts = append(llmParts, refPart)
			case "input_image", "image_url", "input_file":
				attachment, err := uploads.ParseInlinePart(partType, part)
				if err != nil {
					return core.Message{}, err
				}
				llmParts = append(llmParts, attachment)
			}
		}
		if len(llmParts) > 0 {
			hasDiffComment := false
			hasProviderContent := false
			for _, part := range llmParts {
				hasDiffComment = hasDiffComment || part.Type == core.PartDiffComment
				hasProviderContent = hasProviderContent || ((part.Type == core.PartText || part.Type == core.PartFile) && strings.TrimSpace(part.Text) != "") || part.Type == core.PartImage
			}
			if hasDiffComment && !hasProviderContent {
				return core.Message{}, fmt.Errorf("diff_comment requires adjacent provider-facing content")
			}
			return core.Message{Role: core.RoleUser, Parts: llmParts}, nil
		}
	}
	return core.UserText(extractItemContent(content)), nil
}

var jsonString = wire.JSONStringValue

func writeOpenAIError(w http.ResponseWriter, status int, errorType, message string) {
	wire.WriteOpenAIError(w, status, errorType, message)
}

func writeJSON(w http.ResponseWriter, status int, payload any) { wire.WriteJSON(w, status, payload) }

func writeJSONGzipBody(w http.ResponseWriter, r *http.Request, status int, body []byte) {
	wire.WriteJSONGzipBody(w, r, status, body)
}

func jsonPayloadETag(body []byte) string { return wire.JSONPayloadETag(body) }

func writeJSONConditional(w http.ResponseWriter, r *http.Request, status int, payload any) {
	wire.WriteJSONConditional(w, r, status, payload)
}

func decodeJSONBody(r *http.Request, dst any) error { return wire.DecodeJSONBody(r, dst) }

const (
	requestSessionIDHeader        = "X-Term-LLM-Session-ID"
	legacyRequestSessionIDHeader  = "session_id"
	requestDraftIDHeader          = "X-Term-LLM-Draft-ID"
	requestPushSubscriptionHeader = "X-Term-LLM-Push-Subscription-ID"
)

func resolveRequestSessionID(r *http.Request) string {
	if sessionID := strings.TrimSpace(r.Header.Get(requestSessionIDHeader)); sessionID != "" {
		return sessionID
	}
	return strings.TrimSpace(r.Header.Get(legacyRequestSessionIDHeader))
}

func ensureSessionID(w http.ResponseWriter) string {
	sessionID := session.NewID()
	w.Header().Set("x-session-id", sessionID)
	return sessionID
}

func setSessionNumberHeader(w http.ResponseWriter, rt *serveRuntime) {
	if number := rt.SessionNumber(); number > 0 {
		w.Header().Set("x-session-number", strconv.FormatInt(number, 10))
	}
}

func requireJSONContentType(r *http.Request) error { return wire.RequireJSONContentType(r) }

func sessionOrRandomID(sessionID string) string {
	if sessionID != "" {
		return sanitizeID(sessionID)
	}
	return randomSuffix()
}

func sanitizeID(s string) string {
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			b.WriteRune(r)
		}
	}
	if b.Len() == 0 {
		return randomSuffix()
	}
	return b.String()
}

func randomSuffix() string { return wire.RandomSuffix() }
