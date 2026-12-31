package responses

import (
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/providerhttp"
)

const (
	responsesCodeCyberPolicy   = "cyber_policy"
	responsesCodeInvalidPrompt = "invalid_prompt"
)

// invalid_prompt also covers ordinary validation errors. Require an affirmative
// flagging statement, not a field name or a negation such as "not flagged".
const promptSubject = `(?:prompt|request|content|input)`

var flaggedPrompt = regexp.MustCompile(`(?i)(?:^|[.:;,!?]\s*)(?:` +
	`(?:(?:your|the|this)\s+)?` + promptSubject + `\s+(?:(?:was|is|has\s+been)\s+)?flagged\b|` +
	`we\s+(?:have\s+)?flagged\s+(?:(?:your|the|this)\s+)?` + promptSubject + `\b|` +
	`flagged(?:[.!]?$|\s+(?:as|for|by)\b))`)

// classifyResponsesError maps Responses API safety refusal errors to a
// normalized RefusalError. Non-refusal errors return nil.
func classifyResponsesError(apiErr *responsesError, diagnosticText func(string) string) *core.RefusalError {
	if apiErr == nil {
		return nil
	}
	code := strings.TrimSpace(apiErr.Code)
	msg := strings.TrimSpace(apiErr.Message)
	var refusalType string
	switch code {
	case responsesCodeCyberPolicy:
		refusalType = core.RefusalTypeCyber
	case responsesCodeInvalidPrompt:
		if !flaggedPrompt.MatchString(msg) {
			return nil
		}
		refusalType = core.RefusalTypePolicy
	default:
		return nil
	}
	explanation := msg
	if diagnosticText != nil {
		explanation = diagnosticText(explanation)
	}
	return &core.RefusalError{
		Provider:    "Responses API",
		Type:        refusalType,
		Code:        code,
		Explanation: explanation,
	}
}

func parseResponsesErrorBody(body string) *responsesError {
	if strings.TrimSpace(body) == "" {
		return nil
	}
	var payload struct {
		responsesError
		Error  *responsesError `json:"error"`
		Detail any             `json:"detail"`
	}
	if json.Unmarshal([]byte(body), &payload) != nil {
		return nil
	}
	apiErr := payload.Error
	if apiErr == nil {
		apiErr = &payload.responsesError
		if apiErr.Message == "" {
			apiErr.Message, _ = payload.Detail.(string)
		}
	}
	return apiErr
}

// responsesRefusalError wraps an HTTP status error so errors.As finds both
// *core.RefusalError and the underlying *providerhttp.StatusError without
// changing the visible error text.
type responsesRefusalError struct {
	err     error
	refusal *core.RefusalError
}

func (e *responsesRefusalError) Error() string {
	return e.err.Error()
}

func (e *responsesRefusalError) Unwrap() []error {
	return []error{e.err, e.refusal}
}

func wrapResponsesHTTPError(resp *http.Response, err error) error {
	if err == nil {
		return nil
	}
	var existing *core.RefusalError
	if errors.As(err, &existing) {
		return err
	}
	var statusErr *providerhttp.StatusError
	if !errors.As(err, &statusErr) || statusErr == nil {
		return err
	}
	apiErr := parseResponsesErrorBody(statusErr.ProtocolBody())
	var redact func(string) string
	if resp != nil {
		redact = func(text string) string {
			return providerhttp.DiagnosticText(resp, text)
		}
	} else if statusErr.ProtocolBody() != statusErr.Body {
		// Fall back to the already-redacted display body if resp was unavailable.
		if redactedErr := parseResponsesErrorBody(statusErr.Body); redactedErr != nil && strings.TrimSpace(redactedErr.Message) != "" {
			redact = func(string) string {
				return strings.TrimSpace(redactedErr.Message)
			}
		}
	}
	refusal := classifyResponsesError(apiErr, redact)
	if refusal == nil {
		return err
	}
	return &responsesRefusalError{err: err, refusal: refusal}
}

func isResponsesRefusalError(err error) bool {
	if err == nil {
		return false
	}
	var refusal *core.RefusalError
	return errors.As(err, &refusal)
}
