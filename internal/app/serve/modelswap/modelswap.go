package modelswap

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
)

// VisibleOutput reports whether ev is output the user has seen, after which a
// failed attempt cannot silently fall back to a handover.
func VisibleOutput(ev core.Event) bool {
	switch ev.Type {
	case core.EventTextDelta:
		return ev.Text != ""
	case core.EventToolCall, core.EventToolExecStart, core.EventToolExecEnd, core.EventSteering, core.EventImageGenerated:
		return true
	default:
		return false
	}
}

// Label names one end of a switch as provider:model, or whichever is known.
func Label(provider, model string) string {
	provider, model = strings.TrimSpace(provider), strings.TrimSpace(model)
	switch {
	case provider != "" && model != "":
		return provider + ":" + model
	case provider != "":
		return provider
	case model != "":
		return model
	default:
		return "model"
	}
}

// StartMessage is the live progress text for a switch between two labelled
// runtimes. Efforts are normalized; empty means the provider default.
func StartMessage(previous, target, previousEffort, targetEffort string) string {
	effortLabel := func(effort string) string {
		if effort == "" {
			return "auto"
		}
		return effort
	}
	effortChanged := !strings.EqualFold(previousEffort, targetEffort)
	if previous == target && effortChanged {
		return fmt.Sprintf("Switching reasoning effort on %s: %s → %s; trying existing context…", previous, effortLabel(previousEffort), effortLabel(targetEffort))
	}
	if effortChanged {
		previous = fmt.Sprintf("%s / %s", previous, effortLabel(previousEffort))
		target = fmt.Sprintf("%s / %s", target, effortLabel(targetEffort))
	}
	return fmt.Sprintf("Switching model: %s → %s; trying existing context…", previous, target)
}

// Responded reports whether ev shows the target accepted the carried-over
// context and began answering, reasoning included. Stopping a turn after that
// ends the turn, not the switch.
func Responded(ev core.Event) bool {
	return ev.Type == core.EventReasoningDelta || VisibleOutput(ev)
}

// Stopped reports whether err ends a turn by cancellation or deadline rather
// than by a provider failure.
func Stopped(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

// FallbackEligible reports whether a failed naive continuation looks like a
// carried-over context the target rejected, which a handover can repair.
// Cancellation, authentication, rate limits and unknown models are not.
func FallbackEligible(err error) bool {
	var refused *core.RefusalError
	if err == nil || Stopped(err) || errors.As(err, &refused) {
		return false
	}
	msg := strings.ToLower(err.Error())
	for _, deny := range []string{"401", "403", "429", "unauthorized", "forbidden", "rate limit", "ratelimit", "quota", "insufficient", "model not found", "unknown model"} {
		if strings.Contains(msg, deny) {
			return false
		}
	}
	for _, allow := range []string{"400", "invalid_request", "invalid request", "messages", "reasoning", "thinking", "encrypted", "tool_use", "tool_result", "function_call", "role", "signature"} {
		if strings.Contains(msg, allow) {
			return true
		}
	}
	return strings.Contains(msg, "invalid")
}

// CombinedError reports both failures of a naive attempt and its handover
// retry, keeping the retry error unwrappable.
func CombinedError(naiveErr, retryErr error) error {
	if naiveErr == nil {
		return retryErr
	}
	if retryErr == nil {
		return naiveErr
	}
	return fmt.Errorf("model swap naive continuation failed: %v; handover retry failed: %w", naiveErr, retryErr)
}

// ProgressPayload is the response.model_swap.progress event for a switch.
func ProgressPayload(stage, message string, marker core.ModelSwapMarker) map[string]any {
	return map[string]any{
		"stage":             stage,
		"message":           message,
		"previous_provider": marker.FromProvider,
		"previous_model":    marker.FromModel,
		"previous_effort":   marker.FromEffort,
		"target_provider":   marker.ToProvider,
		"target_model":      marker.ToModel,
		"target_effort":     marker.ToEffort,
	}
}
