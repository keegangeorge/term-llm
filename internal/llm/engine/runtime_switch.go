package engine

import (
	"context"
	"fmt"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
)

// applyPendingRequestModelSwitch applies one queued runtime change at the
// provider-turn boundary. The run loop retains turn and ordering ownership.
func (e *Engine) applyPendingRequestModelSwitch(ctx context.Context, req *core.Request, send corestream.Sender, runID string, ordinal *int, attempt int) error {
	pending := e.drainPendingRequestRuntimeSwitch()
	if pending.model == "" && pending.reasoningEffort == "" {
		return nil
	}
	targetModel := pending.model
	if targetModel == "" {
		targetModel = req.Model
	}
	targetEffort := pending.reasoningEffort
	previousModel := strings.TrimSpace(req.Model)
	previousEffort := strings.TrimSpace(req.ReasoningEffort)
	if targetModel == previousModel && targetEffort == previousEffort {
		return nil
	}
	if req.Persistent != nil {
		return fmt.Errorf("switching model or effort stops a persistent turn; explicitly start a new turn to use %q", targetModel)
	}
	if previousModel == "" || targetModel == "" {
		return fmt.Errorf("model switch requires complete runtime identity: %q -> %q", previousModel, targetModel)
	}
	req.Model = targetModel
	req.ReasoningEffort = targetEffort
	*ordinal++
	change := RuntimeSwitch{
		PreviousModel:           previousModel,
		PreviousReasoningEffort: previousEffort,
		Model:                   targetModel,
		ReasoningEffort:         targetEffort,
		ProviderTurnIndex:       attempt,
		BoundaryID:              fmt.Sprintf("%s:model-switch:%d", runID, *ordinal),
	}
	if callback := e.getRuntimeSwitchCallback(); callback != nil {
		callbackCtx, cancel := callbackContext(ctx)
		err := callback(callbackCtx, change)
		cancel()
		if err != nil {
			return fmt.Errorf("persist model switch boundary: %w", err)
		}
	}
	if err := send.Send(change.event()); err != nil {
		return err
	}
	if req.DebugRaw {
		provider := e.currentProvider()
		env.debugRawRequest(req.DebugRaw, provider.Name(), provider.Credential(), *req, fmt.Sprintf("Request model switched before turn %d", attempt))
	}
	return nil
}

// ModelSwapMarker is the durable equivalent of the engine's switch event.
func (s RuntimeSwitch) ModelSwapMarker(fallbackProvider string) core.ModelSwapMarker {
	return s.event().ModelSwapMarker(fallbackProvider)
}

func (s RuntimeSwitch) event() core.Event {
	return core.Event{
		Type: core.EventModelSwitch, Text: s.Model, Model: s.Model, Provider: s.Provider, ReasoningEffort: s.ReasoningEffort,
		PreviousProvider: s.PreviousProvider, PreviousModel: s.PreviousModel, PreviousReasoningEffort: s.PreviousReasoningEffort,
		ProviderTurnIndex: s.ProviderTurnIndex, ProviderTurnIndexSet: true, ModelSwitchBoundaryID: s.BoundaryID, Refusal: s.Refusal.Clone(),
	}
}
