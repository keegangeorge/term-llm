package engine

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine/refusalhandover"
	"github.com/term-llm/term-llm/internal/restart"
	"github.com/term-llm/term-llm/internal/runtimeoutput"
)

type refusalHandoverInput struct {
	ctx                context.Context
	provider           core.Provider
	req                *core.Request
	send               corestream.Sender
	compaction         *runCompactionController
	planner            core.ToolSurfacePlanner
	runID              string
	modelSwitchOrdinal *int
	originalTools      *[]core.ToolSpec
	originalToolChoice *core.ToolChoice
	handover           *refusalhandover.State
	attempt            int
	attemptSet         bool
	hasDiscardable     *bool
	toolCalls          int
	syncToolsExecuted  bool
}

type simpleHandoverAction uint8

const (
	simpleHandoverNone simpleHandoverAction = iota
	simpleHandoverRetry
	simpleHandoverPromoteLoop
)

func (e *Engine) lookupToolSpec(name string) (core.ToolSpec, bool) {
	if e == nil || e.tools == nil {
		return core.ToolSpec{}, false
	}
	t, ok := e.tools.Get(name)
	if !ok || t == nil {
		return core.ToolSpec{}, false
	}
	return t.Spec(), true
}

func (e *Engine) cleanupCurrentProviderTurn() {
	if cleaner, ok := e.currentProvider().(ProviderTurnCleaner); ok {
		cleaner.CleanupTurn()
	}
}

func (e *Engine) registerInlineReloadFlush(task *restart.Task) func() {
	if task == nil {
		return func() {}
	}
	task.OnRequest(func() {
		if !task.Pending() {
			return
		}
		p := e.currentProvider()
		if p != nil && p.Capabilities().InlineToolLoop {
			if flusher, ok := p.(interface{ RequestReloadFlush() }); ok {
				flusher.RequestReloadFlush()
			}
		}
	})
	return func() { task.OnRequest(nil) }
}

func (e *Engine) tryFailureRefusalHandover(f *engineStreamFailureContext, cause error) (bool, error) {
	if *f.scratchpadCommitted {
		return false, nil
	}
	handedOver, err := e.attemptRefusalHandover(refusalHandoverInput{
		ctx: f.ctx, provider: f.provider, req: f.req, send: f.send, compaction: f.compaction,
		planner: f.planner, runID: f.runID, modelSwitchOrdinal: f.modelSwitchOrdinal,
		originalTools: f.originalTools, originalToolChoice: f.originalToolChoice,
		handover: f.handover, attempt: f.attempt, attemptSet: true,
		hasDiscardable: f.scratchpadHasDiscardableOutput,
		toolCalls:      len(*f.toolCalls), syncToolsExecuted: *f.syncToolsExecuted,
	}, cause)
	if handedOver {
		*f.retry.retries = 0
		*f.retry.priorErr = nil
	}
	return handedOver, err
}

func (e *Engine) handleSimpleScratchpadRefusal(ctx context.Context, provider core.Provider, req *core.Request, send corestream.Sender, runID string, ordinal *int, handover *refusalhandover.State, hasDiscardable *bool, cause error) (simpleHandoverAction, error) {
	handedOver, err := e.attemptRefusalHandover(refusalHandoverInput{
		ctx: ctx, provider: provider, req: req, send: send,
		runID: runID, modelSwitchOrdinal: ordinal, handover: handover,
		hasDiscardable: hasDiscardable,
	}, cause)
	if err != nil || !handedOver {
		return simpleHandoverNone, err
	}
	var planner core.ToolSurfacePlanner
	if req.EnableToolDiscovery {
		planner = e.currentToolPlanner()
	}
	if e.usesAgenticLoop(ctx, *req, e.currentProvider().Capabilities(), planner) {
		return simpleHandoverPromoteLoop, nil
	}
	*req = stripRecallTools(*req)
	return simpleHandoverRetry, nil
}

func (e *Engine) promoteSimpleToLoop(ctx context.Context, req core.Request, send corestream.Sender, runID string, modelSwitchOrdinal int, handover *refusalhandover.State) error {
	ctx = scopeRecallRun(ctx, req, e.currentProvider().Capabilities())
	defer e.endRecallRun(recallRunFrom(ctx))
	e.beginSteeringRun(getMaxTurns(req) > 1)
	return e.runLoop(ctx, req, send, runLoopState{runID: runID, modelSwitchOrdinal: modelSwitchOrdinal, handover: handover})
}

func (e *Engine) attemptRefusalHandover(in refusalHandoverInput, cause error) (bool, error) {
	resolver := e.RefusalHandover()
	if resolver == nil || in.handover == nil || in.ctx.Err() != nil {
		return false, nil
	}
	refusal := refusalhandover.Eligible(*in.req, cause, in.compaction != nil && in.compaction.softActive, in.toolCalls, in.syncToolsExecuted)
	if refusal == nil {
		return false, nil
	}
	prevProvider, prevModel, prevEffort := configuredProviderKey(in.provider), strings.TrimSpace(in.req.Model), strings.TrimSpace(in.req.ReasoningEffort)
	target, err := e.resolveHandoverTarget(in.ctx, resolver, in.provider, prevProvider, prevModel, cause, refusal)
	if err != nil || target == nil {
		return false, err
	}
	if err := discardRefusedAttempt(in); err != nil {
		refusalhandover.CleanupProvider(target.Provider, in.provider)
		return false, err
	}
	targetProvider, targetModel, targetEffort := refusalhandover.ResolveTargetIdentity(target, configuredProviderKey(target.Provider))
	nextOrdinal := *in.modelSwitchOrdinal + 1
	boundaryID := fmt.Sprintf("%s:model-switch:%d", in.runID, nextOrdinal)
	change := RuntimeSwitch{
		TargetProvider:   target.Provider,
		PreviousProvider: prevProvider, PreviousModel: prevModel, PreviousReasoningEffort: prevEffort,
		Provider: targetProvider, Model: targetModel, ReasoningEffort: targetEffort,
		ProviderTurnIndex: in.attempt, BoundaryID: boundaryID, Refusal: refusal.Clone(),
	}
	event := change.event()
	if err := e.notifyRefusalSwitch(in.ctx, change); err != nil {
		refusalhandover.CleanupProvider(target.Provider, in.provider)
		return false, err
	}
	e.applyRefusalHandoverTarget(in, target, targetProvider, targetModel)
	*in.modelSwitchOrdinal = nextOrdinal
	event.ProviderName = target.Provider.Name()
	if err := in.send.Send(event); err != nil {
		return false, err
	}
	// The session already changed. Publish the boundary even if the new
	// tool planner fails before the first request.
	if err := e.reinitializeHandoverPlanner(in, target.Provider); err != nil {
		return false, err
	}
	if in.req.DebugRaw {
		env.debugRawRequest(in.req.DebugRaw, target.Provider.Name(), target.Provider.Credential(), *in.req, fmt.Sprintf("Request refusal handover before turn %d", in.attempt))
	}
	return true, nil
}

func (e *Engine) resolveHandoverTarget(ctx context.Context, resolver RefusalHandoverFunc, oldProvider core.Provider, prevProvider, prevModel string, cause error, refusal *core.RefusalError) (*refusalhandover.Target, error) {
	target, buildErr := resolver(ctx, prevProvider, prevModel, refusal.Clone())
	if ctx.Err() != nil {
		if target != nil {
			refusalhandover.CleanupProvider(target.Provider, oldProvider)
		}
		return nil, ctx.Err()
	}
	if buildErr != nil {
		return nil, refusalhandover.FormatBuildError(cause, buildErr)
	}
	if target == nil {
		return nil, nil
	}
	if target.Provider == nil {
		return nil, refusalhandover.FormatBuildError(cause, errors.New("refusal handover returned nil provider"))
	}
	return target, nil
}

func discardRefusedAttempt(in refusalHandoverInput) error {
	if in.hasDiscardable == nil || !*in.hasDiscardable {
		return nil
	}
	if err := in.send.Send(core.Event{Type: core.EventAttemptDiscard, ProviderTurnIndex: in.attempt, ProviderTurnIndexSet: in.attemptSet}); err != nil {
		return err
	}
	*in.hasDiscardable = false
	return nil
}

func (e *Engine) notifyRefusalSwitch(ctx context.Context, change RuntimeSwitch) error {
	cb := e.getRuntimeSwitchCallback()
	if cb == nil {
		return nil
	}
	cbCtx, cancel := callbackContext(ctx)
	err := cb(cbCtx, change)
	cancel()
	if err != nil {
		return fmt.Errorf("persist refusal handover boundary: %w", err)
	}
	return nil
}

func (e *Engine) applyRefusalHandoverTarget(in refusalHandoverInput, target *refusalhandover.Target, targetProvider, targetModel string) {
	refusalhandover.CleanupProvider(in.provider, target.Provider)
	e.installProvider(target.Provider)
	e.ClearPendingRequestServiceTier()
	e.ClearPendingRequestModelSwitch()
	e.callbackMu.Lock()
	e.lastTurnRequest, e.lastTotalTokens, e.lastMessageCount = nil, 0, 0
	e.callbackMu.Unlock()
	e.contextNoticeEmitted.Store(false)

	refusalhandover.ApplyTargetToRequest(in.req, target, targetModel, in.handover)
	if target.IndirectVision != nil {
		e.SetIndirectVision(*target.IndirectVision)
	}
	e.reconfigureHandoverContext(target, targetProvider, targetModel, in.compaction)
	e.recomputeHandoverTools(in, target.Provider.Capabilities())
}

func (e *Engine) reconfigureHandoverContext(target *refusalhandover.Target, targetProvider, targetModel string, compaction *runCompactionController) {
	e.callbackMu.RLock()
	autoCompact := e.compactionConfig != nil
	e.callbackMu.RUnlock()
	if target.AutoCompact != nil {
		autoCompact = *target.AutoCompact
	}
	e.ConfigureContextManagement(target.Provider, targetProvider, targetModel, autoCompact)
	if target.InputLimit > 0 && !target.Provider.Capabilities().ManagesOwnContext {
		if autoCompact {
			e.SetCompaction(target.InputLimit, DefaultCompactionConfig())
		} else {
			e.SetContextTracking(target.InputLimit)
		}
	}
	compaction.refresh()
}

func (e *Engine) recomputeHandoverTools(in refusalHandoverInput, caps core.Capabilities) {
	refusalhandover.ApplySearchTools(in.req, caps, in.handover.InitialSearch, in.handover.SearchSpent, in.handover.BaseTools, e.lookupToolSpec, e.FilterAllowedToolSpecs)
	if !caps.ToolCalls {
		e.endRecallRun(recallRunFrom(in.ctx))
	}
	refusalhandover.SanitizeToolChoices(in.req, in.planner, in.originalToolChoice)
	e.prepareRequestContext(in.ctx, in.req)
	if in.originalTools != nil {
		*in.originalTools = append([]core.ToolSpec(nil), in.req.Tools...)
	}
}

func (e *Engine) reinitializeHandoverPlanner(in refusalHandoverInput, target core.Provider) error {
	if in.planner == nil {
		return nil
	}
	in.planner.EndRun(in.runID)
	in.req.NativeToolDiscovery = nil
	in.req.ToolDiscoveryNotice = ""
	resetReason, err := in.planner.BeginRun(in.ctx, target, in.req, in.runID)
	if err != nil {
		return fmt.Errorf("prepare tool discovery after refusal handover: %w", err)
	}
	if resetReason != "" {
		resetProviderConversation(target)
		runtimeoutput.Debug("reset provider conversation for tool-surface change", "reason", resetReason, "session_id", in.req.SessionID)
	}
	return nil
}
