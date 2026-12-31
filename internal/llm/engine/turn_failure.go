package engine

import (
	"context"
	"errors"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine/refusalhandover"

	"github.com/term-llm/term-llm/internal/runtimeoutput"
)

type engineUncommittedRetry struct {
	send                           corestream.Sender
	compaction                     *runCompactionController
	recoveredToolWork              *bool
	toolCalls                      *[]core.ToolCall
	syncToolsExecuted              *bool
	scratchpadCommitted            *bool
	scratchpadHasDiscardableOutput *bool
	retries                        *int
	priorErr                       *error
}

func (r *engineUncommittedRetry) retry(cause error) (bool, error) {
	if r.compaction.req.Persistent != nil || cause == nil || errors.Is(cause, context.Canceled) || errors.Is(cause, context.DeadlineExceeded) || !isUncommittedReplayableStreamError(cause) {
		return false, nil
	}
	if *r.recoveredToolWork || len(*r.toolCalls) > 0 || *r.syncToolsExecuted || *r.scratchpadCommitted {
		return false, nil
	}
	if *r.retries >= defaultUncommittedStreamMaxRetries {
		return false, nil
	}
	*r.retries++
	*r.priorErr = cause
	if *r.scratchpadHasDiscardableOutput {
		if err := r.send.Send(core.Event{Type: core.EventAttemptDiscard}); err != nil {
			return false, err
		}
	}
	if err := r.send.Send(core.Event{Type: core.EventRetry, RetryAttempt: *r.retries, RetryMaxAttempts: defaultUncommittedStreamMaxRetries, RetryWaitSecs: 0}); err != nil {
		return false, err
	}
	runtimeoutput.Debug("retrying failed uncommitted model stream", "attempt", *r.retries, "error", cause)
	*r.scratchpadHasDiscardableOutput = false
	if r.compaction.softActive {
		r.compaction.softUsage = core.Usage{}
	}
	return true, nil
}

type engineStreamFailureContext struct {
	ctx                                                                    context.Context
	provider                                                               core.Provider
	req                                                                    *core.Request
	send                                                                   corestream.Sender
	closeStream                                                            func()
	compaction                                                             *runCompactionController
	originalTools                                                          *[]core.ToolSpec
	originalToolChoice                                                     *core.ToolChoice
	recoveredToolWork                                                      *bool
	recoveredAtMessageCount                                                *int
	toolCalls, syncToolCalls                                               *[]core.ToolCall
	textBuilder, reasoningBuilder                                          *strings.Builder
	syncToolsExecuted, scratchpadCommitted, scratchpadHasDiscardableOutput *bool
	finishSyncToolsAfterStreamFailure                                      func(error)
	planner                                                                core.ToolSurfacePlanner
	runID                                                                  string
	modelSwitchOrdinal                                                     *int
	handover                                                               *refusalhandover.State
	attempt                                                                int
	retry                                                                  engineUncommittedRetry
	recovery                                                               *engineTurnRecovery
	recoveryCompleted                                                      *bool
}

func (e *Engine) handleChaosStreamFailure(f *engineStreamFailureContext, chaosErr error) error {
	req, send := f.req, f.send
	recoveredToolWork, recoveredAtMessageCount := *f.recoveredToolWork, *f.recoveredAtMessageCount
	toolCalls := *f.toolCalls
	syncToolsExecuted := *f.syncToolsExecuted
	scratchpadCommitted, scratchpadHasDiscardableOutput := *f.scratchpadCommitted, *f.scratchpadHasDiscardableOutput
	finishSyncToolsAfterStreamFailure := f.finishSyncToolsAfterStreamFailure
	requestNativeFallback := func(cause error, committed bool) (bool, string) {
		return e.requestNativeToolFallback(f.provider, f.req, f.planner, f.runID, cause, committed)
	}
	retryUncommittedAttempt := f.retry.retry
	recoverCommittedToolWork := func(cause error) (bool, error) {
		return e.recoverCommittedTurn(f.recovery, cause)
	}
	finishSyncToolsAfterStreamFailure(chaosErr)
	f.closeStream()
	if fallback, reason := requestNativeFallback(chaosErr, scratchpadCommitted || len(toolCalls) > 0 || syncToolsExecuted); fallback {
		if scratchpadHasDiscardableOutput {
			if sendErr := send.Send(core.Event{Type: core.EventAttemptDiscard}); sendErr != nil {
				return sendErr
			}
		}
		if sendErr := send.Send(core.Event{Type: core.EventPhase, Text: core.WarningPhasePrefix + reason}); sendErr != nil {
			return sendErr
		}
		return errEngineTurnRetry
	}
	if recoveredToolWork && len(req.Messages) == recoveredAtMessageCount && len(toolCalls) == 0 && !syncToolsExecuted {
		return chaosErr
	}
	if retried, retryErr := retryUncommittedAttempt(chaosErr); retryErr != nil {
		return retryErr
	} else if retried {
		return errEngineTurnRetry
	}
	if recovered, recoverErr := recoverCommittedToolWork(chaosErr); recoverErr != nil {
		return recoverErr
	} else if *f.recoveryCompleted {
		return nil
	} else if recovered {
		return errEngineTurnAdvance
	}
	return chaosErr
}

func (e *Engine) handleReceiveStreamFailure(f *engineStreamFailureContext, err error) error {
	return e.handleTurnStreamFailure(f, err)
}

func (e *Engine) handleEventStreamFailure(f *engineStreamFailureContext, eventErr error) error {
	return e.handleTurnStreamFailure(f, eventErr)
}

func (e *Engine) handleTurnStreamFailure(f *engineStreamFailureContext, cause error) error {
	f.finishSyncToolsAfterStreamFailure(cause)
	f.closeStream()
	if retry, overflowErr := f.compaction.recoverOverflow(f, cause); overflowErr != nil {
		return overflowErr
	} else if retry {
		return errEngineTurnRetry
	}
	if handedOver, handoverErr := e.tryFailureRefusalHandover(f, cause); handoverErr != nil {
		return handoverErr
	} else if handedOver {
		return errEngineTurnRetry
	}
	if *f.recoveredToolWork && len(f.req.Messages) == *f.recoveredAtMessageCount && len(*f.toolCalls) == 0 && !*f.syncToolsExecuted {
		return cause
	}
	return e.recoverOrFinishStreamFailure(f, cause)
}

func (e *Engine) recoverOrFinishStreamFailure(f *engineStreamFailureContext, cause error) error {
	committed := *f.scratchpadCommitted || len(*f.toolCalls) > 0 || *f.syncToolsExecuted
	if fallback, reason := e.requestNativeToolFallback(f.provider, f.req, f.planner, f.runID, cause, committed); fallback {
		if *f.scratchpadHasDiscardableOutput {
			if sendErr := f.send.Send(core.Event{Type: core.EventAttemptDiscard}); sendErr != nil {
				return sendErr
			}
		}
		if sendErr := f.send.Send(core.Event{Type: core.EventPhase, Text: core.WarningPhasePrefix + reason}); sendErr != nil {
			return sendErr
		}
		return errEngineTurnRetry
	}
	if retried, retryErr := f.retry.retry(cause); retryErr != nil {
		return retryErr
	} else if retried {
		return errEngineTurnRetry
	}
	if recovered, recoverErr := e.recoverCommittedTurn(f.recovery, cause); recoverErr != nil {
		return recoverErr
	} else if *f.recoveryCompleted {
		return nil
	} else if recovered {
		return errEngineTurnAdvance
	}
	if f.compaction.softActive {
		f.compaction.restoreSoftFailure(*f.originalTools, *f.originalToolChoice, cause)
	}
	return cause
}
