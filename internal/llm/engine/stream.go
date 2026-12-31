package engine

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine/refusalhandover"

	"github.com/term-llm/term-llm/internal/llm/usagelog"
	"github.com/term-llm/term-llm/internal/restart"
)

// Stream returns a stream, applying external tools when needed.
func (e *Engine) Stream(ctx context.Context, req core.Request) (_ core.Stream, streamErr error) {
	sessionID := req.SessionID
	if req.Resume != nil && req.Resume.Request.SessionID != "" {
		sessionID = req.Resume.Request.SessionID
	}
	if sessionID == "" {
		sessionID = core.SessionIDFromContext(ctx)
	}
	if !e.tryStartSessionWork(sessionID) {
		return nil, ErrSessionWorkSettling
	}
	done := func() { e.finishSessionWork(sessionID) }
	defer func() {
		if streamErr != nil {
			done()
		}
	}()
	ctx = hideInheritedPersistentClock(ctx)
	req, err := e.restoreStreamRequest(req)
	if err != nil {
		return nil, err
	}
	ctx = env.withDebugDiagnosticSink(ctx, e.debugLogger)
	// Until this request is proven agentic, it has no boundary at which it can
	// consume steering. This also clears accepting state left by a prior run.
	e.markSteeringRunNonConsuming()
	req.Messages = refusalhandover.ProviderHistory(req.Messages)

	persistentProvider, err := e.persistentProvider(req)
	if err != nil {
		return nil, err
	}
	provider := e.currentProvider()
	caps := provider.Capabilities()
	handover := refusalhandover.NewState(req)

	// 1. Handle external search/fetch tool injection and execution-policy filtering.
	refusalhandover.ApplySearchTools(&req, caps, handover.InitialSearch, false, handover.BaseTools, e.lookupToolSpec, e.FilterAllowedToolSpecs)
	ctx = scopeRecallRun(ctx, req, caps)
	var planner core.ToolSurfacePlanner
	if req.EnableToolDiscovery {
		planner = e.currentToolPlanner()
	}
	validateNamedChoice := func(choice core.ToolChoice) error {
		if choice.Mode != core.ToolChoiceName || hasToolNamed(req.Tools, choice.Name) {
			return nil
		}
		// The only missing forced name a planner may defer validation for is the
		// exact authorised MCP wrapper it can make visible at BeginRun.
		if planner != nil && planner.CanActivateDeferredTool(choice.Name) {
			return nil
		}
		return fmt.Errorf("selected tool %q is not allowed by the active tool filter", choice.Name)
	}
	if err := validateNamedChoice(req.ToolChoice); err != nil {
		return nil, err
	}
	if req.LastTurnToolChoice != nil {
		if err := validateNamedChoice(*req.LastTurnToolChoice); err != nil {
			return nil, err
		}
	}
	if len(req.Tools) == 0 && planner == nil {
		req.ToolChoice = core.ToolChoice{}
		req.LastTurnToolChoice = nil
	}

	// Restorable session context is capability-gated by the final filtered specs
	// and provider support. Requests without such a configured tool never touch
	// its controller or store.
	e.prepareRequestContext(ctx, &req)

	if req.DebugRaw {
		debugReq := e.prepareProviderRequestWithContext(stripRecallTools(req), false, true)
		env.debugRawRequest(req.DebugRaw, provider.Name(), provider.Credential(), debugReq, "Request")
	}

	if e.usesAgenticLoop(ctx, req, caps, planner) {
		return e.startLoopStream(ctx, req, provider, persistentProvider, handover, done)
	}

	// 3. Simple stream (no tools or no provider support for tools). Model output is
	// staged in an attempt-local scratchpad until the stream completes; if the
	// transport fails first, we can discard the scratchpad and replay safely.
	runID := e.beginToolRun()
	if req.SessionID != "" {
		ctx = core.ContextWithSessionID(ctx, req.SessionID)
	}
	ctx = core.ContextWithToolRunID(ctx, runID)
	req = stripRecallTools(req)
	if e.debugLogger != nil {
		debugReq := e.prepareProviderRequestWithContext(req, false, true)
		e.debugLogger.LogRequest(provider.Name(), req.Model, debugReq)
	}
	stream := newSessionWorkStream(ctx, done, func(ctx context.Context, send corestream.Sender) error {
		return e.runSimpleScratchpad(ctx, req, send, simpleScratchpadState{runID: runID, handover: handover})
	})
	stream = usagelog.Wrap(stream, provider.Name(), req.Model)
	stream = e.wrapDebugLoggingStream(stream)
	stream = &cleanupStream{inner: stream, cleanup: e.cleanupCurrentProviderTurn}
	stream = &fileTrackingRunStream{inner: stream, start: func() {
		e.recordFileTrackingRunStart(ctx, req.SessionID, runID)
	}, complete: func() {
		e.recordFileTrackingRunComplete(ctx, req.SessionID, runID)
		e.endToolRun(runID)
	}}
	return stream, nil
}

// An explicit swarm needs the loop to check the actual first-turn surface,
// including when the chosen provider cannot make tool calls.
func (e *Engine) usesAgenticLoop(ctx context.Context, req core.Request, caps core.Capabilities, planner core.ToolSurfacePlanner) bool {
	return req.SwarmModel != "" || req.Persistent != nil || restart.CurrentTask(ctx) != nil || req.Resume != nil ||
		(caps.ToolCalls && (len(req.Tools) > 0 || planner != nil || e.providerSupportsImmediateInterruption()))
}

func (e *Engine) startLoopStream(ctx context.Context, req core.Request, provider core.Provider, persistent core.PersistentProvider, handover *refusalhandover.State, done func()) (core.Stream, error) {
	if req.Persistent != nil {
		if err := req.Persistent.Claim(); err != nil {
			return nil, err
		}
		resetProviderConversation(provider)
	}
	e.beginSteeringRun(getMaxTurns(req) > 1)
	if req.SessionID != "" {
		// Tools read this for session-scoped concerns like file-change tracking.
		ctx = core.ContextWithSessionID(ctx, req.SessionID)
	}
	stream := newSessionWorkStream(ctx, done, func(ctx context.Context, send corestream.Sender) error {
		// Expire at worker exit, not when a script observation yields or a
		// cancelling client stops receiving this stream.
		defer e.endRecallRun(recallRunFrom(ctx))
		if persistent != nil {
			return e.runPersistent(ctx, req, send, persistent.PersistentLocalClock())
		}
		return e.runLoop(ctx, req, send, runLoopState{handover: handover})
	})
	stream = usagelog.Wrap(stream, provider.Name(), req.Model)
	stream = e.wrapDebugLoggingStream(stream)
	stream = &cleanupStream{inner: stream, cleanup: e.cleanupCurrentProviderTurn}

	return stream, nil
}

type fileTrackingRunStream struct {
	inner     core.Stream
	start     func()
	complete  func()
	startOnce sync.Once
	once      sync.Once
}

func (s *fileTrackingRunStream) begin() {
	s.startOnce.Do(func() {
		if s.start != nil {
			s.start()
		}
	})
}
func (s *fileTrackingRunStream) finish() {
	s.once.Do(s.complete)
}
func (s *fileTrackingRunStream) Recv() (core.Event, error) {
	s.begin()
	event, err := s.inner.Recv()
	if err != nil || event.Type == core.EventDone || event.Type == core.EventError {
		s.finish()
	}
	return event, err
}
func (s *fileTrackingRunStream) Close() error {
	s.begin()
	err := s.inner.Close()
	s.finish()
	return err
}

// hasToolNamed checks if a tool with the given name exists in the tool list.
func hasToolNamed(tools []core.ToolSpec, name string) bool {
	for _, t := range tools {
		if t.Name == name {
			return true
		}
	}
	return false
}

func isUncommittedReplayableStreamError(err error) bool {
	if err == nil {
		return false
	}
	var incomplete *corestream.StreamIncompleteError
	if errors.As(err, &incomplete) {
		return true
	}
	return env.isNonRecoverableStreamError(err)
}

func isCommittedStreamRecoveryError(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var incomplete *corestream.StreamIncompleteError
	if errors.As(err, &incomplete) {
		return true
	}
	return env.isNonRecoverableStreamError(err)
}
