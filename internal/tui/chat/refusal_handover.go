package chat

import (
	"cmp"
	"context"
	"strings"

	tea "charm.land/bubbletea/v2"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/engine/refusalhandover"
	render "github.com/term-llm/term-llm/internal/render/chat"
	scratchwire "github.com/term-llm/term-llm/internal/scratch/wire"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/tui/chat/streamview"
	"github.com/term-llm/term-llm/internal/ui"
)

func (m *Model) newStreamActiveRuntime() *streamview.ActiveRuntime {
	if m == nil {
		return streamview.NewActiveRuntime(nil, "", "", "")
	}
	return streamview.NewActiveRuntime(m.provider, m.providerKey, m.modelName, m.effectiveWorkingDir())
}

func (m *Model) streamRuntimeSwitchCallback(streamSess *session.Session, generation uint64, active *streamview.ActiveRuntime) engine.RuntimeSwitchCallback {
	streamSessionID := sessionIDOf(streamSess)
	return func(cbCtx context.Context, change engine.RuntimeSwitch) error {
		if change.Refusal == nil {
			return nil
		}
		msg, err := session.PersistRefusalHandover(cbCtx, m.store, streamSessionID, change)
		if err != nil {
			m.handleFencedWriteError(err)
			return err
		}
		active.ApplyHandover(change)
		m.pendingMu.Lock()
		m.pendingAssistantSnapshot, m.pendingAssistantSnapshotSet = core.Message{}, false
		m.pendingMu.Unlock()
		m.refusalHandovers.Push(streamview.PendingHandover{
			Generation: generation, SessionID: streamSessionID, Change: change, Message: msg,
		})
		return nil
	}
}

func (m *Model) applyPendingRefusalHandoversToUI(generation uint64) tea.Cmd {
	var cmds []tea.Cmd
	for _, pending := range m.refusalHandovers.TakeAll(generation) {
		if pending.SessionID != "" && (m.sess == nil || m.sess.ID != pending.SessionID) {
			continue
		}
		if cmd := m.applyRefusalHandoverState(pending.Change, pending.Message); cmd != nil {
			cmds = append(cmds, cmd)
		}
	}
	return tea.Batch(cmds...)
}

func (m *Model) handleRefusalModelSwitch(msg streamEventMsg, ev ui.StreamEvent, state *streamCommandBuffer) {
	if ev.ModelSwap == nil || ev.ModelSwap.Refusal == nil {
		return
	}
	var change engine.RuntimeSwitch
	var persistedMsg *session.Message
	if pending, ok := m.refusalHandovers.TakeNext(msg.generation); ok && (pending.SessionID == "" || (m.sess != nil && m.sess.ID == pending.SessionID)) {
		change, persistedMsg = pending.Change, pending.Message
	}
	if change.Refusal == nil {
		var target core.Provider
		if eng := m.inspectorEngine(m.SessionID()); eng != nil && eng.Provider() != m.provider {
			target = eng.Provider()
		}
		change = streamview.RuntimeSwitchFromMarker(*ev.ModelSwap, target)
	}
	if cmd := m.applyRefusalHandoverState(change, persistedMsg); cmd != nil {
		state.cmds = append(state.cmds, cmd)
	}
	m.setRetryStatus("")
	m.phase = "Thinking"
	if !m.refusalMarkerAlreadyInHistory(msg.mainRunSeq, ev.ModelSwap.BoundaryID) && m.tracker != nil {
		if m.smoothBuffer != nil {
			m.flushBufferedStreamText()
			m.smoothTickPending = false
		}
		m.tracker.MarkCurrentTextComplete(m.renderMarkdown)
		m.tracker.AddPreRenderedTextSegment(render.RenderModelSwapMarker(*ev.ModelSwap, m.styles.Theme()))
		if m.scrollOffset == 0 {
			if flushCmd := m.maybeFlushToScrollback(); flushCmd != nil {
				state.flushCmds = append(state.flushCmds, flushCmd)
			}
		}
	}
	m.appendTerminalTitleCmd(&state.cmds)
	m.bumpContentVersion()
}

func (m *Model) refusalMarkerAlreadyInHistory(mainRunSeq uint64, boundaryID string) bool {
	if mainRunSeq == 0 || mainRunSeq > m.mainRunSeededSeq {
		return false
	}
	m.messagesMu.Lock()
	defer m.messagesMu.Unlock()
	return streamview.HasRefusalMarker(m.messages, boundaryID)
}

func (m *Model) applyRefusalHandoverState(change engine.RuntimeSwitch, msg *session.Message) tea.Cmd {
	if change.Refusal == nil {
		return nil
	}
	oldProvider := cmp.Or(strings.TrimSpace(m.providerKey), strings.TrimSpace(m.providerName))
	m.clearPendingStreamModelSwitch()
	m.pendingModelSwitch = nil
	m.closeSideLane()
	if change.TargetProvider != nil {
		m.provider = change.TargetProvider
		m.providerName = cmp.Or(strings.TrimSpace(change.TargetProvider.Name()), strings.TrimSpace(change.Provider))
	} else if p := strings.TrimSpace(change.Provider); p != "" {
		m.providerName = p
	}
	if p := strings.TrimSpace(change.Provider); p != "" {
		m.providerKey = p
	}
	if model := strings.TrimSpace(change.Model); model != "" {
		m.modelName = model
	}
	session.ApplyRefusalHandover(m.sess, change)
	m.invalidateModelMentionCatalog()
	m.contextSessionID = ""
	if !strings.EqualFold(oldProvider, m.providerKey) {
		m.modelMetadata, m.fastMetadataLoaded, m.fastMetadataLoading, m.fastMetadataStale = nil, false, false, false
	}
	m.speedOverride, m.pendingSpeedToggle = serviceTierOverride{}, ""
	if m.subagentTracker != nil {
		m.subagentTracker.SetMainProviderModel(m.providerKey, m.modelName)
	}
	if m.modelSwitchHook != nil {
		m.modelSwitchHook(m.providerKey, m.modelName)
	}
	if m.stats != nil {
		m.stats.SetModel(cmp.Or(m.statsPricingModel(), m.modelName))
	}
	if m.engine != nil && m.provider != nil {
		if m.engine.Provider() == m.provider {
			scratchwire.Bind(m.config, m.store, m.SessionID(), m.provider, m.engine, m.toolMgr)
		} else if change.TargetProvider != nil {
			m.refusalHandoverSyncNeeded = true
		}
	}
	if m.store == nil && m.sess != nil {
		m.streamRefusalMarkers = streamview.AppendUniqueRefusalMarker(m.streamRefusalMarkers, m.sess.ID, change, oldProvider, msg)
	}
	m.bumpContentVersion()
	if m.canLoadModelMetadata() && (!m.fastMetadataLoaded || m.fastMetadataStale) {
		return m.loadModelMetadataCmd()
	}
	return nil
}

func (m *Model) flushStreamRefusalMarkersToMessages() {
	if len(m.streamRefusalMarkers) == 0 {
		return
	}
	m.messagesMu.Lock()
	m.messages = streamview.AppendSequencedMessages(m.messages, m.streamRefusalMarkers)
	m.messagesMu.Unlock()
	m.streamRefusalMarkers = nil
	m.invalidateHistoryCache()
}

func (m *Model) finalizeStreamRefusalMarkers() {
	if m.store == nil {
		m.flushStreamRefusalMarkersToMessages()
		return
	}
	m.streamRefusalMarkers = nil
}

func (m *Model) cleanupReplacedProvider(oldProvider, newProvider core.Provider) {
	if m.mainRunManager == nil || !m.mainRunManager.HasActive(m.SessionID()) {
		refusalhandover.CleanupProvider(oldProvider, newProvider)
	}
}

func (m *Model) syncEngineAfterRefusalHandover() {
	if !m.refusalHandoverSyncNeeded || m.engine == nil || m.provider == nil || (m.mainRunManager != nil && m.mainRunManager.HasActive(m.SessionID())) {
		return
	}
	m.refusalHandoverSyncNeeded = false
	if m.engine.Provider() == m.provider {
		return
	}
	oldProvider := m.engine.Provider()
	m.replaceEngine(engine.NewEngine(m.provider, m.engine.Tools()))
	refusalhandover.CleanupProvider(oldProvider, m.provider)
}
