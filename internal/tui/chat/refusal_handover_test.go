package chat

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	render "github.com/term-llm/term-llm/internal/render/chat"
	runpkg "github.com/term-llm/term-llm/internal/run"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
	"github.com/term-llm/term-llm/internal/tui/chat/streamview"
	"github.com/term-llm/term-llm/internal/ui"
)

type refusalTestProvider struct {
	name         string
	key          string
	caps         core.Capabilities
	mu           sync.Mutex
	turns        []func(ctx context.Context, req core.Request) (core.Stream, error)
	reqs         []core.Request
	turnCleanups atomic.Int32
	mcpCleanups  atomic.Int32
}

func (p *refusalTestProvider) Name() string                    { return p.name }
func (p *refusalTestProvider) Credential() string              { return "test" }
func (p *refusalTestProvider) Capabilities() core.Capabilities { return p.caps }
func (p *refusalTestProvider) ConfiguredProviderKey() string   { return p.key }
func (p *refusalTestProvider) CleanupTurn()                    { p.turnCleanups.Add(1) }
func (p *refusalTestProvider) CleanupMCP()                     { p.mcpCleanups.Add(1) }

func (p *refusalTestProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	idx := len(p.reqs) - 1
	var fn func(context.Context, core.Request) (core.Stream, error)
	if idx < len(p.turns) {
		fn = p.turns[idx]
	}
	p.mu.Unlock()
	if fn == nil {
		return nil, errors.New("unexpected extra provider turn")
	}
	return fn(ctx, req)
}

func (p *refusalTestProvider) requests() []core.Request {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]core.Request(nil), p.reqs...)
}

type scriptedEventStream struct {
	events []core.Event
	idx    int
}

func (s *scriptedEventStream) Recv() (core.Event, error) {
	if s.idx >= len(s.events) {
		return core.Event{}, io.EOF
	}
	ev := s.events[s.idx]
	s.idx++
	return ev, nil
}
func (s *scriptedEventStream) Close() error { return nil }

type countingReadTool struct {
	calls atomic.Int32
}

func (t *countingReadTool) Spec() core.ToolSpec {
	return core.ToolSpec{Name: "read_note", Description: "read test note", Schema: map[string]any{"type": "object"}}
}
func (t *countingReadTool) Preview(json.RawMessage) string { return "note" }
func (t *countingReadTool) Execute(context.Context, json.RawMessage) (core.ToolOutput, error) {
	t.calls.Add(1)
	return core.TextOutput("note-secret-payload"), nil
}

func newRefusalHandoverModel(cfg *config.Config, provider core.Provider, eng *engine.Engine, providerKey, modelName string, store session.Store, sess *session.Session, altScreen bool) *Model {
	m := New(cfg, provider, eng, providerKey, modelName, nil, 20, false, false, false, nil, "", "", false, "", store, sess, altScreen, nil, false, false, "", "", false)
	m.width, m.height = 120, 30
	m.smoothBuffer = nil
	return m
}

func driveLocalStream(t *testing.T, m *Model, cmd tea.Cmd, onSwitch func(*Model, ui.StreamEvent)) *Model {
	t.Helper()
	queue := []tea.Cmd{cmd}
	deadline := time.Now().Add(5 * time.Second)
	for len(queue) > 0 && time.Now().Before(deadline) {
		next := queue[0]
		queue = queue[1:]
		if next == nil {
			continue
		}
		msg := next()
		if msg == nil {
			continue
		}
		if batch, ok := msg.(tea.BatchMsg); ok {
			queue = append(batch, queue...)
			continue
		}
		if ev, ok := msg.(streamEventMsg); ok {
			updated, follow := m.Update(ev)
			m = updated.(*Model)
			if ev.event.Type == ui.StreamEventModelSwitch && onSwitch != nil {
				onSwitch(m, ev.event)
			}
			if follow != nil {
				queue = append(queue, follow)
			}
			if ev.event.Type == ui.StreamEventDone || ev.event.Type == ui.StreamEventError {
				break
			}
			continue
		}
		if _, ok := msg.(mainRunStartedMsg); ok {
			updated, follow := m.Update(msg)
			m = updated.(*Model)
			if follow != nil {
				queue = append(queue, follow)
			}
		}
	}
	if m.streaming {
		t.Fatal("stream did not reach terminal event before deadline")
	}
	return m
}

func TestReplaceEnginePreservesRefusalHandover(t *testing.T) {
	old := engine.NewEngine(mockprovider.NewMockProvider("old"), nil)
	called := false
	old.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		called = true
		return nil, nil
	})
	m := &Model{engine: old}
	m.replaceEngine(engine.NewEngine(mockprovider.NewMockProvider("new"), nil))
	fn := m.engine.RefusalHandover()
	if fn == nil {
		t.Fatal("replaceEngine dropped RefusalHandover")
	}
	_, _ = fn(context.Background(), "p", "m", &core.RefusalError{})
	if !called {
		t.Fatal("copied RefusalHandover was not the installed callback")
	}
}

func TestRefusalHandoverLocalEndToEndNextTurnAndResume(t *testing.T) {
	store := sessiontest.Open(t, filepath.Join(t.TempDir(), "sessions.db"))
	ctx := t.Context()

	noteTool := &countingReadTool{}
	reg := engine.NewToolRegistry()
	must.NoErr(t, reg.Register(noteTool))

	src := &refusalTestProvider{
		name: "OpenAI",
		key:  "openai",
		caps: core.Capabilities{ToolCalls: true},
		turns: []func(context.Context, core.Request) (core.Stream, error){
			func(context.Context, core.Request) (core.Stream, error) {
				return &scriptedEventStream{events: []core.Event{
					{Type: core.EventToolCall, Tool: &core.ToolCall{ID: "call-1", Name: "read_note", Arguments: json.RawMessage(`{}`)}},
					{Type: core.EventUsage, Use: &core.Usage{InputTokens: 100, OutputTokens: 20}},
					{Type: core.EventDone},
				}}, nil
			},
			func(context.Context, core.Request) (core.Stream, error) {
				return &scriptedEventStream{events: []core.Event{
					{Type: core.EventTextDelta, Text: "partial refused draft"},
					{Type: core.EventError, Err: &core.RefusalError{Provider: "openai", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "blocked by cyber policy"}},
				}}, nil
			},
		},
	}
	dst := &refusalTestProvider{
		name: "Anthropic",
		key:  "anthropic",
		caps: core.Capabilities{ToolCalls: true},
		turns: []func(context.Context, core.Request) (core.Stream, error){
			func(context.Context, core.Request) (core.Stream, error) {
				return &scriptedEventStream{events: []core.Event{
					{Type: core.EventTextDelta, Text: "resolved on target"},
					{Type: core.EventUsage, Use: &core.Usage{InputTokens: 250, OutputTokens: 60}},
					{Type: core.EventDone},
				}}, nil
			},
			func(context.Context, core.Request) (core.Stream, error) {
				return &scriptedEventStream{events: []core.Event{
					{Type: core.EventTextDelta, Text: "second turn answer"},
					{Type: core.EventUsage, Use: &core.Usage{InputTokens: 300, OutputTokens: 40}},
					{Type: core.EventDone},
				}}, nil
			},
		},
	}

	eng := engine.NewEngine(src, reg)
	eng.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
	})

	sess := &session.Session{
		ID: "refusal-local-e2e", Provider: "OpenAI", ProviderKey: "openai", Model: "gpt-6.3-astra",
		ReasoningMode: "pro", Mode: session.ModeChat, Origin: session.OriginTUI, CreatedAt: time.Now(), UpdatedAt: time.Now(),
	}
	must.NoErr(t, store.Create(ctx, sess))

	cfg := &config.Config{
		DefaultProvider: "openai",
		Chat:            config.ChatConfig{TerminalTitle: string(TerminalTitleOff)},
		Providers: map[string]config.ProviderConfig{
			"openai":    {Model: "gpt-6.3-astra"},
			"anthropic": {Model: "claude-sonnet-4-6"},
		},
	}
	m := newRefusalHandoverModel(cfg, src, eng, "openai", "gpt-6.3-astra", store, sess, true)

	var hookProvider, hookModel string
	m.SetModelSwitchHook(func(p, mod string) { hookProvider, hookModel = p, mod })

	var sawLiveSwitch bool
	var liveMarkerCount int
	_, startCmd := m.sendUserTurn("audit this binary", userTurnIntent{})
	// Simulate user queuing an effort change mid-stream before the refusal occurs.
	m.pendingStreamModelSwitch = &pendingStreamModelSwitch{provider: "openai", model: "gpt-6.3-astra-high"}
	m = driveLocalStream(t, m, startCmd, func(cur *Model, ev ui.StreamEvent) {
		sawLiveSwitch = true
		if cur.provider != dst || cur.providerKey != "anthropic" || cur.modelName != "claude-sonnet-4-6" {
			t.Fatalf("mid-stream model not switched: provider=%v key=%q model=%q", cur.provider, cur.providerKey, cur.modelName)
		}
		if cur.pendingStreamModelSwitch != nil {
			t.Fatalf("queued old-provider effort switch survived refusal handover: %+v", cur.pendingStreamModelSwitch)
		}
		if hookProvider != "anthropic" || hookModel != "claude-sonnet-4-6" {
			t.Fatalf("modelSwitchHook = (%q, %q), want (anthropic, claude-sonnet-4-6)", hookProvider, hookModel)
		}
		if status := ui.StripANSI(cur.renderStatusLine()); !strings.Contains(status, "sonnet-4-6") || strings.Contains(status, "pro") {
			t.Fatalf("status line did not switch immediately: %q", status)
		}
		if statsModal := cur.renderStatsModal(); !strings.Contains(statsModal, "anthropic:claude-sonnet-4-6") {
			t.Fatalf("stats modal did not show target model: %q", statsModal)
		}
		_ = cur.openModelPicker()
		if cur.dialog.Selected() != nil && strings.Contains(cur.dialog.Selected().ID, "openai") {
			t.Fatalf("model picker still pointed at old provider: %+v", cur.dialog.Selected())
		}
		cur.dialog.Close()
		renderedLive := ui.StripANSI(cur.renderCompletedSegments(cur.tracker.CompletedSegments()))
		liveMarkerCount = strings.Count(renderedLive, "refused this request (cyber)")
	})

	if !sawLiveSwitch || liveMarkerCount != 1 {
		t.Fatalf("live switch=%v markerCount=%d, want true/1", sawLiveSwitch, liveMarkerCount)
	}
	if noteTool.calls.Load() != 1 {
		t.Fatalf("tool calls = %d, want 1", noteTool.calls.Load())
	}
	if src.mcpCleanups.Load() != 1 {
		t.Fatalf("old provider CleanupMCP = %d, want 1", src.mcpCleanups.Load())
	}

	// Verify alt-screen view renders marker ONCE (no duplicate between history and completedStream)
	// and matches reloaded history identically.
	combined := ui.StripANSI(m.renderHistory() + m.viewCache.completedStream)
	if count := strings.Count(combined, "refused this request (cyber)"); count != 1 {
		t.Fatalf("combined alt-screen marker count = %d, want 1\n%s", count, combined)
	}
	if strings.Contains(combined, "partial refused draft") {
		t.Fatalf("discarded partial text leaked into view:\n%s", combined)
	}
	if !strings.Contains(combined, "resolved on target") {
		t.Fatalf("missing target reply:\n%s", combined)
	}

	m.viewCache.completedStream = ""
	reloaded := ui.StripANSI(m.renderHistory())
	if count := strings.Count(reloaded, "refused this request (cyber)"); count != 1 {
		t.Fatalf("reloaded history marker count = %d, want 1\n%s", count, reloaded)
	}

	// Verify durable SQLite state: single marker row before target reply, updated session, split usage.
	savedSess, err := store.Get(ctx, sess.ID)
	must.NoErr(t, err)
	if savedSess.ProviderKey != "anthropic" || savedSess.Model != "claude-sonnet-4-6" || savedSess.ReasoningMode != "" {
		t.Fatalf("saved session = %+v", savedSess)
	}
	storedMsgs, err := store.GetMessages(ctx, sess.ID, 0, 0)
	must.NoErr(t, err)
	markerIdx, replyIdx, markerCount := -1, -1, 0
	for i, msg := range storedMsgs {
		if marker, ok := core.ParseModelSwapMarker(msg.ToLLMMessage()); ok && marker.Refusal != nil {
			markerCount++
			markerIdx = i
		}
		if msg.Role == core.RoleAssistant && strings.Contains(msg.TextContent, "resolved on target") {
			replyIdx = i
		}
	}
	if markerCount != 1 || markerIdx < 0 || replyIdx <= markerIdx {
		t.Fatalf("stored markerCount=%d markerIdx=%d replyIdx=%d", markerCount, markerIdx, replyIdx)
	}
	usageRows, err := store.ListModelUsage(ctx, sess.ID)
	must.NoErr(t, err)
	byModel := map[string]session.ModelUsage{}
	for _, row := range usageRows {
		byModel[row.Model] = row
	}
	if byModel["gpt-6.3-astra"].InputTokens != 100 || byModel["claude-sonnet-4-6"].InputTokens != 250 {
		t.Fatalf("durable model usage not split by model: %+v", usageRows)
	}
	// Live SessionStats usage calls must also be split between old and target models.
	calls, _ := m.stats.UsageCalls()
	statsByModel := map[string]int{}
	for _, c := range calls {
		statsByModel[c.Model] += c.InputTokens
	}
	if statsByModel["gpt-6.3-astra"] != 100 || statsByModel["claude-sonnet-4-6"] != 250 {
		t.Fatalf("live stats usage not split by model: %+v (calls=%+v)", statsByModel, calls)
	}

	// Next turn must go directly to the target provider, never the old source provider.
	_, turn2Cmd := m.sendUserTurn("follow up", userTurnIntent{})
	m = driveLocalStream(t, m, turn2Cmd, nil)
	if got := len(src.requests()); got != 2 {
		t.Fatalf("source provider hit again on turn 2: requests=%d, want 2", got)
	}
	if dstReqs := dst.requests(); len(dstReqs) != 2 || dstReqs[1].Model != "claude-sonnet-4-6" {
		t.Fatalf("target provider turn 2 requests = %+v", dstReqs)
	}

	// Cold resume loads target model and renders the persisted refusal marker identically.
	resumedSess, err := store.Get(ctx, sess.ID)
	must.NoErr(t, err)
	resumed := newRefusalHandoverModel(cfg, dst, engine.NewEngine(dst, reg), resumedSess.ProviderKey, resumedSess.Model, store, resumedSess, true)
	resumedView := ui.StripANSI(resumed.renderHistory())
	if count := strings.Count(resumedView, "refused this request (cyber)"); count != 1 {
		t.Fatalf("resumed history marker count = %d, want 1\n%s", count, resumedView)
	}
	if resumed.providerKey != "anthropic" || resumed.modelName != "claude-sonnet-4-6" {
		t.Fatalf("resumed identity = %s:%s", resumed.providerKey, resumed.modelName)
	}
}

type refusalHandoverTestRunner struct {
	mu                sync.Mutex
	seenOnSwitch      bool
	seenDisabledStore bool
	run               func(ctx context.Context, req runpkg.Request, sink runpkg.EventSink) (runpkg.Result, error)
}

func (r *refusalHandoverTestRunner) Run(ctx context.Context, req runpkg.Request, sink runpkg.EventSink) (runpkg.Result, error) {
	r.mu.Lock()
	r.seenOnSwitch = req.OnRuntimeSwitch != nil
	r.seenDisabledStore = req.DisableRuntimePersistence
	fn := r.run
	r.mu.Unlock()
	return fn(ctx, req, sink)
}

func TestRefusalHandoverHostedRunnerAndReattach(t *testing.T) {
	store := sessiontest.Open(t, filepath.Join(t.TempDir(), "sessions.db"))
	ctx := t.Context()

	src := &refusalTestProvider{name: "OpenAI", key: "openai"}
	dst := &refusalTestProvider{name: "Anthropic", key: "anthropic"}
	eng := engine.NewEngine(src, nil)
	sess := &session.Session{
		ID: "refusal-hosted", Provider: "OpenAI", ProviderKey: "openai", Model: "gpt-6.3-astra",
		Mode: session.ModeChat, Origin: session.OriginTUI, CreatedAt: time.Now(), UpdatedAt: time.Now(),
	}
	must.NoErr(t, store.Create(ctx, sess))

	cfg := &config.Config{DefaultProvider: "openai", Chat: config.ChatConfig{TerminalTitle: string(TerminalTitleOff)}}
	m := newRefusalHandoverModel(cfg, src, eng, "openai", "gpt-6.3-astra", store, sess, true)

	manager := NewMainRunManager(ctx)
	t.Cleanup(func() { manager.Close(time.Second) })
	m.SetMainRunManager(manager)

	var nonRefusalSwitchErr error
	runner := &refusalHandoverTestRunner{
		run: func(runCtx context.Context, req runpkg.Request, sink runpkg.EventSink) (runpkg.Result, error) {
			// Ordinary non-refusal switch must NOT call PersistRefusalHandover.
			nonRefusalSwitchErr = req.OnRuntimeSwitch(runCtx, engine.RuntimeSwitch{
				PreviousModel: "gpt-6.3-astra", Model: "gpt-6.3-astra-high", BoundaryID: "b0",
			})
			refusal := &core.RefusalError{Provider: "openai", Type: core.RefusalTypePolicy, Code: "invalid_prompt", Explanation: "flagged as policy violation"}
			change := engine.RuntimeSwitch{
				TargetProvider:   dst,
				PreviousProvider: "openai", PreviousModel: "gpt-6.3-astra",
				Provider: "anthropic", Model: "claude-sonnet-4-6",
				BoundaryID: "hosted:model-switch:1", Refusal: refusal,
			}
			if err := req.OnRuntimeSwitch(runCtx, change); err != nil {
				return runpkg.Result{}, err
			}
			sink.Event(core.Event{
				Type: core.EventModelSwitch, Text: "claude-sonnet-4-6", Model: "claude-sonnet-4-6",
				Provider: "anthropic", PreviousProvider: "openai", PreviousModel: "gpt-6.3-astra",
				ModelSwitchBoundaryID: change.BoundaryID, Refusal: refusal,
			})
			sink.Event(core.Event{Type: core.EventTextDelta, Text: "hosted target reply"})
			if req.OnTurnCompleted != nil {
				_ = req.OnTurnCompleted(runCtx, 0, []core.Message{core.AssistantText("hosted target reply")}, core.TurnMetrics{InputTokens: 77, OutputTokens: 11})
			}
			sink.Event(core.Event{Type: core.EventDone})
			return runpkg.Result{}, nil
		},
	}
	m.SetRunner(runner)

	_, startCmd := m.sendUserTurn("hosted turn", userTurnIntent{})
	m = driveLocalStream(t, m, startCmd, nil)

	must.NoErr(t, nonRefusalSwitchErr)
	if !runner.seenOnSwitch || !runner.seenDisabledStore {
		t.Fatalf("runner flags: onSwitch=%v disabledStore=%v", runner.seenOnSwitch, runner.seenDisabledStore)
	}
	if m.provider != dst || m.providerKey != "anthropic" || m.modelName != "claude-sonnet-4-6" {
		t.Fatalf("hosted model state = (%v, %q, %q)", m.provider, m.providerKey, m.modelName)
	}
	msgs, err := store.GetMessages(ctx, sess.ID, 0, 0)
	must.NoErr(t, err)
	refusalMarkers := 0
	for _, row := range msgs {
		if marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok && marker.Refusal != nil {
			refusalMarkers++
		}
	}
	if refusalMarkers != 1 {
		t.Fatalf("persisted refusal markers = %d, want 1", refusalMarkers)
	}
	combined := ui.StripANSI(m.renderHistory() + m.viewCache.completedStream)
	if count := strings.Count(combined, "refused this request (policy)"); count != 1 {
		t.Fatalf("hosted combined view marker count = %d, want 1\n%s", count, combined)
	}

	// Reattach dedup: a freshly attached model whose messages already contain the
	// marker and whose mainRunSeq <= mainRunSeededSeq must NOT duplicate it, and
	// must sync its stale engine to the target provider when the run finishes.
	reattachedOld := &refusalTestProvider{name: "OpenAI", key: "openai"}
	reattachedEng := engine.NewEngine(reattachedOld, nil)
	reattached := newRefusalHandoverModel(cfg, reattachedOld, reattachedEng, "openai", "gpt-6.3-astra", store, &session.Session{ID: sess.ID, ProviderKey: "openai", Model: "gpt-6.3-astra"}, true)
	reattached.messages = msgs
	reattached.streaming = true
	reattached.mainRunSeededSeq = 5

	marker := core.ModelSwapMarker{
		FromProvider: "openai", FromModel: "gpt-6.3-astra",
		ToProvider: "anthropic", ToModel: "claude-sonnet-4-6",
		Strategy: "refusal", Status: core.ModelSwapSucceeded,
		BoundaryID: "hosted:model-switch:1",
		Refusal:    &core.RefusalDetails{Type: core.RefusalTypePolicy, Code: "invalid_prompt", Message: "flagged as policy violation"},
	}
	// Simulate active run engine already holding dst.
	runEngine := engine.NewEngine(dst, nil)
	reattached.refusalHandovers.Push(streamview.PendingHandover{
		Generation: reattached.streamGeneration, SessionID: sess.ID,
		Change: engine.RuntimeSwitch{TargetProvider: dst, Provider: "anthropic", Model: "claude-sonnet-4-6", BoundaryID: marker.BoundaryID, Refusal: &core.RefusalError{Type: core.RefusalTypePolicy}},
	})
	_ = runEngine
	ev := ui.ModelSwitchEvent("claude-sonnet-4-6", "")
	ev.ModelSwap = &marker
	updated, _ := reattached.Update(streamEventMsg{event: ev, generation: reattached.streamGeneration, mainRunSeq: 3})
	reattached = updated.(*Model)
	if len(reattached.tracker.Segments) != 0 {
		t.Fatalf("seeded reattach duplicated marker into tracker: %+v", reattached.tracker.Segments)
	}
	if !reattached.refusalHandoverSyncNeeded {
		t.Fatal("expected refusalHandoverSyncNeeded for mismatched reattached engine")
	}
	updated, _ = reattached.Update(streamEventMsg{event: ui.DoneEvent(0), generation: reattached.streamGeneration})
	reattached = updated.(*Model)
	if reattached.engine.Provider() != dst {
		t.Fatalf("reattached engine provider not synced to target: %v", reattached.engine.Provider())
	}
	if reattachedOld.mcpCleanups.Load() != 1 {
		t.Fatalf("replaced reattached old provider CleanupMCP = %d, want 1", reattachedOld.mcpCleanups.Load())
	}
}

func TestRefusalHandoverTargetAlsoRefusesReloadAndStoreless(t *testing.T) {
	t.Run("target also refuses stays on target with single marker", func(t *testing.T) {
		store := sessiontest.Open(t, filepath.Join(t.TempDir(), "sessions.db"))
		ctx := t.Context()
		src := &refusalTestProvider{
			name: "OpenAI", key: "openai",
			turns: []func(context.Context, core.Request) (core.Stream, error){
				func(context.Context, core.Request) (core.Stream, error) {
					return &scriptedEventStream{events: []core.Event{
						{Type: core.EventError, Err: &core.RefusalError{Provider: "openai", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "first block"}},
					}}, nil
				},
			},
		}
		dst := &refusalTestProvider{
			name: "Anthropic", key: "anthropic",
			turns: []func(context.Context, core.Request) (core.Stream, error){
				func(context.Context, core.Request) (core.Stream, error) {
					return &scriptedEventStream{events: []core.Event{
						{Type: core.EventError, Err: &core.RefusalError{Provider: "anthropic", Type: core.RefusalTypeCyber, Code: "refusal", Explanation: "target also refused"}},
					}}, nil
				},
			},
		}
		eng := engine.NewEngine(src, nil)
		eng.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
			return &engine.RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "claude-sonnet-4-6"}, nil
		})
		sess := &session.Session{ID: "double-refusal", Provider: "OpenAI", ProviderKey: "openai", Model: "gpt-6.3-astra", Mode: session.ModeChat, CreatedAt: time.Now(), UpdatedAt: time.Now()}
		must.NoErr(t, store.Create(ctx, sess))
		cfg := &config.Config{DefaultProvider: "openai", Chat: config.ChatConfig{TerminalTitle: string(TerminalTitleOff)}}
		m := newRefusalHandoverModel(cfg, src, eng, "openai", "gpt-6.3-astra", store, sess, true)

		_, cmd := m.sendUserTurn("trigger double refusal", userTurnIntent{})
		m.pendingStreamModelSwitch = &pendingStreamModelSwitch{provider: "openai", model: "gpt-6.3-astra-high"}
		m = driveLocalStream(t, m, cmd, nil)

		if m.provider != dst || m.providerKey != "anthropic" || m.modelName != "claude-sonnet-4-6" {
			t.Fatalf("session did not stay on target after second refusal: %v %s:%s", m.provider, m.providerKey, m.modelName)
		}
		saved, err := store.Get(ctx, sess.ID)
		must.NoErr(t, err)
		if saved.ProviderKey != "anthropic" || saved.Model != "claude-sonnet-4-6" {
			t.Fatalf("SQLite session reverted after target refusal: %+v", saved)
		}
		combined := ui.StripANSI(m.renderHistory() + m.viewCache.completedStream)
		if count := strings.Count(combined, "refused this request (cyber)"); count != 1 {
			t.Fatalf("double-refusal marker count = %d, want 1\n%s", count, combined)
		}
	})

	t.Run("storeless session renders live and post-done without duplicates", func(t *testing.T) {
		m := newTestChatModel(true)
		m.store = nil
		m.width, m.height = 120, 30
		m.smoothBuffer = nil
		m.streaming = true
		m.messages = []session.Message{*session.NewMessage(m.sess.ID, core.UserText("hi"), 0)}

		marker := core.ModelSwapMarker{
			FromProvider: "openai", FromModel: "gpt-6.3-astra",
			ToProvider: "anthropic", ToModel: "claude-sonnet-4-6",
			Strategy: "refusal", Status: core.ModelSwapSucceeded,
			BoundaryID: "mem:1",
			Refusal:    &core.RefusalDetails{Type: core.RefusalTypeCyber, Code: "cyber_policy", Message: "flagged"},
		}
		ev := ui.ModelSwitchEvent("claude-sonnet-4-6", "")
		ev.ModelSwap = &marker
		updated, _ := m.Update(streamEventMsg{event: ev, generation: m.streamGeneration})
		m = updated.(*Model)
		if len(m.messages) != 1 {
			t.Fatalf("storeless handover mutated history mid-stream (would duplicate on resize): %d", len(m.messages))
		}
		updated, _ = m.Update(streamEventMsg{event: ui.TextEvent("storeless answer"), generation: m.streamGeneration})
		m = updated.(*Model)
		updated, _ = m.Update(streamEventMsg{event: ui.DoneEvent(0), generation: m.streamGeneration})
		m = updated.(*Model)

		combined := ui.StripANSI(m.renderHistory() + m.viewCache.completedStream)
		if count := strings.Count(combined, "refused this request (cyber)"); count != 1 {
			t.Fatalf("storeless combined marker count = %d, want 1\n%s", count, combined)
		}
		m.viewCache.completedStream = ""
		afterClear := ui.StripANSI(m.renderHistory())
		if count := strings.Count(afterClear, "refused this request (cyber)"); count != 1 {
			t.Fatalf("storeless history marker count = %d, want 1\n%s", count, afterClear)
		}
		wantRendered := render.RenderModelSwapMarker(marker, m.styles.Theme())
		if !strings.Contains(afterClear, ui.StripANSI(wantRendered)) {
			t.Fatalf("storeless history missing formatted marker:\n%s", afterClear)
		}
	})

	t.Run("suspendForReload drains pending refusal handover before snapshot", func(t *testing.T) {
		m := newTestChatModel(true)
		m.store = nil
		m.EnableProcessReload()
		dst := &refusalTestProvider{name: "Anthropic", key: "anthropic"}
		m.streamGeneration = 4
		m.refusalHandovers.Push(streamview.PendingHandover{
			Generation: 4, SessionID: m.SessionID(),
			Change: engine.RuntimeSwitch{
				TargetProvider: dst, Provider: "anthropic", Model: "claude-sonnet-4-6",
				Refusal: &core.RefusalError{Type: core.RefusalTypeCyber},
			},
		})
		m.suspendForReload(&core.Continuation{Turn: 1, Request: core.Request{Messages: []core.Message{core.UserText("hi")}}})
		reply := make(chan ReloadInspection, 1)
		m.inspectReload(ReloadInspectMsg{Context: context.Background(), Reply: reply})
		inspected := <-reply
		must.NoErr(t, inspected.Err)
		if inspected.State.Provider != "anthropic" || inspected.State.Model != "claude-sonnet-4-6" {
			t.Fatalf("reload snapshot did not reflect handover target: %+v", inspected.State)
		}
	})

	t.Run("inline mode prints refusal marker once without duplicates", func(t *testing.T) {
		m := newTestChatModel(false)
		m.store = nil
		m.width, m.height = 120, 30
		m.smoothBuffer = nil
		m.streaming = true

		marker := core.ModelSwapMarker{
			FromProvider: "openai", FromModel: "gpt-6.3-astra",
			ToProvider: "anthropic", ToModel: "claude-sonnet-4-6",
			Strategy: "refusal", Status: core.ModelSwapSucceeded,
			BoundaryID: "inline:1",
			Refusal:    &core.RefusalDetails{Type: core.RefusalTypeCyber, Code: "cyber_policy", Message: "flagged"},
		}
		ev := ui.ModelSwitchEvent("claude-sonnet-4-6", "")
		ev.ModelSwap = &marker
		updated, _ := m.Update(streamEventMsg{event: ev, generation: m.streamGeneration})
		m = updated.(*Model)
		updated, _ = m.Update(streamEventMsg{event: ui.TextEvent("inline reply"), generation: m.streamGeneration})
		m = updated.(*Model)

		// Capture remaining unflushed output right before Done resets the inline tracker.
		rendered := ui.StripANSI(m.tracker.FlushAllRemaining(m.width, 0, m.renderMd).ToPrint)
		if count := strings.Count(rendered, "refused this request (cyber)"); count != 1 {
			t.Fatalf("inline marker count = %d, want 1\n%s", count, rendered)
		}
		if !strings.Contains(rendered, "inline reply") {
			t.Fatalf("inline reply missing:\n%s", rendered)
		}
	})

	t.Run("clearStreamCallbacks preserves borrowed runner engine callback and clears local", func(t *testing.T) {
		runRefusal := func(eng *engine.Engine) {
			stream, err := eng.Stream(context.Background(), core.Request{Model: "m1", Messages: []core.Message{core.UserText("go")}})
			must.NoErr(t, err)
			defer stream.Close()
			for {
				if _, err := stream.Recv(); err == io.EOF {
					break
				}
			}
		}
		makeEngine := func() (*engine.Engine, *atomic.Int32) {
			src := &refusalTestProvider{name: "OpenAI", key: "openai", turns: []func(context.Context, core.Request) (core.Stream, error){
				func(context.Context, core.Request) (core.Stream, error) {
					return &scriptedEventStream{events: []core.Event{{Type: core.EventError, Err: &core.RefusalError{Provider: "openai", Type: core.RefusalTypeCyber}}}}, nil
				},
			}}
			dst := &refusalTestProvider{name: "Anthropic", key: "anthropic", turns: []func(context.Context, core.Request) (core.Stream, error){
				func(context.Context, core.Request) (core.Stream, error) {
					return &scriptedEventStream{events: []core.Event{{Type: core.EventTextDelta, Text: "ok"}, {Type: core.EventDone}}}, nil
				},
			}}
			eng := engine.NewEngine(src, nil)
			eng.SetRefusalHandover(func(context.Context, string, string, *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
				return &engine.RefusalHandoverTarget{Provider: dst, ProviderKey: "anthropic", Model: "m2"}, nil
			})
			var calls atomic.Int32
			eng.SetRuntimeSwitchCallback(func(context.Context, engine.RuntimeSwitch) error {
				calls.Add(1)
				return nil
			})
			return eng, &calls
		}

		// With runner installed, clearStreamCallbacks must leave the borrowed engine's callback intact.
		hostedEng, hostedCalls := makeEngine()
		mHosted := newTestChatModel(false)
		mHosted.engine = hostedEng
		mHosted.SetRunner(&refusalHandoverTestRunner{})
		mHosted.clearStreamCallbacks()
		runRefusal(hostedEng)
		if hostedCalls.Load() != 1 {
			t.Fatalf("hosted clearStreamCallbacks clobbered borrowed callback: calls=%d, want 1", hostedCalls.Load())
		}

		// Without runner, clearStreamCallbacks must detach the local engine's callback.
		localEng, localCalls := makeEngine()
		mLocal := newTestChatModel(false)
		mLocal.engine = localEng
		mLocal.clearStreamCallbacks()
		runRefusal(localEng)
		if localCalls.Load() != 0 {
			t.Fatalf("local clearStreamCallbacks left runtime switch callback attached: calls=%d, want 0", localCalls.Load())
		}
	})
}
