package serve

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/restart"
	runpkg "github.com/term-llm/term-llm/internal/run"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

type telegramHandoverTestTool struct {
	calls atomic.Int32
}

func (*telegramHandoverTestTool) Spec() core.ToolSpec {
	return core.ToolSpec{Name: "lookup_fact", Schema: map[string]any{"type": "object"}}
}
func (*telegramHandoverTestTool) Preview(json.RawMessage) string { return "lookup" }
func (t *telegramHandoverTestTool) Execute(context.Context, json.RawMessage) (core.ToolOutput, error) {
	t.calls.Add(1)
	return core.TextOutput("fact-from-turn-0"), nil
}

type telegramToolThenRefuseProvider struct {
	key         string
	partialText string
	refusal     *core.RefusalError
	skipTool    bool
	mu          sync.Mutex
	calls       int
}

func (p *telegramToolThenRefuseProvider) Name() string                  { return p.key }
func (p *telegramToolThenRefuseProvider) Credential() string            { return "test" }
func (p *telegramToolThenRefuseProvider) ConfiguredProviderKey() string { return p.key }
func (p *telegramToolThenRefuseProvider) Capabilities() core.Capabilities {
	return core.Capabilities{ToolCalls: true}
}

func (p *telegramToolThenRefuseProvider) Stream(ctx context.Context, _ core.Request) (core.Stream, error) {
	p.mu.Lock()
	call := p.calls
	p.calls++
	p.mu.Unlock()
	if !p.skipTool && call == 0 {
		return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
			if err := send.Send(core.Event{
				Type:           core.EventProviderReplay,
				ProviderReplay: &core.ProviderReplayItem{Raw: json.RawMessage(`{"id":"rs_primary_0"}`)},
			}); err != nil {
				return err
			}
			if err := send.Send(core.Event{
				Type: core.EventToolCall,
				Tool: &core.ToolCall{ID: "call_0", Name: "lookup_fact", Arguments: json.RawMessage(`{}`)},
			}); err != nil {
				return err
			}
			if err := send.Send(core.Event{
				Type: core.EventUsage,
				Use:  &core.Usage{InputTokens: 29, OutputTokens: 13},
			}); err != nil {
				return err
			}
			return send.Send(core.Event{Type: core.EventDone})
		}), nil
	}
	return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
		if p.partialText != "" {
			if err := send.Send(core.Event{Type: core.EventTextDelta, Text: p.partialText}); err != nil {
				return err
			}
		}
		return p.refusal
	}), nil
}

// telegramRecordingRunner mimics appserve.cmdRunner's callback wiring: it
// overrides any direct engine RuntimeSwitchCallback with req.OnRuntimeSwitch
// and forwards stream events to sink.
type telegramRecordingRunner struct {
	mu       sync.Mutex
	requests []runpkg.Request
}

func (r *telegramRecordingRunner) Run(ctx context.Context, req runpkg.Request, sink runpkg.EventSink) (runpkg.Result, error) {
	r.mu.Lock()
	r.requests = append(r.requests, req)
	r.mu.Unlock()

	eng := req.Engine
	eng.SetRuntimeSwitchCallback(req.OnRuntimeSwitch)
	defer eng.SetRuntimeSwitchCallback(nil)
	eng.SetResponseCompletedCallback(req.OnResponseCompleted)
	defer eng.SetResponseCompletedCallback(nil)
	eng.SetTurnCompletedCallback(req.OnTurnCompleted)
	defer eng.SetTurnCompletedCallback(nil)
	eng.SetCompactionCallback(req.OnCompaction)
	defer eng.SetCompactionCallback(nil)

	llmReq := core.Request{
		Resume:         req.Continuation,
		Model:          req.Model,
		SessionID:      req.SessionID,
		CacheRoutingID: req.CacheRoutingID,
		Messages:       req.Messages,
		MaxTurns:       req.MaxTurns,
	}
	if eng.Tools() != nil {
		if specs := eng.Tools().AllSpecs(); len(specs) > 0 {
			llmReq.Tools = specs
			llmReq.ToolChoice = core.ToolChoice{Mode: core.ToolChoiceAuto}
		}
	}
	stream, err := eng.Stream(ctx, llmReq)
	if err != nil {
		return runpkg.Result{}, err
	}
	defer stream.Close()
	for {
		ev, err := stream.Recv()
		if err != nil {
			if errors.Is(err, context.Canceled) {
				return runpkg.Result{}, err
			}
			if err.Error() == "EOF" {
				return runpkg.Result{}, nil
			}
			return runpkg.Result{}, err
		}
		if ev.Type == core.EventError && ev.Err != nil {
			sink.Event(ev)
			return runpkg.Result{}, ev.Err
		}
		sink.Event(ev)
	}
}

func TestTelegramRefusalHandoverDirectPathPersistsOnceSplitsUsageAndStaysOnTarget(t *testing.T) {
	ctx := t.Context()
	store, err := session.NewSQLiteStore(session.Config{Path: filepath.Join(t.TempDir(), "telegram.db")})
	must.NoErr(t, err)
	defer store.Close()

	tool := &telegramHandoverTestTool{}
	registry := engine.NewToolRegistry()
	registry.Register(tool)

	src := &telegramToolThenRefuseProvider{
		key:         "primary",
		partialText: "partial refused draft ",
		refusal:     &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "cyber flagged"},
	}
	dst := mockprovider.NewMockProvider("fallback").
		WithCapabilities(core.Capabilities{ToolCalls: true}).
		AddTurn(mockprovider.MockTurn{
			Text:  "answer from fallback",
			Usage: core.Usage{InputTokens: 41, OutputTokens: 17},
		}).
		AddTurn(mockprovider.MockTurn{
			Text:  "second turn on fallback",
			Usage: core.Usage{InputTokens: 53, OutputTokens: 19},
		})

	eng := engine.NewEngine(src, registry)
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "fallback",
			Model:       "fallback-model",
		}, nil
	})

	mgr := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			NewSession: func(context.Context) (*SessionRuntime, error) {
				return &SessionRuntime{
					Engine:       eng,
					Provider:     src,
					ProviderName: "primary",
					ProviderKey:  "primary",
					ModelName:    "primary-model",
				}, nil
			},
		},
	}

	sess, err := mgr.getOrCreate(ctx, 42)
	must.NoErr(t, err)
	bot := &fakeBotSender{nextID: 1}

	must.NoErr(t, mgr.streamReply(ctx, bot, sess, 42, core.UserText("investigate")))

	if tool.calls.Load() != 1 {
		t.Fatalf("tool executions = %d, want 1", tool.calls.Load())
	}
	wantNotice := "⚠ primary:primary-model refused this request (cyber) → fallback:fallback-model"
	noticeCount := 0
	for _, sent := range bot.allTexts() {
		if sent == wantNotice {
			noticeCount++
		}
		if strings.Contains(sent, "partial refused draft") {
			t.Fatalf("discarded partial text leaked into Telegram message: %q", sent)
		}
	}
	if noticeCount != 1 {
		t.Fatalf("refusal notice count = %d, want 1 (all texts=%q)", noticeCount, bot.allTexts())
	}
	if got := bot.lastText(); got != "answer from fallback" {
		t.Fatalf("final Telegram text = %q, want %q", got, "answer from fallback")
	}

	// Verify durable session state, row order, and no duplicate markers/assistants.
	saved, err := store.Get(ctx, sess.meta.ID)
	must.NoErr(t, err)
	if saved.ProviderKey != "fallback" || saved.Model != "fallback-model" {
		t.Fatalf("saved session = %s:%s, want fallback:fallback-model", saved.ProviderKey, saved.Model)
	}
	rows, err := store.GetMessages(ctx, sess.meta.ID, 0, 0)
	must.NoErr(t, err)
	var roles []core.Role
	var markerCount int
	storedReplayPreserved := false
	for _, row := range rows {
		roles = append(roles, row.Role)
		if row.Role == core.RoleEvent {
			if marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok {
				markerCount++
				if marker.FromProvider != "primary" || marker.ToProvider != "fallback" || marker.ToModel != "fallback-model" || marker.Refusal == nil || marker.Refusal.Type != "cyber" {
					t.Fatalf("unexpected persisted marker: %+v", marker)
				}
			}
		}
		for _, part := range row.Parts {
			if part.Type == core.PartProviderReplay {
				storedReplayPreserved = true
			}
		}
	}
	if markerCount != 1 {
		t.Fatalf("marker count = %d, want 1 (roles=%v)", markerCount, roles)
	}
	if !storedReplayPreserved {
		t.Fatal("stored SQLite row lost ProviderReplay item")
	}
	wantRoles := []core.Role{core.RoleUser, core.RoleAssistant, core.RoleTool, core.RoleEvent, core.RoleAssistant}
	if len(roles) != len(wantRoles) {
		t.Fatalf("persisted roles = %v, want %v", roles, wantRoles)
	}
	for i := range wantRoles {
		if roles[i] != wantRoles[i] {
			t.Fatalf("persisted roles = %v, want %v", roles, wantRoles)
		}
	}

	// Verify usage split between primary-model and fallback-model.
	usageRows, err := store.ListModelUsage(ctx, sess.meta.ID)
	must.NoErr(t, err)
	byModel := map[string]session.ModelUsage{}
	for _, row := range usageRows {
		byModel[row.Model] = row
	}
	if byModel["primary-model"].InputTokens != 29 || byModel["primary-model"].OutputTokens != 13 {
		t.Fatalf("primary-model usage = %+v, want 29/13 (all=%+v)", byModel["primary-model"], usageRows)
	}
	if byModel["fallback-model"].InputTokens != 41 || byModel["fallback-model"].OutputTokens != 17 {
		t.Fatalf("fallback-model usage = %+v, want 41/17 (all=%+v)", byModel["fallback-model"], usageRows)
	}

	// Turn 2 must stay on fallback:fallback-model and strip pre-handover ProviderReplay from request copy.
	bot2 := &fakeBotSender{nextID: 10}
	must.NoErr(t, mgr.streamReply(ctx, bot2, sess, 42, core.UserText("follow up")))
	if got := bot2.lastText(); got != "second turn on fallback" {
		t.Fatalf("turn 2 text = %q, want %q", got, "second turn on fallback")
	}
	reqs := dst.RecordedRequests()
	if len(reqs) != 2 {
		t.Fatalf("fallback provider requests = %d, want 2", len(reqs))
	}
	turn2Req := reqs[1]
	if turn2Req.Model != "fallback-model" {
		t.Fatalf("turn 2 req.Model = %q, want fallback-model", turn2Req.Model)
	}
	for _, msg := range turn2Req.Messages {
		for _, part := range msg.Parts {
			if part.Type == core.PartProviderReplay {
				t.Fatalf("turn 2 leaked foreign ProviderReplay part from primary provider: %+v", msg)
			}
		}
	}
}

func TestTelegramRefusalHandoverRunnerPathUsesOnRuntimeSwitchAndUpdatesNextTurn(t *testing.T) {
	ctx := t.Context()
	store, err := session.NewSQLiteStore(session.Config{Path: filepath.Join(t.TempDir(), "telegram-runner.db")})
	must.NoErr(t, err)
	defer store.Close()

	src := &telegramToolThenRefuseProvider{
		key:      "primary",
		skipTool: true,
		refusal:  &core.RefusalError{Provider: "primary", Type: core.RefusalTypePolicy, Code: "invalid_prompt", Explanation: "flagged"},
	}
	dst := mockprovider.NewMockProvider("fallback").
		WithCapabilities(core.Capabilities{ToolCalls: true}).
		AddTextResponse("runner fallback reply 1").
		AddTextResponse("runner fallback reply 2")

	eng := engine.NewEngine(src, nil)
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "fallback",
			Model:       "fallback-model",
		}, nil
	})

	runner := &telegramRecordingRunner{}
	mgr := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			Runner:   runner,
			NewSession: func(context.Context) (*SessionRuntime, error) {
				return &SessionRuntime{
					Engine:       eng,
					Provider:     src,
					ProviderName: "primary",
					ProviderKey:  "primary",
					ModelName:    "primary-model",
				}, nil
			},
		},
	}

	sess, err := mgr.getOrCreate(ctx, 77)
	must.NoErr(t, err)
	bot := &fakeBotSender{nextID: 1}
	must.NoErr(t, mgr.streamReply(ctx, bot, sess, 77, core.UserText("hello")))

	wantNotice := "⚠ primary:primary-model refused this request (policy) → fallback:fallback-model"
	foundNotice := false
	for _, sent := range bot.allTexts() {
		if sent == wantNotice {
			foundNotice = true
		}
	}
	if !foundNotice {
		t.Fatalf("missing refusal notice %q in %q", wantNotice, bot.allTexts())
	}
	if got := bot.lastText(); got != "runner fallback reply 1" {
		t.Fatalf("turn 1 text = %q", got)
	}

	// Turn 2 through runner must pass switched provider/model and target provider instance.
	bot2 := &fakeBotSender{nextID: 10}
	must.NoErr(t, mgr.streamReply(ctx, bot2, sess, 77, core.UserText("next")))
	if got := bot2.lastText(); got != "runner fallback reply 2" {
		t.Fatalf("turn 2 text = %q", got)
	}

	runner.mu.Lock()
	reqs := append([]runpkg.Request(nil), runner.requests...)
	runner.mu.Unlock()
	if len(reqs) != 2 {
		t.Fatalf("runner requests = %d, want 2", len(reqs))
	}
	if reqs[0].OnRuntimeSwitch == nil {
		t.Fatal("turn 1 runner request did not wire OnRuntimeSwitch")
	}
	if reqs[1].Provider != "fallback" || reqs[1].Model != "fallback-model" || reqs[1].ProviderInstance != dst {
		t.Fatalf("turn 2 runner request = provider:%q model:%q providerInstance:%T, want fallback/fallback-model/dst", reqs[1].Provider, reqs[1].Model, reqs[1].ProviderInstance)
	}

	rows, err := store.GetMessages(ctx, sess.meta.ID, 0, 0)
	must.NoErr(t, err)
	markers, assistants := 0, 0
	for _, row := range rows {
		switch row.Role {
		case core.RoleEvent:
			if _, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok {
				markers++
			}
		case core.RoleAssistant:
			assistants++
		}
	}
	if markers != 1 || assistants != 2 {
		t.Fatalf("markers=%d assistants=%d, want 1 marker and 2 assistants", markers, assistants)
	}
}

func TestTelegramRefusalHandoverWhenTargetAlsoRefusesStaysOnTarget(t *testing.T) {
	ctx := t.Context()
	store, err := session.NewSQLiteStore(session.Config{Path: filepath.Join(t.TempDir(), "telegram-double.db")})
	must.NoErr(t, err)
	defer store.Close()

	src := &telegramToolThenRefuseProvider{
		key:      "primary",
		skipTool: true,
		refusal:  &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Explanation: "first refusal"},
	}
	secondErr := &core.RefusalError{Provider: "fallback", Type: core.RefusalTypePolicy, Explanation: "second refusal"}
	dst := mockprovider.NewMockProvider("fallback").AddError(secondErr)

	eng := engine.NewEngine(src, nil)
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "fallback",
			Model:       "fallback-model",
		}, nil
	})

	mgr := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			NewSession: func(context.Context) (*SessionRuntime, error) {
				return &SessionRuntime{
					Engine:       eng,
					Provider:     src,
					ProviderName: "primary",
					ProviderKey:  "primary",
					ModelName:    "primary-model",
				}, nil
			},
		},
	}
	sess, err := mgr.getOrCreate(ctx, 99)
	must.NoErr(t, err)
	bot := &fakeBotSender{nextID: 1}

	err = mgr.streamReply(ctx, bot, sess, 99, core.UserText("blocked twice"))
	var gotRefusal *core.RefusalError
	if !errors.As(err, &gotRefusal) || gotRefusal.Provider != "fallback" {
		t.Fatalf("streamReply err = %v, want fallback refusal", err)
	}
	if sess.meta.ProviderKey != "fallback" || sess.meta.Model != "fallback-model" || sess.runtime.ModelName != "fallback-model" {
		t.Fatalf("session did not stay on target after target refusal: meta=%+v runtime=%+v", sess.meta, sess.runtime)
	}
	wantNotice := "⚠ primary:primary-model refused this request (cyber) → fallback:fallback-model"
	found := false
	for _, sent := range bot.allTexts() {
		if sent == wantNotice {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing handover notice %q when target also refused (sent=%q)", wantNotice, bot.allTexts())
	}
}

func TestTelegramEventAccumulatorAttemptDiscardAndRefusalNotice(t *testing.T) {
	t.Parallel()
	ping := make(chan struct{}, 1)
	acc := newTelegramEventAccumulator(&telegramContinuation{Text: "resumed:"})
	acc.configureRefusalNotices("fallback-prov", ping)

	acc.Apply(core.Event{Type: core.EventTextDelta, Text: " bad", ProviderTurnIndex: 0, ProviderTurnIndexSet: true})
	acc.Apply(core.Event{Type: core.EventAttemptDiscard, ProviderTurnIndex: 0, ProviderTurnIndexSet: true})
	if got := acc.Text(); got != "resumed:" {
		t.Fatalf("text after discard = %q, want %q", got, "resumed:")
	}

	// Non-refusal switch emits no notice.
	acc.Apply(core.Event{Type: core.EventModelSwitch, PreviousModel: "a", Model: "b"})
	if notices := acc.TakeNotices(); len(notices) != 0 {
		t.Fatalf("non-refusal switch queued notices: %q", notices)
	}

	// Refusal switch queues one notice and signals ping.
	acc.Apply(core.Event{
		Type:             core.EventModelSwitch,
		PreviousProvider: "openai",
		PreviousModel:    "gpt-6.3-astra",
		Provider:         "anthropic",
		Model:            "claude-opus-4-6",
		Refusal:          &core.RefusalError{Provider: "openai", Type: core.RefusalTypeCyber},
	})
	select {
	case <-ping:
	default:
		t.Fatal("expected notice ping on refusal model switch")
	}
	notices := acc.TakeNotices()
	if len(notices) != 1 || notices[0] != "⚠ openai:gpt-6.3-astra refused this request (cyber) → anthropic:claude-opus-4-6" {
		t.Fatalf("notices = %q", notices)
	}
	if again := acc.TakeNotices(); len(again) != 0 {
		t.Fatalf("notices were not drained: %q", again)
	}
}

type failingHandoverStore struct {
	session.Store
	failErr error
}

func (s *failingHandoverStore) AddMessage(ctx context.Context, sessionID string, msg *session.Message) error {
	if msg != nil && msg.Role == core.RoleEvent {
		return s.failErr
	}
	return s.Store.AddMessage(ctx, sessionID, msg)
}

func TestTelegramRefusalHandoverPersistenceFailureAbortsBeforeTarget(t *testing.T) {
	ctx := t.Context()
	baseStore, err := session.NewSQLiteStore(session.Config{Path: filepath.Join(t.TempDir(), "telegram-fail.db")})
	must.NoErr(t, err)
	defer baseStore.Close()
	store := &failingHandoverStore{Store: baseStore, failErr: errors.New("disk full")}

	src := &telegramToolThenRefuseProvider{
		key:      "primary",
		skipTool: true,
		refusal:  &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Explanation: "flagged"},
	}
	dst := mockprovider.NewMockProvider("fallback").AddTextResponse("must not run")

	eng := engine.NewEngine(src, nil)
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "fallback",
			Model:       "fallback-model",
		}, nil
	})

	mgr := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			NewSession: func(context.Context) (*SessionRuntime, error) {
				return &SessionRuntime{
					Engine:       eng,
					Provider:     src,
					ProviderName: "primary",
					ProviderKey:  "primary",
					ModelName:    "primary-model",
				}, nil
			},
		},
	}
	sess, err := mgr.getOrCreate(ctx, 101)
	must.NoErr(t, err)

	err = mgr.streamReply(ctx, &fakeBotSender{nextID: 1}, sess, 101, core.UserText("blocked"))
	if err == nil || !strings.Contains(err.Error(), "disk full") {
		t.Fatalf("streamReply err = %v, want persistence failure", err)
	}
	if len(dst.RecordedRequests()) != 0 {
		t.Fatalf("target provider was called %d times despite persistence failure", len(dst.RecordedRequests()))
	}
	if sess.meta.ProviderKey != "primary" || sess.meta.Model != "primary-model" || sess.runtime.ModelName != "primary-model" {
		t.Fatalf("session mutated despite failed persistence: meta=%+v runtime=%+v", sess.meta, sess.runtime)
	}
}

func TestTelegramRefusalHandoverStickyAcrossIdleReload(t *testing.T) {
	ctx := t.Context()
	store, err := session.NewSQLiteStore(session.Config{Path: filepath.Join(t.TempDir(), "telegram-idle-reload.db")})
	must.NoErr(t, err)
	defer store.Close()

	tool := &telegramHandoverTestTool{}
	src := &telegramToolThenRefuseProvider{
		key:         "primary",
		partialText: "partial refusal",
		refusal:     &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy"},
	}
	dst1 := mockprovider.NewMockProvider("fallback").AddTurn(mockprovider.MockTurn{
		Text:    "answer on fallback",
		Context: &core.ContextUsage{UsedTokens: 320, Window: 8000},
	})
	registry := engine.NewToolRegistry()
	must.NoErr(t, registry.Register(tool))
	eng1 := engine.NewEngine(src, registry)
	eng1.SetRefusalHandover(func(_ context.Context, _, _ string, _ *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:        dst1,
			ProviderKey:     "fallback",
			Model:           "fallback-model",
			ReasoningEffort: "high",
		}, nil
	})
	runner1 := &telegramRecordingRunner{}
	mgr1 := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			Runner:   runner1,
			NewSession: func(context.Context) (*SessionRuntime, error) {
				return &SessionRuntime{Engine: eng1, Provider: src, ProviderName: "primary", ProviderKey: "primary", ModelName: "primary-model"}, nil
			},
		},
	}

	sess1, err := mgr1.getOrCreate(ctx, 55)
	must.NoErr(t, err)
	must.NoErr(t, mgr1.streamReply(ctx, &fakeBotSender{nextID: 1}, sess1, 55, core.UserText("turn one")))
	if sess1.handoverSelection == nil || sess1.handoverSelection.ProviderKey != "fallback" || sess1.handoverSelection.Model != "fallback-model" {
		t.Fatalf("handoverSelection = %+v, want fallback:fallback-model", sess1.handoverSelection)
	}

	// Simulate SIGUSR2 reload serialization of idle chat state.
	raw, err := json.Marshal(telegramReloadChat{
		ChatID:            55,
		Meta:              sess1.meta,
		History:           sess1.history,
		ActiveHistory:     sess1.activeHistory,
		ReplayBoundary:    sess1.replayBoundary,
		ReasoningEffort:   sess1.reasoningEffort,
		HandoverSelection: sess1.reloadHandoverSelection(),
		PromptPersisted:   sess1.systemPromptPersisted,
		LastActivity:      time.Now(),
	})
	must.NoErr(t, err)
	var restored telegramReloadChat
	must.NoErr(t, json.Unmarshal(raw, &restored))

	reloadedPrimary := mockprovider.NewMockProvider("primary").AddTextResponse("wrong primary")
	reloadedFallback := mockprovider.NewMockProvider("fallback").AddTextResponse("turn two on fallback")
	reloadedFallback.WithCapabilities(core.Capabilities{ManagesOwnContext: true})
	var seenSelections []TelegramSessionSelection
	var unselectedCalls int
	runner2 := &telegramRecordingRunner{}
	mgr2 := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		restored:       map[int64]telegramReloadChat{55: restored},
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			Runner:   runner2,
			NewSession: func(newCtx context.Context) (*SessionRuntime, error) {
				if sel, ok := TelegramSessionSelectionFromContext(newCtx); ok {
					seenSelections = append(seenSelections, sel)
					eng := engine.NewEngine(reloadedFallback, nil)
					eng.ConfigureContextManagement(reloadedFallback, sel.ProviderKey, sel.Model, false)
					return &SessionRuntime{Engine: eng, Provider: reloadedFallback, ProviderName: "fallback", ProviderKey: sel.ProviderKey, ModelName: sel.Model}, nil
				}
				unselectedCalls++
				return &SessionRuntime{Engine: engine.NewEngine(reloadedPrimary, nil), Provider: reloadedPrimary, ProviderName: "primary", ProviderKey: "primary", ModelName: "primary-model"}, nil
			},
		},
	}

	sess2, err := mgr2.getOrCreate(ctx, 55)
	must.NoErr(t, err)
	if len(seenSelections) != 1 || seenSelections[0].SessionID != sess1.meta.ID || seenSelections[0].ProviderKey != "fallback" || seenSelections[0].Model != "fallback-model" {
		t.Fatalf("reload selection passed to NewSession = %+v, want session=%s fallback:fallback-model", seenSelections, sess1.meta.ID)
	}
	if got := sess2.runtime.Engine.ContextUsage(); got.UsedTokens != 320 || got.Window != 8000 {
		t.Fatalf("restored context usage = %+v, want 320/8000", got)
	}
	if sess2.handoverSelection == nil || sess2.handoverSelection.ProviderKey != "fallback" || sess2.handoverSelection.Model != "fallback-model" {
		t.Fatalf("handoverSelection lost after restore: %+v", sess2.handoverSelection)
	}

	must.NoErr(t, mgr2.streamReply(ctx, &fakeBotSender{nextID: 10}, sess2, 55, core.UserText("turn two")))
	if len(reloadedPrimary.RecordedRequests()) != 0 {
		t.Fatalf("primary provider called %d times after reload", len(reloadedPrimary.RecordedRequests()))
	}
	reqs := reloadedFallback.RecordedRequests()
	if len(reqs) != 1 || reqs[0].Model != "fallback-model" {
		t.Fatalf("reloaded fallback requests = %+v", reqs)
	}
	if len(runner2.requests) != 1 || runner2.requests[0].Provider != "fallback" || runner2.requests[0].Model != "fallback-model" || runner2.requests[0].ProviderInstance != reloadedFallback {
		t.Fatalf("runner2 request = %+v", runner2.requests)
	}
	for _, msg := range reqs[0].Messages {
		if msg.Role == core.RoleEvent {
			t.Fatal("RoleEvent marker leaked into reloaded provider request")
		}
		for _, part := range msg.Parts {
			if part.ProviderReplay != nil {
				t.Fatalf("pre-handover ProviderReplay leaked after idle reload: %+v", part.ProviderReplay)
			}
		}
	}

	// /reset starts a fresh default session without sticky selection.
	resetSess, err := mgr2.resetSession(ctx, 55)
	must.NoErr(t, err)
	if unselectedCalls != 1 || resetSess.runtime.ProviderKey != "primary" || resetSess.handoverSelection != nil {
		t.Fatalf("resetSession did not clear sticky handover: unselected=%d runtime=%+v sel=%+v", unselectedCalls, resetSess.runtime, resetSess.handoverSelection)
	}
}

func TestTelegramRefusalHandoverStickyAcrossActiveReload(t *testing.T) {
	old := restart.Default
	coord := &restart.Coordinator{}
	restart.Default = coord
	defer func() { restart.Default = old }()

	ctx := t.Context()
	store, err := session.NewSQLiteStore(session.Config{Path: filepath.Join(t.TempDir(), "telegram-active-reload.db")})
	must.NoErr(t, err)
	defer store.Close()

	tool := &telegramCheckpointTool{}
	src := &telegramToolThenRefuseProvider{
		key:      "primary",
		skipTool: true,
		refusal:  &core.RefusalError{Provider: "primary", Type: core.RefusalTypePolicy, Code: "invalid_prompt"},
	}
	dst1 := &telegramCheckpointProvider{
		MockProvider: mockprovider.NewMockProvider("fallback").AddTurn(mockprovider.MockTurn{
			Text:      "Working",
			Usage:     core.Usage{InputTokens: 19, OutputTokens: 7},
			ToolCalls: []core.ToolCall{{ID: "call_resume_1", Name: tool.Spec().Name, Arguments: json.RawMessage(`{}`)}},
		}),
		coordinator: coord,
	}
	registry1 := engine.NewToolRegistry()
	must.NoErr(t, registry1.Register(tool))
	eng1 := engine.NewEngine(src, registry1)
	eng1.SetRefusalHandover(func(_ context.Context, _, _ string, _ *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		return &engine.RefusalHandoverTarget{
			Provider:    dst1,
			ProviderKey: "fallback",
			Model:       "fallback-model",
		}, nil
	})
	mgr1 := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			NewSession: func(context.Context) (*SessionRuntime, error) {
				return &SessionRuntime{Engine: eng1, Provider: src, ProviderName: "primary", ProviderKey: "primary", ModelName: "primary-model"}, nil
			},
		},
	}

	sess1, err := mgr1.getOrCreate(ctx, 77)
	must.NoErr(t, err)
	bot1 := &fakeBotSender{nextID: 1}
	workCtx, releaseWork, err := coord.Root(ctx)
	must.NoErr(t, err)
	stopReload, err := coord.Bind(ctx, func(context.Context) error { return errors.New("fixture exec failure") })
	must.NoErr(t, err)
	defer stopReload()

	must.NoErr(t, mgr1.streamReply(workCtx, bot1, sess1, 77, core.UserText("run suspended tool")))
	mgr1.mu.Lock()
	pending := mgr1.pendingReload[77]
	mgr1.mu.Unlock()
	if pending == nil || pending.Engine == nil || len(pending.Engine.Pending) != 1 || tool.calls.Load() != 0 {
		t.Fatalf("unexpected suspended state: pending=%+v tools=%d", pending, tool.calls.Load())
	}
	if pending.HandoverSelection == nil || pending.HandoverSelection.ProviderKey != "fallback" || pending.HandoverSelection.Model != "fallback-model" {
		t.Fatalf("continuation missing HandoverSelection: %+v", pending.HandoverSelection)
	}
	releaseWork()
	waitCtx, cancelWait := context.WithTimeout(ctx, time.Second)
	defer cancelWait()
	must.NoErr(t, coord.WaitReady(waitCtx))

	// Serialize reload state (both Pending and Chats) through JSON.
	rawState, err := json.Marshal(telegramReloadState{
		Pending: map[int64]*telegramContinuation{77: pending},
		Chats: []telegramReloadChat{{
			ChatID:            77,
			Meta:              sess1.meta,
			History:           sess1.history,
			ActiveHistory:     sess1.activeHistory,
			ReplayBoundary:    sess1.replayBoundary,
			ReasoningEffort:   sess1.reasoningEffort,
			HandoverSelection: sess1.reloadHandoverSelection(),
			PromptPersisted:   sess1.systemPromptPersisted,
			LastActivity:      time.Now(),
		}},
	})
	must.NoErr(t, err)
	var restoredState telegramReloadState
	must.NoErr(t, json.Unmarshal(rawState, &restoredState))

	reloadedPrimary := mockprovider.NewMockProvider("primary").AddTextResponse("wrong primary")
	reloadedFallback := mockprovider.NewMockProvider("fallback").
		AddTurn(mockprovider.MockTurn{Text: "finished on fallback", Usage: core.Usage{InputTokens: 29, OutputTokens: 11}}).
		AddTextResponse("turn two after active reload")
	registry2 := engine.NewToolRegistry()
	must.NoErr(t, registry2.Register(tool))
	var seenSelection TelegramSessionSelection
	var gotSelection bool
	mgr2 := &telegramSessionMgr{
		store:          store,
		sessions:       make(map[int64]*telegramSession),
		pendingReload:  restoredState.Pending,
		restored:       map[int64]telegramReloadChat{77: restoredState.Chats[0]},
		tickerInterval: 10 * time.Millisecond,
		editInterval:   time.Millisecond,
		settings: Settings{
			MaxTurns: 5,
			Store:    store,
			NewSession: func(newCtx context.Context) (*SessionRuntime, error) {
				if sel, ok := TelegramSessionSelectionFromContext(newCtx); ok {
					seenSelection, gotSelection = sel, true
					return &SessionRuntime{Engine: engine.NewEngine(reloadedFallback, registry2), Provider: reloadedFallback, ProviderName: "fallback", ProviderKey: sel.ProviderKey, ModelName: sel.Model}, nil
				}
				return &SessionRuntime{Engine: engine.NewEngine(reloadedPrimary, registry2), Provider: reloadedPrimary, ProviderName: "primary", ProviderKey: "primary", ModelName: "primary-model"}, nil
			},
		},
	}

	resumeCtx, releaseResume, err := coord.Root(ctx)
	must.NoErr(t, err)
	bot2 := &fakeBotSender{nextID: 20}
	must.NoErr(t, mgr2.resumeTelegramContinuations(resumeCtx, bot2))
	releaseResume()

	// Wait for resumed continuation goroutine to finish cleanly.
	deadline := time.After(3 * time.Second)
	for {
		if len(reloadedFallback.RecordedRequests()) >= 1 && strings.Contains(bot2.lastText(), "finished on fallback") {
			break
		}
		select {
		case <-deadline:
			t.Fatalf("active continuation did not complete on fallback: primaryReqs=%d fallbackReqs=%d bot=%q", len(reloadedPrimary.RecordedRequests()), len(reloadedFallback.RecordedRequests()), bot2.allTexts())
		case <-time.After(10 * time.Millisecond):
		}
	}

	if !gotSelection || seenSelection.SessionID != sess1.meta.ID || seenSelection.ProviderKey != "fallback" || seenSelection.Model != "fallback-model" {
		t.Fatalf("active reload selection = (%v, %+v), want session=%s fallback:fallback-model", gotSelection, seenSelection, sess1.meta.ID)
	}
	if tool.calls.Load() != 1 {
		t.Fatalf("pending tool calls = %d, want 1", tool.calls.Load())
	}
	if len(reloadedPrimary.RecordedRequests()) != 0 {
		t.Fatalf("primary provider called %d times on active reload", len(reloadedPrimary.RecordedRequests()))
	}

	// Follow-up Turn 2 after active reload stays on fallback:fallback-model.
	sess2, err := mgr2.getOrCreate(ctx, 77)
	must.NoErr(t, err)
	must.NoErr(t, mgr2.streamReply(ctx, bot2, sess2, 77, core.UserText("follow up")))
	reqs := reloadedFallback.RecordedRequests()
	if len(reqs) != 2 || reqs[0].Model != "fallback-model" || reqs[1].Model != "fallback-model" {
		t.Fatalf("fallback requests after active reload = %+v", reqs)
	}

	// Durable transcript kept the single refusal handover marker across suspension and completion.
	storedMsgs, err := store.GetMessages(ctx, sess1.meta.ID, 0, 0)
	must.NoErr(t, err)
	markers, users := 0, 0
	for _, msg := range storedMsgs {
		if msg.Role == core.RoleEvent {
			markers++
		}
		if msg.Role == core.RoleUser {
			users++
		}
	}
	if markers != 1 || users != 2 {
		t.Fatalf("stored markers=%d users=%d, want 1 marker and 2 user turns", markers, users)
	}
}

func TestTelegramRefusalHandoverReloadAdmissionFailureDoesNotBypass(t *testing.T) {
	ctx := t.Context()
	deniedErr := errors.New("model \"fallback:fallback-model\" is not allowed")
	restoredChat := telegramReloadChat{
		ChatID:            88,
		Meta:              &session.Session{ID: "sess-denied", ProviderKey: "fallback", Provider: "fallback", Model: "fallback-model"},
		HandoverSelection: &TelegramSessionSelection{SessionID: "sess-denied", ProviderKey: "fallback", Model: "fallback-model"},
	}
	primaryCalls := 0
	mgr := &telegramSessionMgr{
		sessions: make(map[int64]*telegramSession),
		restored: map[int64]telegramReloadChat{88: restoredChat},
		settings: Settings{
			NewSession: func(newCtx context.Context) (*SessionRuntime, error) {
				if sel, ok := TelegramSessionSelectionFromContext(newCtx); ok && sel.ProviderKey == "fallback" {
					return nil, deniedErr
				}
				primaryCalls++
				p := mockprovider.NewMockProvider("primary")
				return &SessionRuntime{Engine: engine.NewEngine(p, nil), Provider: p, ProviderName: "primary", ProviderKey: "primary", ModelName: "primary-model"}, nil
			},
		},
	}

	if _, err := mgr.getOrCreate(ctx, 88); !errors.Is(err, deniedErr) {
		t.Fatalf("idle reload getOrCreate err = %v, want %v", err, deniedErr)
	}
	if primaryCalls != 0 {
		t.Fatalf("admission failure fell back to default runtime (%d calls)", primaryCalls)
	}

	// Active reload continuation also surfaces generic failure without bypassing admission.
	mgr.pendingReload = map[int64]*telegramContinuation{
		88: {Engine: &core.Continuation{}, HandoverSelection: restoredChat.HandoverSelection},
	}
	bot := &fakeBotSender{}
	must.NoErr(t, mgr.resumeTelegramContinuations(ctx, bot))
	deadline := time.After(time.Second)
	for len(bot.allTexts()) == 0 {
		select {
		case <-deadline:
			t.Fatal("active reload admission failure was not reported")
		case <-time.After(time.Millisecond):
		}
	}
	if primaryCalls != 0 || bot.allTexts()[0] != "The interrupted response could not resume after process replacement." {
		t.Fatalf("active reload admission result: primaryCalls=%d bot=%q", primaryCalls, bot.allTexts())
	}

	// Explicit /reset clears the unrestored entry and creates a fresh default session.
	resetSess, err := mgr.resetSession(ctx, 88)
	must.NoErr(t, err)
	if primaryCalls != 1 || resetSess.runtime.ProviderKey != "primary" {
		t.Fatalf("resetSession after denial = runtime %+v primaryCalls=%d", resetSess.runtime, primaryCalls)
	}
	mgr.mu.Lock()
	_, stillRestored := mgr.restored[88]
	mgr.mu.Unlock()
	if stillRestored {
		t.Fatal("resetSession did not clear stale restored chat entry")
	}
}
