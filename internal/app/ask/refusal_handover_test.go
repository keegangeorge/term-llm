package ask

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
	"github.com/term-llm/term-llm/internal/ui"
)

type refusingAskSourceProvider struct {
	key         string
	partialText string
	refusal     *core.RefusalError
	mu          sync.Mutex
	calls       int
}

func (p *refusingAskSourceProvider) Name() string                  { return p.key }
func (p *refusingAskSourceProvider) Credential() string            { return "test" }
func (p *refusingAskSourceProvider) ConfiguredProviderKey() string { return p.key }
func (p *refusingAskSourceProvider) Capabilities() core.Capabilities {
	return core.Capabilities{ToolCalls: true}
}

func (p *refusingAskSourceProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	p.mu.Lock()
	p.calls++
	p.mu.Unlock()
	return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
		if p.partialText != "" {
			if err := send.Send(core.Event{Type: core.EventTextDelta, Text: p.partialText}); err != nil {
				return err
			}
		}
		return p.refusal
	}), nil
}

type targetChatRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	} `json:"messages"`
}

func startFakeOpenAICompatTarget(t *testing.T, reply string) (*httptest.Server, *[]targetChatRequest, *sync.Mutex) {
	t.Helper()
	var mu sync.Mutex
	var recorded []targetChatRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body targetChatRequest
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		recorded = append(recorded, body)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		chunk := fmt.Sprintf(`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":%q,"choices":[{"index":0,"delta":{"role":"assistant","content":%q},"finish_reason":null}]}`, body.Model, reply)
		done := fmt.Sprintf(`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":%q,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":19,"completion_tokens":7,"total_tokens":26}}`, body.Model)
		fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", chunk, done)
	}))
	t.Cleanup(srv.Close)
	return srv, &recorded, &mu
}

func writeAskHandoverConfig(t *testing.T, dbPath, targetURL string) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", home)
	t.Setenv("XDG_DATA_HOME", t.TempDir())
	t.Chdir(t.TempDir())
	dir := filepath.Join(home, "term-llm")
	must.NoErr(t, os.MkdirAll(dir, 0o700))
	cfgYAML := fmt.Sprintf(`default_provider: primary
providers:
  primary:
    type: openai_compatible
    base_url: %q
    api_key: test-primary-key
    model: primary-model
    on_refusal:
      cyber: fallback:fallback-model
  fallback:
    type: openai_compatible
    base_url: %q
    api_key: test-fallback-key
    model: fallback-model
sessions:
  enabled: true
  path: %q
skills:
  enabled: false
`, targetURL+"/v1", targetURL+"/v1", dbPath)
	must.NoErr(t, os.WriteFile(filepath.Join(dir, "config.yaml"), []byte(cfgYAML), 0o600))
	return dbPath
}

func TestAskRefusalHandoverJSONPersistsOnceAndResumeUsesTarget(t *testing.T) {
	srv, recorded, mu := startFakeOpenAICompatTarget(t, "handled by fallback")
	dbPath := seedAskSessionDB(t, filepath.Join(t.TempDir(), "sessions.db"))
	writeAskHandoverConfig(t, dbPath, srv.URL)

	src := &refusingAskSourceProvider{
		key:         "primary",
		partialText: "partial refused ",
		refusal:     &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "cyber flagged"},
	}

	var stdout, stderr bytes.Buffer
	deps := testDependencies(&stdout, &stderr)
	deps.SessionStore.DBPath = dbPath
	deps.NewProvider = func(*config.Config, bool) (core.Provider, error) { return src, nil }

	err := Run(t.Context(), []string{"analyze payload"}, Options{JSON: true, Text: true, MaxTurns: 5}, deps)
	if err != nil {
		t.Fatalf("Run() error: %v\nstderr: %s", err, stderr.String())
	}

	// JSON mode must emit one model.switch event and zero refusal lines on stderr.
	if strings.Contains(stderr.String(), "refused this request") {
		t.Fatalf("unexpected refusal notice on stderr in --json mode: %q", stderr.String())
	}
	var sessionID string
	var switchEvents []map[string]any
	var textChunks []string
	for _, ev := range parseJSONL(t, stdout.String()) {
		switch ev["type"] {
		case "session.started":
			sessionID, _ = ev["session_id"].(string)
		case "text.delta":
			textChunks = append(textChunks, ev["text"].(string))
		case "attempt.discard":
			n := int(ev["text_deltas"].(float64))
			textChunks = textChunks[:len(textChunks)-n]
		case "model.switch":
			switchEvents = append(switchEvents, ev)
		}
	}
	if strings.Join(textChunks, "") != "handled by fallback" {
		t.Fatalf("reconstructed JSON text = %q, want %q", strings.Join(textChunks, ""), "handled by fallback")
	}
	if len(switchEvents) != 1 {
		t.Fatalf("model.switch events = %d, want 1 (%+v)", len(switchEvents), switchEvents)
	}
	sw := switchEvents[0]
	if sw["from_provider"] != "primary" || sw["from_model"] != "primary-model" || sw["to_provider"] != "fallback" || sw["to_model"] != "fallback-model" || sw["strategy"] != "refusal" {
		t.Fatalf("unexpected model.switch payload: %+v", sw)
	}
	refusalMap, _ := sw["refusal"].(map[string]any)
	if refusalMap["type"] != "cyber" || refusalMap["code"] != "cyber_policy" || refusalMap["message"] != "cyber flagged" {
		t.Fatalf("unexpected model.switch refusal details: %+v", sw["refusal"])
	}
	if msg, _ := sw["message"].(string); !strings.Contains(msg, "primary:primary-model refused this request (cyber) → fallback:fallback-model") {
		t.Fatalf("unexpected model.switch message: %q", msg)
	}

	// Verify durable session metadata and transcript have no duplicate markers/assistants.
	store := sessiontest.Open(t, dbPath)
	saved, err := store.Get(t.Context(), sessionID)
	must.NoErr(t, err)
	if saved.ProviderKey != "fallback" || saved.Model != "fallback-model" {
		t.Fatalf("saved session = providerKey:%q model:%q, want fallback/fallback-model", saved.ProviderKey, saved.Model)
	}
	rows, err := store.GetMessages(t.Context(), sessionID, 0, 0)
	must.NoErr(t, err)
	var markerCount, assistantCount int
	var markerSeq, assistantSeq int
	for _, row := range rows {
		switch row.Role {
		case core.RoleEvent:
			if marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok {
				markerCount++
				markerSeq = row.Sequence
				if marker.FromProvider != "primary" || marker.ToProvider != "fallback" || marker.ToModel != "fallback-model" || marker.Refusal == nil || marker.Refusal.Type != "cyber" {
					t.Fatalf("persisted marker = %+v", marker)
				}
			}
		case core.RoleAssistant:
			assistantCount++
			assistantSeq = row.Sequence
			if strings.TrimSpace(row.TextContent) != "handled by fallback" {
				t.Fatalf("persisted assistant = %q", row.TextContent)
			}
		}
	}
	if markerCount != 1 || assistantCount != 1 || markerSeq >= assistantSeq {
		t.Fatalf("markerCount=%d (seq=%d) assistantCount=%d (seq=%d)", markerCount, markerSeq, assistantCount, assistantSeq)
	}

	// Turn 2 via ask --resume without --provider must stay on fallback:fallback-model.
	var resumeOut, resumeErr bytes.Buffer
	var selectedProvider, selectedModel string
	resumeProvider := mockprovider.NewMockProvider("fallback").AddTextResponse("follow up answer")
	resumeDeps := testDependencies(&resumeOut, &resumeErr)
	resumeDeps.SessionStore.DBPath = dbPath
	resumeDeps.NewProvider = func(cfg *config.Config, _ bool) (core.Provider, error) {
		selectedProvider = cfg.DefaultProvider
		selectedModel = cfg.Providers[cfg.DefaultProvider].Model
		return resumeProvider, nil
	}
	err = Run(t.Context(), []string{"follow up"}, Options{
		Resume:    sessionID,
		Text:      true,
		Porcelain: true,
		MaxTurns:  5,
		Changed:   FlagState{Resume: true},
	}, resumeDeps)
	must.NoErr(t, err, "ask --resume")
	if selectedProvider != "fallback" || selectedModel != "fallback-model" {
		t.Fatalf("resumed turn selected %s:%s, want fallback:fallback-model", selectedProvider, selectedModel)
	}
	mu.Lock()
	targetReqCount := len(*recorded)
	mu.Unlock()
	if targetReqCount != 1 {
		t.Fatalf("turn 1 target HTTP requests = %d, want 1", targetReqCount)
	}
}

func TestAskRefusalHandoverPlainTextWritesOneStderrLine(t *testing.T) {
	srv, _, _ := startFakeOpenAICompatTarget(t, "clean answer")
	dbPath := seedAskSessionDB(t, filepath.Join(t.TempDir(), "sessions.db"))
	writeAskHandoverConfig(t, dbPath, srv.URL)

	src := &refusingAskSourceProvider{
		key:     "primary",
		refusal: &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "cyber flagged"},
	}

	var stdout, stderr bytes.Buffer
	deps := testDependencies(&stdout, &stderr)
	deps.SessionStore.DBPath = dbPath
	deps.NewProvider = func(*config.Config, bool) (core.Provider, error) { return src, nil }

	err := Run(t.Context(), []string{"analyze payload"}, Options{Text: true, MaxTurns: 5}, deps)
	must.NoErr(t, err, "Run plain text")

	lines := nonEmptyLines(stderr.String())
	if len(lines) != 1 {
		t.Fatalf("stderr lines = %q (count %d), want exactly 1 line", lines, len(lines))
	}
	want := "⚠ primary:primary-model refused this request (cyber) → fallback:fallback-model"
	if lines[0] != want {
		t.Fatalf("stderr line = %q, want %q", lines[0], want)
	}
}

func TestAskRefusalHandoverProgressivePorcelainAndJSON(t *testing.T) {
	t.Run("porcelain writes one stderr line and persists once", func(t *testing.T) {
		srv, _, _ := startFakeOpenAICompatTarget(t, "progressive fallback answer")
		dbPath := seedAskSessionDB(t, filepath.Join(t.TempDir(), "sessions.db"))
		writeAskHandoverConfig(t, dbPath, srv.URL)

		src := &refusingAskSourceProvider{
			key:     "primary",
			refusal: &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "flagged"},
		}
		var stdout, stderr bytes.Buffer
		deps := testDependencies(&stdout, &stderr)
		deps.SessionStore.DBPath = dbPath
		deps.NewProvider = func(*config.Config, bool) (core.Provider, error) { return src, nil }

		err := Run(t.Context(), []string{"investigate"}, Options{Progressive: true, Porcelain: true, MaxTurns: 5}, deps)
		must.NoErr(t, err, "Run progressive porcelain")

		lines := nonEmptyLines(stderr.String())
		if len(lines) != 1 || !strings.Contains(lines[0], "primary:primary-model refused this request (cyber) → fallback:fallback-model") {
			t.Fatalf("stderr lines = %q, want one refusal notice", lines)
		}
		var parsed map[string]any
		must.NoErr(t, json.Unmarshal(stdout.Bytes(), &parsed), "stdout should remain valid porcelain JSON")

		store := sessiontest.Open(t, dbPath)
		current, err := store.GetCurrent(t.Context())
		must.NoErr(t, err)
		if current.ProviderKey != "fallback" || current.Model != "fallback-model" {
			t.Fatalf("progressive session = %s:%s, want fallback:fallback-model", current.ProviderKey, current.Model)
		}
		rows, err := store.GetMessages(t.Context(), current.ID, 0, 0)
		must.NoErr(t, err)
		markers := 0
		for _, row := range rows {
			if _, ok := core.ParseModelSwapMarker(row.ToLLMMessage()); ok {
				markers++
			}
		}
		if markers != 1 {
			t.Fatalf("progressive marker count = %d, want 1", markers)
		}
	})

	t.Run("json emits model.switch event without stderr notice", func(t *testing.T) {
		srv, _, _ := startFakeOpenAICompatTarget(t, "progressive json answer")
		dbPath := seedAskSessionDB(t, filepath.Join(t.TempDir(), "sessions.db"))
		writeAskHandoverConfig(t, dbPath, srv.URL)

		src := &refusingAskSourceProvider{
			key:     "primary",
			refusal: &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "flagged"},
		}
		var stdout, stderr bytes.Buffer
		deps := testDependencies(&stdout, &stderr)
		deps.SessionStore.DBPath = dbPath
		deps.NewProvider = func(*config.Config, bool) (core.Provider, error) { return src, nil }

		err := Run(t.Context(), []string{"investigate"}, Options{Progressive: true, JSON: true, MaxTurns: 5}, deps)
		must.NoErr(t, err, "Run progressive json")
		if strings.Contains(stderr.String(), "refused this request") {
			t.Fatalf("unexpected stderr notice in progressive --json: %q", stderr.String())
		}
		found := false
		for _, ev := range parseJSONL(t, stdout.String()) {
			if ev["type"] == "model.switch" && ev["to_model"] == "fallback-model" {
				found = true
			}
		}
		if !found {
			t.Fatalf("missing model.switch event in progressive --json output: %s", stdout.String())
		}
	})
}

func TestAskStreamModelWritesSingleStderrLineOnRefusalSwitch(t *testing.T) {
	var stderr bytes.Buffer
	model := newAskStreamModel()
	model.stderr = &stderr
	model.retryStatus = "Discarded interrupted partial response; retrying..."

	marker := core.ModelSwapMarker{
		Type:         core.ModelSwapEventType,
		FromProvider: "openai",
		FromModel:    "gpt-6.3-astra",
		ToProvider:   "anthropic",
		ToModel:      "claude-opus-4-6",
		Strategy:     "refusal",
		Status:       core.ModelSwapSucceeded,
		Refusal:      &core.RefusalDetails{Type: core.RefusalTypeCyber, Code: "cyber_policy", Message: "flagged"},
	}
	swEv := ui.ModelSwitchEvent("claude-opus-4-6", "")
	swEv.ModelSwap = &marker

	updated, _ := model.Update(askStreamEventMsg{event: swEv})
	got := updated.(askStreamModel)
	if got.retryStatus != "" {
		t.Fatalf("retryStatus = %q, want cleared after refusal switch", got.retryStatus)
	}
	lines := nonEmptyLines(stderr.String())
	want := core.RefusalNotice(marker)
	if len(lines) != 1 || lines[0] != want {
		t.Fatalf("stderr lines = %q, want [%q]", lines, want)
	}
}

func TestLoadResumedAskHistoryStripsForeignReplayBeforeProviderSwitchOnly(t *testing.T) {
	pre := session.NewMessage("s1", core.Message{
		Role: core.RoleAssistant,
		Parts: []core.Part{
			{Type: core.PartText, Text: "before"},
			{Type: core.PartProviderReplay, ProviderReplay: &core.ProviderReplayItem{Raw: json.RawMessage(`{"id":"old"}`)}},
		},
	}, 0)
	sw := session.NewMessage("s1", core.ModelSwapEventMessage(core.ModelSwapMarker{
		FromProvider: "openai", FromModel: "gpt-6.3-astra",
		ToProvider: "anthropic", ToModel: "claude-opus-4-6",
		Status: core.ModelSwapSucceeded, Strategy: "refusal",
		Refusal: &core.RefusalDetails{Type: core.RefusalTypeCyber},
	}), 1)
	post := session.NewMessage("s1", core.Message{
		Role: core.RoleAssistant,
		Parts: []core.Part{
			{Type: core.PartText, Text: "after"},
			{Type: core.PartProviderReplay, ProviderReplay: &core.ProviderReplayItem{Raw: json.RawMessage(`{"id":"new"}`)}},
		},
	}, 2)

	history := session.LLMActiveMessages([]session.Message{*pre, *sw, *post}, 0, "")
	if len(history) != 2 {
		t.Fatalf("history len = %d, want 2 (event row excluded)", len(history))
	}
	for _, p := range history[0].Parts {
		if p.Type == core.PartProviderReplay {
			t.Fatalf("pre-switch message retained foreign replay: %+v", history[0])
		}
	}
	hasPostReplay := false
	for _, p := range history[1].Parts {
		if p.Type == core.PartProviderReplay {
			hasPostReplay = true
		}
	}
	if !hasPostReplay {
		t.Fatalf("post-switch message lost target replay: %+v", history[1])
	}
}

type toolThenRefuseAskProvider struct {
	key     string
	path    string
	refusal *core.RefusalError
	mu      sync.Mutex
	calls   int
}

func (p *toolThenRefuseAskProvider) Name() string                  { return p.key }
func (p *toolThenRefuseAskProvider) Credential() string            { return "test" }
func (p *toolThenRefuseAskProvider) ConfiguredProviderKey() string { return p.key }
func (p *toolThenRefuseAskProvider) Capabilities() core.Capabilities {
	return core.Capabilities{ToolCalls: true}
}

func (p *toolThenRefuseAskProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	p.mu.Lock()
	call := p.calls
	p.calls++
	p.mu.Unlock()
	if call == 0 {
		args, _ := json.Marshal(map[string]any{"path": p.path})
		return corestream.New(ctx, func(_ context.Context, send corestream.Sender) error {
			if err := send.Send(core.Event{
				Type: core.EventToolCall,
				Tool: &core.ToolCall{ID: "read_1", Name: "read_file", Arguments: args},
			}); err != nil {
				return err
			}
			if err := send.Send(core.Event{
				Type: core.EventUsage,
				Use:  &core.Usage{InputTokens: 31, OutputTokens: 11},
			}); err != nil {
				return err
			}
			return send.Send(core.Event{Type: core.EventDone})
		}), nil
	}
	return corestream.New(ctx, func(_ context.Context, _ corestream.Sender) error {
		return p.refusal
	}), nil
}

func TestAskRefusalHandoverAfterToolSplitsUsageAndRespectsExplicitResumeOverride(t *testing.T) {
	srv, recorded, mu := startFakeOpenAICompatTarget(t, "post-tool fallback answer")
	dbPath := seedAskSessionDB(t, filepath.Join(t.TempDir(), "sessions.db"))
	writeAskHandoverConfig(t, dbPath, srv.URL)

	notePath := filepath.Join(t.TempDir(), "note.txt")
	must.NoErr(t, os.WriteFile(notePath, []byte("secret-tool-result-42"), 0o600))

	src := &toolThenRefuseAskProvider{
		key:     "primary",
		path:    notePath,
		refusal: &core.RefusalError{Provider: "primary", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "blocked"},
	}

	var stdout, stderr bytes.Buffer
	deps := testDependencies(&stdout, &stderr)
	deps.SessionStore.DBPath = dbPath
	deps.NewProvider = func(*config.Config, bool) (core.Provider, error) { return src, nil }

	err := Run(t.Context(), []string{"read and explain"}, Options{
		JSON:     true,
		Text:     true,
		Tools:    "read_file",
		ReadDirs: []string{filepath.Dir(notePath)},
		Yolo:     true,
		MaxTurns: 5,
	}, deps)
	if err != nil {
		t.Fatalf("Run() error: %v\nstderr: %s", err, stderr.String())
	}

	var sessionID string
	for _, ev := range parseJSONL(t, stdout.String()) {
		if ev["type"] == "session.started" {
			sessionID, _ = ev["session_id"].(string)
		}
	}
	mu.Lock()
	targetReqs := append([]targetChatRequest(nil), (*recorded)...)
	mu.Unlock()
	if len(targetReqs) != 1 {
		t.Fatalf("target requests = %d, want 1", len(targetReqs))
	}
	// Target must see the completed tool result from turn 0.
	rawReq, _ := json.Marshal(targetReqs[0])
	if !strings.Contains(string(rawReq), "secret-tool-result-42") {
		t.Fatalf("target request did not receive turn-0 tool result: %s", rawReq)
	}

	store := sessiontest.Open(t, dbPath)
	usageRows, err := store.ListModelUsage(t.Context(), sessionID)
	must.NoErr(t, err)
	byModel := map[string]session.ModelUsage{}
	for _, row := range usageRows {
		byModel[row.Model] = row
	}
	if byModel["primary-model"].InputTokens != 31 || byModel["primary-model"].OutputTokens != 11 {
		t.Fatalf("primary-model usage = %+v, want 31/11 (all=%+v)", byModel["primary-model"], usageRows)
	}
	if byModel["fallback-model"].InputTokens != 19 || byModel["fallback-model"].OutputTokens != 7 {
		t.Fatalf("fallback-model usage = %+v, want 19/7 (all=%+v)", byModel["fallback-model"], usageRows)
	}

	// Explicit --provider on --resume must override the switched session model.
	var overrideOut, overrideErr bytes.Buffer
	var chosenProvider, chosenModel string
	overrideProvider := mockprovider.NewMockProvider("primary").AddTextResponse("override ok")
	overrideDeps := testDependencies(&overrideOut, &overrideErr)
	overrideDeps.SessionStore.DBPath = dbPath
	overrideDeps.NewProvider = func(cfg *config.Config, _ bool) (core.Provider, error) {
		chosenProvider = cfg.DefaultProvider
		chosenModel = cfg.Providers[cfg.DefaultProvider].Model
		return overrideProvider, nil
	}
	err = Run(t.Context(), []string{"switch back"}, Options{
		Resume:    sessionID,
		Provider:  "primary:primary-model",
		Text:      true,
		Porcelain: true,
		MaxTurns:  5,
		Changed:   FlagState{Resume: true},
	}, overrideDeps)
	must.NoErr(t, err, "ask --resume --provider override")
	if chosenProvider != "primary" || chosenModel != "primary-model" {
		t.Fatalf("explicit override selected %s:%s, want primary:primary-model", chosenProvider, chosenModel)
	}
}

func nonEmptyLines(s string) []string {
	var out []string
	for _, line := range strings.Split(s, "\n") {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}
