package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/llm/providers/anthropic"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

type integrationCountingTool struct {
	name  string
	calls atomic.Int32
	out   string
}

func (t *integrationCountingTool) Spec() core.ToolSpec {
	return core.ToolSpec{
		Name:        t.name,
		Description: "integration test tool",
		Schema:      map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}},
	}
}

func (t *integrationCountingTool) Execute(_ context.Context, _ json.RawMessage) (core.ToolOutput, error) {
	t.calls.Add(1)
	return core.TextOutput(t.out), nil
}

func (t *integrationCountingTool) Preview(json.RawMessage) string { return t.name }

type keyedProviderWrapper struct {
	core.Provider
	key string
}

func (w keyedProviderWrapper) ConfiguredProviderKey() string { return w.key }

func TestResponsesToResponsesRefusalHandoverStripsForeignReplay(t *testing.T) {
	var srcHits atomic.Int32
	srcServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := srcHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		if n == 1 {
			// Turn 0: emit encrypted reasoning, an opaque provider replay item (compaction), and a tool call.
			events := []string{
				`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_foreign_1","encrypted_content":"FOREIGN_ENCRYPTED_BLOB","summary":[{"type":"summary_text","text":"internal step"}]}}`,
				`{"type":"response.output_item.done","output_index":1,"item":{"type":"compaction","id":"cmp_foreign_1","encrypted_content":"FOREIGN_REPLAY_TOKEN"}}`,
				`{"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_foreign_1","call_id":"call_read_1","name":"read_file","arguments":"{\"path\":\"notes.txt\"}"}}`,
				`{"type":"response.completed","response":{"id":"resp_a_1","status":"completed","usage":{"input_tokens":50,"output_tokens":15}}}`,
			}
			for _, ev := range events {
				fmt.Fprintf(w, "data: %s\n\n", ev)
			}
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
		// Turn 1: emit partial text then refuse with cyber_policy.
		fmt.Fprintf(w, "data: %s\n\n", `{"type":"response.output_text.delta","delta":"partial from server A"}`)
		fmt.Fprintf(w, "data: %s\n\n", `{"type":"response.failed","response":{"id":"resp_a_2","status":"failed","error":{"code":"cyber_policy","message":"Blocked by cyber policy"}}}`)
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srcServer.Close()

	var dstMu sync.Mutex
	var dstBodies []string
	dstServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		dstMu.Lock()
		dstBodies = append(dstBodies, string(body))
		callNum := len(dstBodies)
		dstMu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		text := "clean answer from server B"
		if callNum > 1 {
			text = "second run on server B"
		}
		fmt.Fprintf(w, "data: %s\n\n", fmt.Sprintf(`{"type":"response.output_text.delta","delta":%q}`, text))
		fmt.Fprintf(w, "data: %s\n\n", fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp_b_%d","status":"completed","usage":{"input_tokens":90,"output_tokens":20}}}`, callNum))
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer dstServer.Close()

	usePrev := false
	cfg := &config.Config{
		Providers: map[string]config.ProviderConfig{
			"openai-a": {
				Type:                  config.ProviderTypeOpenAI,
				APIKey:                "key-a",
				BaseURL:               srcServer.URL,
				Model:                 "gpt-src",
				UsePreviousResponseID: &usePrev,
			},
			"openai-b": {
				Type:                  config.ProviderTypeOpenAI,
				APIKey:                "key-b",
				BaseURL:               dstServer.URL,
				Model:                 "gpt-dst",
				UsePreviousResponseID: &usePrev,
			},
		},
	}
	srcProvider, err := NewProviderWithoutLogin(cfg, "openai-a", "gpt-src")
	must.NoErr(t, err)
	dstProvider, err := NewProviderWithoutLogin(cfg, "openai-b", "gpt-dst")
	must.NoErr(t, err)

	tool := &integrationCountingTool{name: "read_file", out: "file-contents-from-tool"}
	reg := engine.NewToolRegistry()
	must.NoErr(t, reg.Register(tool))
	eng := engine.NewEngine(srcProvider, reg)

	var persistedTurns [][]core.Message
	eng.SetTurnCompletedCallback(func(_ context.Context, _ int, msgs []core.Message, _ core.TurnMetrics) error {
		persistedTurns = append(persistedTurns, msgs)
		return nil
	})
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		if provider != "openai-a" || model != "gpt-src" || refusal.Type != core.RefusalTypeCyber || refusal.Code != "cyber_policy" {
			t.Errorf("unexpected handover call: provider=%q model=%q refusal=%+v", provider, model, refusal)
		}
		return &engine.RefusalHandoverTarget{
			Provider:    dstProvider,
			ProviderKey: "openai-b",
			Model:       "gpt-dst",
		}, nil
	})

	stream, err := eng.Stream(context.Background(), core.Request{
		Model:    "gpt-src",
		Messages: []core.Message{core.UserText("inspect notes.txt")},
		Tools:    []core.ToolSpec{tool.Spec()},
		MaxTurns: 4,
	})
	must.NoErr(t, err)
	defer stream.Close()

	var events []core.Event
	var finalText strings.Builder
	discardIdx, switchIdx, targetTextIdx := -1, -1, -1
	for {
		ev, err := stream.Recv()
		if err == io.EOF {
			break
		}
		must.NoErr(t, err)
		events = append(events, ev)
		idx := len(events) - 1
		switch ev.Type {
		case core.EventAttemptDiscard:
			discardIdx = idx
			finalText.Reset()
		case core.EventModelSwitch:
			switchIdx = idx
		case core.EventTextDelta:
			finalText.WriteString(ev.Text)
			if ev.Text == "clean answer from server B" {
				targetTextIdx = idx
			}
		}
	}

	if srcHits.Load() != 2 {
		t.Fatalf("server A requests = %d, want 2 (no retry on refusal)", srcHits.Load())
	}
	if tool.calls.Load() != 1 {
		t.Fatalf("read_file executions = %d, want 1", tool.calls.Load())
	}
	if discardIdx < 0 || switchIdx < 0 || targetTextIdx < 0 || !(discardIdx < switchIdx && switchIdx < targetTextIdx) {
		t.Fatalf("unexpected event ordering: discard=%d switch=%d targetText=%d", discardIdx, switchIdx, targetTextIdx)
	}
	if finalText.String() != "clean answer from server B" {
		t.Fatalf("final text = %q, want clean answer from server B", finalText.String())
	}

	// Verify server B received valid transcript with NO foreign replay or encrypted reasoning.
	dstMu.Lock()
	defer dstMu.Unlock()
	if len(dstBodies) != 1 {
		t.Fatalf("server B requests = %d, want 1", len(dstBodies))
	}
	wire := dstBodies[0]
	for _, mustHave := range []string{"inspect notes.txt", "read_file", "call_read_1", "file-contents-from-tool"} {
		if !strings.Contains(wire, mustHave) {
			t.Fatalf("server B wire payload missing %q:\n%s", mustHave, wire)
		}
	}
	for _, forbidden := range []string{"FOREIGN_ENCRYPTED_BLOB", "rs_foreign_1", "FOREIGN_REPLAY_TOKEN", "cmp_foreign_1", "fc_foreign_1", "partial from server A"} {
		if strings.Contains(wire, forbidden) {
			t.Fatalf("server B wire payload leaked foreign replay/discarded text %q:\n%s", forbidden, wire)
		}
	}

	// Stored Turn 0 rows must retain their original replay/encrypted reasoning untouched.
	var keptEncrypted, keptReplay bool
	for _, turnMsgs := range persistedTurns {
		for _, msg := range turnMsgs {
			for _, part := range msg.Parts {
				if part.ReasoningEncryptedContent == "FOREIGN_ENCRYPTED_BLOB" && part.ReasoningItemID == "rs_foreign_1" {
					keptEncrypted = true
				}
				if part.Type == core.PartProviderReplay && part.ProviderReplay != nil && strings.Contains(string(part.ProviderReplay.Raw), "FOREIGN_REPLAY_TOKEN") {
					keptReplay = true
				}
			}
		}
	}
	if !keptEncrypted || !keptReplay {
		t.Fatalf("persisted rows were mutated: keptEncrypted=%v keptReplay=%v", keptEncrypted, keptReplay)
	}
}

func TestAnthropicRefusalAfterPartialTextHandsOverThroughRetry(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		events := []string{
			"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":77,\"output_tokens\":0}}}\n\n",
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"starting to explain\"}}\n\n",
			"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\",\"stop_details\":{\"type\":\"refusal\",\"category\":\"cyber\",\"explanation\":\"cyber safety stop\"}},\"usage\":{\"output_tokens\":12}}\n\n",
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
		}
		for _, chunk := range events {
			_, _ = io.WriteString(w, chunk)
		}
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	anthRaw, err := anthropic.NewAnthropicProviderWithOptions("test-key", "claude-sonnet-4-6", "", anthropic.AnthropicProviderOptions{
		BaseURL: srv.URL,
	})
	must.NoErr(t, err)
	src := WrapWithRetry(keyedProviderWrapper{
		Provider: anthRaw,
		key:      "anthropic",
	}, DefaultRetryConfig())
	dst := mockprovider.NewMockProvider("fallback").AddTextResponse("handled by fallback")

	eng := engine.NewEngine(src, nil)
	var seenRefusal *core.RefusalError
	eng.SetRefusalHandover(func(_ context.Context, provider, model string, refusal *core.RefusalError) (*engine.RefusalHandoverTarget, error) {
		seenRefusal = refusal.Clone()
		return &engine.RefusalHandoverTarget{
			Provider:    dst,
			ProviderKey: "fallback",
			Model:       "fallback-model",
		}, nil
	})

	stream, err := eng.Stream(context.Background(), core.Request{
		Model:    "claude-sonnet-4-6",
		Messages: []core.Message{core.UserText("explain fuzzing")},
	})
	must.NoErr(t, err)
	defer stream.Close()

	var sawDiscard, sawSwitch bool
	var out strings.Builder
	for {
		ev, err := stream.Recv()
		if err == io.EOF {
			break
		}
		must.NoErr(t, err)
		switch ev.Type {
		case core.EventAttemptDiscard:
			sawDiscard = true
			out.Reset()
		case core.EventModelSwitch:
			sawSwitch = true
			if ev.Refusal == nil || ev.Refusal.Type != core.RefusalTypeCyber || ev.Refusal.Code != "refusal" {
				t.Fatalf("unexpected switch refusal: %+v", ev.Refusal)
			}
		case core.EventTextDelta:
			out.WriteString(ev.Text)
		}
	}

	if hits.Load() != 1 {
		t.Fatalf("anthropic hits = %d, want 1 (refusal must never retry)", hits.Load())
	}
	if seenRefusal == nil || seenRefusal.Type != core.RefusalTypeCyber || seenRefusal.Code != "refusal" {
		t.Fatalf("resolver refusal = %+v, want cyber/refusal", seenRefusal)
	}
	if !sawDiscard || !sawSwitch {
		t.Fatalf("sawDiscard=%v sawSwitch=%v, want both true", sawDiscard, sawSwitch)
	}
	if out.String() != "handled by fallback" {
		t.Fatalf("output = %q, want handled by fallback", out.String())
	}
	if len(dst.Requests) != 1 {
		t.Fatalf("fallback requests = %d, want 1", len(dst.Requests))
	}
	for _, msg := range dst.Requests[0].Messages {
		if strings.Contains(core.MessageText(msg), "starting to explain") {
			t.Fatal("discarded partial text from Anthropic leaked into fallback request")
		}
	}
}
