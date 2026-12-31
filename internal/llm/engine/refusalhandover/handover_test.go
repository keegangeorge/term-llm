package refusalhandover

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
)

func TestStripProviderReplayPreservesVisibleTextAndToolsWithoutMutatingInput(t *testing.T) {
	replayRaw := json.RawMessage(`{"type":"reasoning","id":"rs_1","encrypted_content":"enc_secret"}`)
	orig := []core.Message{
		core.UserText("inspect"),
		{
			Role: core.RoleAssistant,
			Parts: []core.Part{
				{
					Type:                      core.PartText,
					Text:                      "Running tool",
					ReasoningContent:          "Thinking summary",
					ReasoningKind:             core.ReasoningKindSummary,
					ReasoningItemID:           "rs_1",
					ReasoningEncryptedContent: "enc_secret",
				},
				{
					Type:                      core.PartText,
					ReasoningKind:             core.ReasoningKindEncrypted,
					ReasoningItemID:           "rs_2",
					ReasoningEncryptedContent: "enc_only",
				},
				{
					Type: core.PartToolCall,
					ToolCall: &core.ToolCall{
						ID:         "call_1",
						Name:       "shell",
						Arguments:  json.RawMessage(`{"cmd":"ls"}`),
						ThoughtSig: []byte("sig"),
					},
				},
				{
					Type:           core.PartProviderReplay,
					ProviderReplay: &core.ProviderReplayItem{Raw: replayRaw},
				},
			},
		},
		{
			Role: core.RoleTool,
			Parts: []core.Part{{
				Type: core.PartToolResult,
				ToolResult: &core.ToolResult{
					ID:         "call_1",
					Name:       "shell",
					Content:    "a.go",
					ThoughtSig: []byte("sig"),
				},
			}},
		},
		{
			// Replay-only assistant turn becomes empty and is dropped.
			Role: core.RoleAssistant,
			Parts: []core.Part{{
				Type:           core.PartProviderReplay,
				ProviderReplay: &core.ProviderReplayItem{Raw: json.RawMessage(`{"type":"web_search_call","id":"ws_1"}`)},
			}},
		},
	}

	got := StripProviderReplay(orig)

	// Input must remain completely untouched (stored rows keep replay items).
	if len(orig[1].Parts) != 4 || orig[1].Parts[0].ReasoningEncryptedContent != "enc_secret" || orig[1].Parts[2].ToolCall.ThoughtSig == nil {
		t.Fatalf("input mutated: %+v", orig[1].Parts)
	}
	if len(orig) != 4 {
		t.Fatalf("input slice mutated: len=%d", len(orig))
	}

	if len(got) != 3 {
		t.Fatalf("stripped len = %d, want 3", len(got))
	}
	asst := got[1]
	if len(asst.Parts) != 2 {
		t.Fatalf("assistant parts = %+v, want 2 (text + tool_call)", asst.Parts)
	}
	if asst.Parts[0].Type != core.PartText || asst.Parts[0].Text != "Running tool" ||
		asst.Parts[0].ReasoningEncryptedContent != "" || asst.Parts[0].ReasoningItemID != "" {
		t.Fatalf("text part = %+v", asst.Parts[0])
	}
	if asst.Parts[1].Type != core.PartToolCall || asst.Parts[1].ToolCall.ID != "call_1" || len(asst.Parts[1].ToolCall.ThoughtSig) != 0 {
		t.Fatalf("tool call part = %+v", asst.Parts[1])
	}
	if got[2].Parts[0].ToolResult.Content != "a.go" || len(got[2].Parts[0].ToolResult.ThoughtSig) != 0 {
		t.Fatalf("tool result part = %+v", got[2].Parts[0])
	}
}

func TestEligibleExclusionsAndReplayUnsafeUnwrapping(t *testing.T) {
	refusal := &core.RefusalError{Provider: "Responses API", Type: core.RefusalTypeCyber, Code: "cyber_policy"}
	wrapped := &corestream.ReplayUnsafeError{Err: refusal}

	if got := Eligible(core.Request{}, wrapped, false, 0, false); got == nil || got.Type != core.RefusalTypeCyber {
		t.Fatalf("expected ReplayUnsafeError refusal to be eligible, got %+v", got)
	}
	if got := Eligible(core.Request{RefusalHandoverUsed: true}, refusal, false, 0, false); got != nil {
		t.Fatal("already-used handover must not be eligible")
	}
	if got := Eligible(core.Request{Persistent: core.NewPersistentTurn()}, refusal, false, 0, false); got != nil {
		t.Fatal("persistent turn must not be eligible")
	}
	if got := Eligible(core.Request{SwarmModel: "openai:gpt-5"}, refusal, false, 0, false); got != nil {
		t.Fatal("swarm launch must not be eligible")
	}
	if got := Eligible(core.Request{Ephemeral: true}, refusal, false, 0, false); got != nil {
		t.Fatal("ephemeral request must not be eligible")
	}
	if got := Eligible(core.Request{}, refusal, true, 0, false); got != nil {
		t.Fatal("compaction request must not be eligible")
	}
	if got := Eligible(core.Request{}, refusal, false, 1, false); got != nil {
		t.Fatal("request with tool call must not be eligible")
	}
	if got := Eligible(core.Request{}, refusal, false, 0, true); got != nil {
		t.Fatal("request with sync tool executed must not be eligible")
	}
	if got := Eligible(core.Request{}, errors.New("boom"), false, 0, false); got != nil {
		t.Fatal("non-refusal error must not be eligible")
	}
}

func TestFormatBuildErrorWrapsBothErrors(t *testing.T) {
	refusal := &core.RefusalError{Provider: "Responses API", Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "blocked"}
	buildErr := errors.New("missing api key")
	combined := FormatBuildError(refusal, buildErr)

	var gotRefusal *core.RefusalError
	if !errors.As(combined, &gotRefusal) || gotRefusal.Code != "cyber_policy" {
		t.Fatalf("combined error does not unwrap refusal: %v", combined)
	}
	if !errors.Is(combined, buildErr) {
		t.Fatalf("combined error does not unwrap build error: %v", combined)
	}
}

func TestApplySearchToolsTransitionsNativeAndExternalSearch(t *testing.T) {
	lookup := func(name string) (core.ToolSpec, bool) {
		return core.ToolSpec{Name: name}, true
	}
	base := []core.ToolSpec{{Name: "read_file"}}

	// Native -> External: injects web_search and read_url.
	req := core.Request{Search: true, Tools: []core.ToolSpec{{Name: "read_file"}, {Name: "dynamic_skill"}}}
	ApplySearchTools(&req, core.Capabilities{ToolCalls: true, NativeWebSearch: false, NativeWebFetch: false}, true, false, base, lookup, nil)
	if !req.Search {
		t.Fatal("req.Search should remain true when ForceExternalSearch is false")
	}
	names := make([]string, 0, len(req.Tools))
	for _, spec := range req.Tools {
		names = append(names, spec.Name)
	}
	want := []string{"read_file", "dynamic_skill", core.WebSearchToolName, core.ReadURLToolName}
	if len(names) != len(want) {
		t.Fatalf("tools = %v, want %v", names, want)
	}
	for i := range want {
		if names[i] != want[i] {
			t.Fatalf("tools = %v, want %v", names, want)
		}
	}

	// External -> Native: strips web_search and read_url.
	ApplySearchTools(&req, core.Capabilities{ToolCalls: true, NativeWebSearch: true, NativeWebFetch: true}, true, false, base, lookup, nil)
	if len(req.Tools) != 2 || req.Tools[0].Name != "read_file" || req.Tools[1].Name != "dynamic_skill" {
		t.Fatalf("tools after native swap = %+v", req.Tools)
	}
}
