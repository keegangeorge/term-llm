package modelswap

import (
	"slices"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
)

func switchTo(model string) core.Message { return switchMarker(model, model, "") }

func switchMarker(model, boundary, status string) core.Message {
	return core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: "old", ToModel: model, BoundaryID: boundary, Status: status})
}

func identified(id, text string) core.Message {
	msg := core.UserText(text)
	msg.ClientMessageID = id
	return msg
}

// labels names markers by target and other messages by text.
func labels(messages []core.Message) []string {
	out := make([]string, 0, len(messages))
	for _, msg := range messages {
		if marker, ok := core.ParseModelSwapMarker(msg); ok {
			out = append(out, "→"+marker.ToModel)
		} else {
			out = append(out, core.MessageText(msg))
		}
	}
	return out
}

func TestDropUnanswered(t *testing.T) {
	answered := []core.Message{core.UserText("q"), core.AssistantText("a")}
	for _, tc := range []struct {
		name     string
		tail     []core.Message
		incoming core.Message
		want     []string
	}{
		{"anonymous draft", []core.Message{core.UserText("draft")}, core.UserText("next"), []string{"q", "a"}},
		{"anonymous prompt of a failed switch", []core.Message{core.UserText("asked"), switchTo("b")}, core.UserText("next"), []string{"q", "a", "asked", "→b"}},
		{"anonymous retry after idle switches", []core.Message{core.UserText("retry"), switchMarker("voice", IdleBoundaryPrefix+"1", core.ModelSwapSucceeded), switchMarker("effort", IdleBoundaryPrefix+"2", core.ModelSwapSucceeded)}, core.UserText("retry"), []string{"q", "a", "→voice", "→effort"}},
		{"idle switch after an in-turn switch", []core.Message{core.UserText("asked"), switchTo("b"), switchMarker("voice", IdleBoundaryPrefix+"1", core.ModelSwapSucceeded)}, core.UserText("next"), []string{"q", "a", "asked", "→b", "→voice"}},
		{"retry of a cancelled switch", []core.Message{identified("1", "asked"), switchTo("b")}, identified("1", "asked"), []string{"q", "a", "→b"}},
		{"another prompt after a cancelled switch", []core.Message{identified("1", "asked"), switchTo("b")}, identified("2", "next"), []string{"q", "a", "asked", "→b"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tail := append(slices.Clone(answered), tc.tail...)
			got, dropped := DropUnanswered(tail, []core.Message{tc.incoming})
			if !slices.Equal(labels(got), tc.want) || dropped != (len(got) < len(tail)) {
				t.Fatalf("history = %q, dropped %v; want %q", labels(got), dropped, tc.want)
			}
		})
	}
}

func TestKeepMarkers(t *testing.T) {
	var rows []session.Message
	for _, msg := range []core.Message{
		switchTo("voice"), core.UserText("one"), switchTo("b"), core.AssistantText("first"),
		core.UserText("two"), core.AssistantText("partial"), switchTo("c"), core.AssistantText("second"),
	} {
		rows = append(rows, *session.NewMessage("s", msg, len(rows)))
	}
	for _, tc := range []struct {
		name  string
		input []core.Message
		want  []string
	}{
		{"whole conversation", []core.Message{core.SystemText("sys"), core.UserText("one"), core.AssistantText("first"), core.UserText("two"), core.AssistantText("partial"), core.AssistantText("second"), core.UserText("three")},
			[]string{"sys", "→voice", "one", "→b", "first", "two", "partial", "→c", "second", "three"}},
		{"joined replies", []core.Message{core.UserText("one"), core.AssistantText("first"), core.UserText("two"), core.AssistantText("partialsecond"), core.UserText("three")},
			[]string{"→voice", "one", "→b", "first", "two", "partialsecond", "→c", "three"}},
		{"edited second prompt", []core.Message{core.UserText("one"), core.AssistantText("first"), core.UserText("other")},
			[]string{"→voice", "one", "→b", "first", "→c", "other"}},
		{"compacted replay", []core.Message{core.UserText("Summary: one; two"), core.AssistantText("Understood"), core.UserText("next")},
			[]string{"→voice", "→b", "→c", "Summary: one; two", "Understood", "next"}},
		{"short replay", []core.Message{core.UserText("one"), core.AssistantText("first")},
			[]string{"→voice", "→b", "→c", "one", "first"}},
		{"short final turn", []core.Message{core.UserText("one"), core.AssistantText("first"), core.UserText("two")},
			[]string{"→voice", "one", "→b", "first", "→c", "two"}},
		{"no user prompt", []core.Message{core.SystemText("sys"), core.AssistantText("summary")},
			[]string{"sys", "summary", "→voice", "→b", "→c"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := labels(KeepMarkers(rows, tc.input)); !slices.Equal(got, tc.want) {
				t.Fatalf("messages = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestKeepMarkersDropsOnlyAbandonedSwitchesAfterDivergence(t *testing.T) {
	var rows []session.Message
	for _, msg := range []core.Message{
		core.UserText("matched"), switchMarker("matched failure", "one", core.ModelSwapFailed), core.AssistantText("answer"),
		core.UserText("replaced"), switchMarker("applied", "two", core.ModelSwapSucceeded),
		switchMarker("failed", "three", core.ModelSwapFailed), switchMarker("cancelled", "four", core.ModelSwapCancelled),
		switchMarker("interrupted", "five", core.ModelSwapInterrupted), switchMarker("started", "six", core.ModelSwapStarted),
		switchTo("legacy"),
	} {
		rows = append(rows, *session.NewMessage("s", msg, len(rows)))
	}
	for _, tc := range []struct {
		name  string
		input []core.Message
		want  []string
	}{
		{"replace", []core.Message{core.UserText("matched"), core.AssistantText("answer"), core.UserText("new")}, []string{"matched", "→matched failure", "answer", "→applied", "→legacy", "new"}},
		{"truncate", []core.Message{core.UserText("matched"), core.AssistantText("answer")}, []string{"→matched failure", "→applied", "→legacy", "matched", "answer"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := labels(KeepMarkers(rows, tc.input)); !slices.Equal(got, tc.want) {
				t.Fatalf("messages = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestKeepMarkersDoesNotSplitToolExchange(t *testing.T) {
	prompt := core.UserText("use tools")
	calls := core.Message{Role: core.RoleAssistant, Parts: []core.Part{
		{Type: core.PartToolCall, ToolCall: &core.ToolCall{ID: "a", Name: "read"}},
		{Type: core.PartToolCall, ToolCall: &core.ToolCall{ID: "b", Name: "read"}},
	}}
	a := core.ToolResultMessage("a", "read", "first result", nil)
	b := core.ToolResultMessage("b", "read", "second result", nil)
	answer := core.AssistantText("done")
	var rows []session.Message
	for _, msg := range []core.Message{prompt, calls, switchTo("one"), a, switchTo("two"), b, answer} {
		rows = append(rows, *session.NewMessage("s", msg, len(rows)))
	}
	got := KeepMarkers(rows, []core.Message{prompt, calls, a, b, answer})
	roles := []core.Role{core.RoleUser, core.RoleAssistant, core.RoleTool, core.RoleTool, core.RoleEvent, core.RoleEvent, core.RoleAssistant}
	if len(got) != len(roles) {
		t.Fatalf("messages = %+v", got)
	}
	for i, role := range roles {
		if got[i].Role != role {
			t.Fatalf("row %d has role %s, want %s: %+v", i, got[i].Role, role, got)
		}
	}
	if got := labels(got[4:6]); !slices.Equal(got, []string{"→one", "→two"}) {
		t.Fatalf("switch order = %q", got)
	}
}
