package modelswap

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
)

func TestRespondedCountsReasoningButVisibleOutputDoesNot(t *testing.T) {
	for _, tc := range []struct {
		name               string
		ev                 core.Event
		responded, visible bool
	}{
		{"reasoning", core.Event{Type: core.EventReasoningDelta, Text: "thinking"}, true, false},
		{"text", core.Event{Type: core.EventTextDelta, Text: "answer"}, true, true},
		{"empty text", core.Event{Type: core.EventTextDelta}, false, false},
		{"tool call", core.Event{Type: core.EventToolCall}, true, true},
		{"usage", core.Event{Type: core.EventUsage}, false, false},
	} {
		if got := Responded(tc.ev); got != tc.responded {
			t.Errorf("%s: Responded = %v, want %v", tc.name, got, tc.responded)
		}
		// Reasoning must not block a handover fallback after a later failure.
		if got := VisibleOutput(tc.ev); got != tc.visible {
			t.Errorf("%s: VisibleOutput = %v, want %v", tc.name, got, tc.visible)
		}
	}
}

func TestStoppedIsCancellationOrDeadlineOnly(t *testing.T) {
	if !Stopped(fmt.Errorf("run: %w", context.Canceled)) || !Stopped(context.DeadlineExceeded) {
		t.Fatal("wrapped cancellation and deadlines must count as a stop")
	}
	if Stopped(errors.New("400 invalid_request")) || Stopped(nil) {
		t.Fatal("provider failures are not stops")
	}
}

func TestDropUnansweredKeepsSwitchHistory(t *testing.T) {
	user := func(id string) core.Message {
		msg := core.UserText("question " + id)
		msg.ClientMessageID = id
		return msg
	}
	marker := core.ModelSwapEventMessage(core.ModelSwapMarker{FromModel: "a", ToModel: "b", Status: core.ModelSwapCancelled})
	history := []core.Message{user("one"), core.AssistantText("reply"), user("two"), marker}

	got, dropped := DropUnanswered(history, []core.Message{user("two")})
	if !dropped || len(got) != 3 || got[1].Role != core.RoleAssistant || got[2].Role != core.RoleEvent {
		t.Fatalf("retry kept the unanswered message or lost the switch: %+v", got)
	}
	if got, dropped := DropUnanswered(history, []core.Message{user("three")}); dropped || len(got) != len(history) {
		t.Fatalf("a new message dropped an earlier one: %+v", got)
	}
}

func TestSwitchIsScopedToItsSession(t *testing.T) {
	ctx := WithSwitch(context.Background(), NewSwitch("parent", core.ModelSwapMarker{}))
	if FromContext(ctx, "parent") == nil || FromContext(ctx, "child") != nil {
		t.Fatal("a child session must not inherit its parent's switch")
	}
}
