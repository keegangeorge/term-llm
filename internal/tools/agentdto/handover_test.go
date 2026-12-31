package agentdto

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
)

func TestModelHandoverFromMarker(t *testing.T) {
	t.Parallel()
	const secretDetail = "Flagged by provider internal cybersecurity filter: detailed explanation"
	tests := []struct {
		name     string
		marker   core.ModelSwapMarker
		want     *ModelHandover
		wantJSON string
	}{
		{
			name: "cyber refusal strips detailed message",
			marker: core.ModelSwapMarker{
				Type: core.ModelSwapEventType, Strategy: "refusal", Status: core.ModelSwapSucceeded,
				FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-medium",
				ToProvider: "claude-bin", ToModel: "opus-max",
				Refusal: &core.RefusalDetails{Type: "cyber", Code: "cyber_policy", Message: secretDetail},
			},
			want: &ModelHandover{
				FromProvider: "chatgpt", FromModel: "gpt-6.2-sol-medium",
				ToProvider: "claude-bin", ToModel: "opus-max",
				Refusal: &ModelHandoverRefusal{Type: "cyber", Code: "cyber_policy"},
			},
			wantJSON: `{"from_provider":"chatgpt","from_model":"gpt-6.2-sol-medium","to_provider":"claude-bin","to_model":"opus-max","refusal":{"type":"cyber","code":"cyber_policy"}}`,
		},
		{
			name: "type only omits code",
			marker: core.ModelSwapMarker{
				Type: core.ModelSwapEventType, Strategy: "refusal", Status: core.ModelSwapSucceeded,
				FromProvider: "anthropic", FromModel: "claude-sonnet",
				ToProvider: "grok", ToModel: "grok-4.7-high",
				Refusal: &core.RefusalDetails{Type: "cyber", Message: secretDetail},
			},
			want: &ModelHandover{
				FromProvider: "anthropic", FromModel: "claude-sonnet",
				ToProvider: "grok", ToModel: "grok-4.7-high",
				Refusal: &ModelHandoverRefusal{Type: "cyber"},
			},
			wantJSON: `{"from_provider":"anthropic","from_model":"claude-sonnet","to_provider":"grok","to_model":"grok-4.7-high","refusal":{"type":"cyber"}}`,
		},
		{
			name: "empty refusal type and code keeps empty refusal object without message",
			marker: core.ModelSwapMarker{
				Type: core.ModelSwapEventType, Strategy: "refusal", Status: core.ModelSwapSucceeded,
				FromProvider: "anthropic", FromModel: "claude-sonnet",
				ToProvider: "grok", ToModel: "grok-4.7-high",
				Refusal: &core.RefusalDetails{Message: secretDetail},
			},
			want: &ModelHandover{
				FromProvider: "anthropic", FromModel: "claude-sonnet",
				ToProvider: "grok", ToModel: "grok-4.7-high",
				Refusal: &ModelHandoverRefusal{},
			},
			wantJSON: `{"from_provider":"anthropic","from_model":"claude-sonnet","to_provider":"grok","to_model":"grok-4.7-high","refusal":{}}`,
		},
		{
			name: "non-refusal switch ignored",
			marker: core.ModelSwapMarker{
				Type: core.ModelSwapEventType, Strategy: "handover", Status: core.ModelSwapSucceeded,
				FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
				ToProvider: "claude-bin", ToModel: "opus-max",
			},
			want: nil,
		},
		{
			name: "failed refusal switch ignored",
			marker: core.ModelSwapMarker{
				Type: core.ModelSwapEventType, Strategy: "refusal", Status: core.ModelSwapFailed,
				FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
				ToProvider: "claude-bin", ToModel: "opus-max",
				Refusal: &core.RefusalDetails{Type: "cyber", Code: "cyber_policy"},
			},
			want: nil,
		},
		{
			name: "started refusal switch ignored",
			marker: core.ModelSwapMarker{
				Type: core.ModelSwapEventType, Strategy: "refusal", Status: core.ModelSwapStarted,
				FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
				ToProvider: "claude-bin", ToModel: "opus-max",
				Refusal: &core.RefusalDetails{Type: "cyber"},
			},
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := ModelHandoverFromMarker(tt.marker)
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %#v, want %#v", got, tt.want)
			}
			if tt.want == nil {
				return
			}
			raw, err := json.Marshal(got)
			must.NoErr(t, err)
			if string(raw) != tt.wantJSON {
				t.Fatalf("json = %s, want %s", raw, tt.wantJSON)
			}
			if strings.Contains(string(raw), "message") || strings.Contains(string(raw), secretDetail) {
				t.Fatalf("provider detailed message leaked into JSON: %s", raw)
			}
		})
	}
}

func TestModelHandoverFromMessagesScopesToRelevantRun(t *testing.T) {
	t.Parallel()
	msg := func(seq, turn int, m core.Message) session.Message {
		row := *session.NewMessage("child", m, seq)
		row.TurnIndex = turn
		return row
	}
	refusalEvent := func(seq, turn int, fromProv, fromModel, toProv, toModel, typ, code string) session.Message {
		return msg(seq, turn, core.ModelSwapEventMessage(core.ModelSwapMarker{
			Strategy: "refusal", Status: core.ModelSwapSucceeded,
			FromProvider: fromProv, FromModel: fromModel,
			ToProvider: toProv, ToModel: toModel,
			Refusal: &core.RefusalDetails{Type: typ, Code: code, Message: "do not expose"},
		}))
	}
	effortEvent := func(seq, turn int) session.Message {
		return msg(seq, turn, core.ModelSwapEventMessage(core.ModelSwapMarker{
			Status: core.ModelSwapSucceeded, FromProvider: "claude-bin", FromModel: "opus-max",
			ToProvider: "claude-bin", ToModel: "opus-max", ToEffort: "max",
		}))
	}
	want1 := &ModelHandover{
		FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
		ToProvider: "claude-bin", ToModel: "opus-max",
		Refusal: &ModelHandoverRefusal{Type: "cyber", Code: "cyber_policy"},
	}
	want2 := &ModelHandover{
		FromProvider: "claude-bin", FromModel: "opus-max",
		ToProvider: "grok", ToModel: "grok-4.7-high",
		Refusal: &ModelHandoverRefusal{Type: "policy", Code: "invalid_prompt"},
	}
	compactionTailUser := msg(5, 0, core.UserText("retained prompt"))
	compactionTailUser.CompactionTail = true
	toolCallAssistant := msg(2, 0, core.Message{Role: core.RoleAssistant, Parts: []core.Part{{Type: core.PartToolCall, ToolCall: &core.ToolCall{ID: "c1", Name: "read_file"}}}})

	tests := []struct {
		name     string
		messages []session.Message
		gen      int64
		minSeq   int
		want     *ModelHandover
	}{
		{
			name: "gen1 single refusal",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("done")),
			},
			gen: 1, minSeq: -1, want: want1,
		},
		{
			name: "gen1 refusal followed by mid-run steering and effort switch",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				toolCallAssistant,
				msg(3, 0, core.ToolResultMessage("c1", "read_file", "ok", nil)),
				msg(4, 0, core.UserText("steer mid-run")),
				effortEvent(5, 0),
				msg(6, 0, core.AssistantText("done")),
			},
			gen: 1, minSeq: -1, want: want1,
		},
		{
			name: "gen1 refusal followed by child lifecycle barrier turn",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("spawned grandchild")),
				msg(3, 1, core.GoalSteeringText("All subagents finished.")),
				msg(4, 1, core.AssistantText("final")),
			},
			gen: 1, minSeq: -1, want: want1,
		},
		{
			name: "gen1 refusal followed by auto-compaction",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("step 1")),
				msg(3, 0, core.UserText("[Context Compaction]\nsummary")),
				msg(4, 0, core.AssistantText("ack")),
				compactionTailUser,
				msg(6, 0, core.AssistantText("done")),
			},
			gen: 1, minSeq: -1, want: want1,
		},
		{
			name: "gen2 clean continuation does not leak gen1 refusal",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("done 1")),
				msg(3, 1, core.UserText("continue task 2")),
				msg(4, 1, core.AssistantText("done 2")),
			},
			gen: 2, minSeq: -1, want: nil,
		},
		{
			name: "gen2 refusal returns gen2 handover even with gen2 steering",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("done 1")),
				msg(3, 1, core.UserText("continue task 2")),
				refusalEvent(4, 1, "claude-bin", "opus-max", "grok", "grok-4.7-high", "policy", "invalid_prompt"),
				msg(5, 1, core.UserText("steer gen2")),
				msg(6, 1, core.AssistantText("done 2")),
			},
			gen: 2, minSeq: -1, want: want2,
		},
		{
			name: "gen2 clean continuation with flat turn index zero does not leak gen1 refusal",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("done 1")),
				msg(3, 0, core.UserText("continue task 2")),
				msg(4, 0, core.AssistantText("done 2")),
			},
			gen: 2, minSeq: -1, want: nil,
		},
		{
			name: "gen2 started after cancelled queued gen1 with tool steering keeps refusal",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 2")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				toolCallAssistant,
				msg(3, 0, core.ToolResultMessage("c1", "read_file", "ok", nil)),
				msg(4, 0, core.UserText("steer mid-tool")),
				msg(5, 0, core.AssistantText("done 2")),
			},
			gen: 2, minSeq: -1, want: want1,
		},
		{
			name: "minSeq excludes gen1 marker while gen2 has not written yet",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("done 1")),
			},
			gen: 2, minSeq: 3, want: nil,
		},
		{
			name: "minSeq finds gen2 marker once written",
			messages: []session.Message{
				msg(0, 0, core.UserText("task 1")),
				refusalEvent(1, 0, "chatgpt", "gpt-6.2-sol", "claude-bin", "opus-max", "cyber", "cyber_policy"),
				msg(2, 0, core.AssistantText("done 1")),
				msg(3, 1, core.UserText("task 2")),
				refusalEvent(4, 1, "claude-bin", "opus-max", "grok", "grok-4.7-high", "policy", "invalid_prompt"),
			},
			gen: 2, minSeq: 3, want: want2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := ModelHandoverFromMessages(tt.messages, tt.gen, tt.minSeq)
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestLatestModelHandoverIgnoresQueuedOrUnstarted(t *testing.T) {
	ctx := context.Background()
	store := sessiontest.New(t)
	must.NoErr(t, store.Create(ctx, &session.Session{ID: "child", Provider: "claude-bin", Model: "opus-max"}))
	marker := core.ModelSwapEventMessage(core.ModelSwapMarker{
		Strategy: "refusal", Status: core.ModelSwapSucceeded,
		FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
		ToProvider: "claude-bin", ToModel: "opus-max",
		Refusal: &core.RefusalDetails{Type: "cyber", Code: "cyber_policy", Message: "secret"},
	})
	must.NoErr(t, store.AddMessage(ctx, "child", session.NewMessage("child", core.UserText("prompt"), -1)))
	must.NoErr(t, store.AddMessage(ctx, "child", session.NewMessage("child", marker, -1)))

	if got := LatestModelHandover(ctx, store, session.AgentRun{ID: "child", Started: false, Status: "queued", RunGeneration: 1}, -1); got != nil {
		t.Fatalf("unstarted run handover = %#v, want nil", got)
	}
	if got := LatestModelHandover(ctx, store, session.AgentRun{ID: "child", Started: true, Status: "queued", RunGeneration: 2}, -1); got != nil {
		t.Fatalf("queued continuation handover = %#v, want nil", got)
	}
	if got := NextMessageSequence(ctx, store, "child"); got != 2 {
		t.Fatalf("NextMessageSequence = %d, want 2", got)
	}
}
