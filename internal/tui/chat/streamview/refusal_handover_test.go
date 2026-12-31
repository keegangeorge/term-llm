package streamview

import (
	"context"
	"sync"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/llm/mockprovider"
	"github.com/term-llm/term-llm/internal/session"
)

func TestActiveRuntimeHandoverConcurrentSafety(t *testing.T) {
	oldProvider := mockprovider.NewMockProvider("old")
	newProvider := mockprovider.NewMockProvider("new")
	active := NewActiveRuntime(oldProvider, "openai", "gpt-6.3-astra", "/tmp")

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for range 50 {
			active.ApplyHandover(engine.RuntimeSwitch{
				TargetProvider: newProvider, Provider: "anthropic", Model: "claude-sonnet-4-6",
				Refusal: &core.RefusalError{Type: core.RefusalTypeCyber},
			})
		}
	}()
	go func() {
		defer wg.Done()
		for range 50 {
			_ = active.ModelName()
			_ = active.CaptureProvider()
		}
	}()
	wg.Wait()

	if got := active.ModelName(); got != "claude-sonnet-4-6" {
		t.Fatalf("ModelName = %q, want claude-sonnet-4-6", got)
	}
	if ctx := active.CaptureProvider(); ctx.ProviderKey != "anthropic" || ctx.Model != "claude-sonnet-4-6" {
		t.Fatalf("CaptureProvider = %+v", ctx)
	}
}

func TestHandoverQueueGenerationFiltering(t *testing.T) {
	var q HandoverQueue
	q.Push(PendingHandover{Generation: 1, SessionID: "s1", Change: engine.RuntimeSwitch{Model: "stale"}})
	q.Push(PendingHandover{Generation: 2, SessionID: "s1", Change: engine.RuntimeSwitch{Model: "current"}})
	q.Push(PendingHandover{Generation: 3, SessionID: "s1", Change: engine.RuntimeSwitch{Model: "future"}})
	q.DiscardBefore(2)

	next, ok := q.TakeNext(2)
	if !ok || next.Change.Model != "current" {
		t.Fatalf("TakeNext(2) = (%+v, %v), want current", next, ok)
	}
	if all := q.TakeAll(3); len(all) != 1 || all[0].Change.Model != "future" {
		t.Fatalf("TakeAll(3) = %+v, want future", all)
	}

}

func TestAppendUniqueRefusalMarkerAndPredicate(t *testing.T) {
	change := engine.RuntimeSwitch{
		PreviousProvider: "openai", PreviousModel: "gpt-6.3-astra",
		Provider: "anthropic", Model: "claude-sonnet-4-6",
		BoundaryID: "run-1:model-switch:1",
		Refusal:    &core.RefusalError{Type: core.RefusalTypeCyber, Code: "cyber_policy", Explanation: "blocked"},
	}
	var msgs []session.Message
	msgs = AppendUniqueRefusalMarker(msgs, "s1", change, "openai", nil)
	msgs = AppendUniqueRefusalMarker(msgs, "s1", change, "openai", nil)
	if len(msgs) != 1 {
		t.Fatalf("deduped markers = %d, want 1", len(msgs))
	}
	if !IsRefusalHandoverMessage(msgs[0]) || !HasRefusalMarker(msgs, change.BoundaryID) {
		t.Fatalf("marker helpers failed for %+v", msgs[0])
	}
	manual := *session.NewMessage("s1", core.ModelSwapEventMessage(core.ModelSwapMarker{
		FromProvider: "openai", FromModel: "a", ToProvider: "anthropic", ToModel: "b",
	}), 0)
	if IsRefusalHandoverMessage(manual) {
		t.Fatal("ordinary model switch matched refusal predicate")
	}
	_ = context.Background()
}
