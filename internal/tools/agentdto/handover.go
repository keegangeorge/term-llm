package agentdto

import (
	"context"
	"strings"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
)

// Summary is the compact text used on live and reloaded child cards.
func (h *ModelHandover) Summary() string {
	if h == nil || h.ToModel == "" {
		return ""
	}
	label, target := "refused", h.ToModel
	if h.Refusal != nil && h.Refusal.Type != "" {
		label += " (" + h.Refusal.Type + ")"
	}
	if h.ToProvider != "" {
		target = h.ToProvider + ":" + target
	}
	return label + " → " + target
}

type sessionMessageReader interface {
	GetMessages(ctx context.Context, sessionID string, limit, offset int) ([]session.Message, error)
}

// ModelHandoverFromMarker projects a durable refusal swap marker into the
// parent-visible handover summary. Non-refusal or unsuccessful markers return
// nil, and the provider's detailed refusal message is never copied.
func ModelHandoverFromMarker(marker core.ModelSwapMarker) *ModelHandover {
	if strings.TrimSpace(marker.Strategy) != "refusal" || strings.TrimSpace(marker.Status) != core.ModelSwapSucceeded {
		return nil
	}
	toProvider := strings.TrimSpace(marker.ToProvider)
	toModel := strings.TrimSpace(marker.ToModel)
	if toProvider == "" && toModel == "" {
		return nil
	}
	handover := &ModelHandover{
		FromProvider: strings.TrimSpace(marker.FromProvider),
		FromModel:    strings.TrimSpace(marker.FromModel),
		ToProvider:   toProvider,
		ToModel:      toModel,
		Refusal:      &ModelHandoverRefusal{},
	}
	if marker.Refusal != nil {
		handover.Refusal.Type = strings.TrimSpace(marker.Refusal.Type)
		handover.Refusal.Code = strings.TrimSpace(marker.Refusal.Code)
	}
	return handover
}

// NextMessageSequence returns the next sequence number after any persisted
// messages in sessionID, or 0 when the session is empty or unreadable.
func NextMessageSequence(ctx context.Context, runStore session.AgentRunStore, sessionID string) int {
	if store, ok := runStore.(session.MessageSequenceStore); ok {
		if seq, err := store.MaxMessageSequences(ctx, []string{sessionID}); err == nil {
			return seq[sessionID] + 1
		}
	}
	messages := readChildMessages(ctx, runStore, sessionID)
	maxSeq := -1
	for _, msg := range messages {
		if msg.Sequence > maxSeq {
			maxSeq = msg.Sequence
		}
	}
	return maxSeq + 1
}

// LatestModelHandover derives the refusal handover summary for record's
// relevant run from the durable child session transcript. When minSequence >= 0,
// only messages at or after minSequence are considered for the active run.
func LatestModelHandover(ctx context.Context, runStore session.AgentRunStore, record session.AgentRun, minSequence int) *ModelHandover {
	if runStore == nil || strings.TrimSpace(record.ID) == "" || !record.Started || record.Status == "queued" {
		return nil
	}
	// Only a re-collected continuation without an in-memory sequence fence
	// needs user/assistant rows to distinguish run generations.
	if store, ok := runStore.(session.EventMessageStore); ok {
		if events, err := store.GetEventMessages(ctx, []string{record.ID}); err == nil {
			handover := ModelHandoverFromMessages(events, record.RunGeneration, minSequence)
			if handover == nil || minSequence >= 0 || record.RunGeneration <= 1 {
				return handover
			}
		}
	}
	messages := readChildMessages(ctx, runStore, record.ID)
	return ModelHandoverFromMessages(messages, record.RunGeneration, minSequence)
}

// ModelHandoverFromMessages extracts the latest succeeded refusal swap marker
// from the relevant run slice of a child session's ordered messages.
func ModelHandoverFromMessages(messages []session.Message, runGeneration int64, minSequence int) *ModelHandover {
	if len(messages) == 0 {
		return nil
	}
	start := 0
	if minSequence >= 0 {
		found := false
		for i, msg := range messages {
			if msg.Sequence >= minSequence {
				start, found = i, true
				break
			}
		}
		if !found {
			return nil
		}
	} else {
		messages = generationMessages(messages, runGeneration)
	}
	for i := len(messages) - 1; i >= start; i-- {
		if messages[i].Role != core.RoleEvent {
			continue
		}
		marker, ok := core.ParseModelSwapMarker(messages[i].ToLLMMessage())
		if !ok {
			continue
		}
		if handover := ModelHandoverFromMarker(marker); handover != nil {
			return handover
		}
	}
	return nil
}

func readChildMessages(ctx context.Context, runStore session.AgentRunStore, sessionID string) []session.Message {
	if runStore == nil || strings.TrimSpace(sessionID) == "" {
		return nil
	}
	reader, ok := runStore.(sessionMessageReader)
	if !ok {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	dbCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	messages, err := reader.GetMessages(dbCtx, sessionID, 0, 0)
	if err != nil {
		return nil
	}
	return messages
}

// generationMessages bounds both ends of a restored receipt's run. Legacy
// receipts and continuations with a skipped (queued) generation use the last
// available run. Older transcripts keep TurnIndex at zero even on new runs.
func generationMessages(messages []session.Message, generation int64) []session.Message {
	start, lastTurn := 0, -1
	var run int64
	for i, msg := range messages {
		if !isRunOpeningUser(msg) {
			continue
		}
		if msg.TurnIndex == lastTurn && (lastTurn != 0 || followsToolTurn(messages, i)) {
			continue // mid-run steering, not a new continuation
		}
		if generation > 0 && run == generation {
			return messages[start:i]
		}
		run++
		start, lastTurn = i, msg.TurnIndex
	}
	return messages[start:]
}

func isRunOpeningUser(msg session.Message) bool {
	if msg.Role != core.RoleUser || !session.IsBranchableMessage(msg) {
		return false
	}
	if core.HasPartType(msg.Parts, core.PartJobNotification) {
		return false
	}
	for _, part := range msg.Parts {
		if part.Compaction != nil {
			return false
		}
	}
	return true
}

func followsToolTurn(messages []session.Message, idx int) bool {
	for i := idx - 1; i >= 0; i-- {
		switch messages[i].Role {
		case core.RoleEvent:
			continue
		case core.RoleTool:
			return true
		case core.RoleAssistant:
			return core.HasPartType(messages[i].Parts, core.PartToolCall)
		default:
			return false
		}
	}
	return false
}
