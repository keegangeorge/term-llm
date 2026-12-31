package modelswap

import (
	"slices"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/session"
)

// IdleBoundaryPrefix identifies switches applied between turns.
const IdleBoundaryPrefix = "idle_"

// IsMarker reports whether msg records a switch.
func IsMarker(msg core.Message) bool {
	_, ok := core.ParseModelSwapMarker(msg)
	return ok
}

// DropUnanswered removes trailing user messages that never got a reply: those
// that incoming retries by client ID, and anonymous ones up to the last
// in-turn switch. A switch between turns doesn't identify the preceding prompt.
// Markers always stay; a retried prompt then follows its earlier switch.
func DropUnanswered(history, incoming []core.Message) ([]core.Message, bool) {
	retried := make(map[string]bool, len(incoming))
	for _, msg := range incoming {
		if id := strings.TrimSpace(msg.ClientMessageID); id != "" {
			retried[id] = true
		}
	}
	end := len(history)
	var markers []core.Message
	inTurnSwitch, dropped := false, false
	for ; end > 0; end-- {
		msg := history[end-1]
		if marker, ok := core.ParseModelSwapMarker(msg); ok {
			markers = append([]core.Message{msg}, markers...)
			inTurnSwitch = inTurnSwitch || !strings.HasPrefix(marker.BoundaryID, IdleBoundaryPrefix)
			continue
		}
		id := strings.TrimSpace(msg.ClientMessageID)
		if msg.Role != core.RoleUser || !retried[id] && (id != "" || inTurnSwitch) {
			break
		}
		dropped = true
	}
	if !dropped {
		return history, false
	}
	return append(append(make([]core.Message, 0, end+len(markers)), history[:end]...), markers...), true
}

type markerAnchor struct {
	turn, offset int // user prompts before it, and assistant/tool rows since the last one
	message      core.Message
	applied      bool
}

type replayMarker struct {
	before  int // index of the input row this marker precedes
	message core.Message
}

// KeepMarkers returns the client's replay with its durable switches restored.
// Keep matched switches at their original offsets, and carry applied switches
// forward when the client replaces or omits the rest of the conversation.
func KeepMarkers(rows []session.Message, input []core.Message) []core.Message {
	anchors, prompts, endOffset := replayAnchors(rows)
	if len(anchors) == 0 {
		return input
	}
	cut := shortenedReplayBoundary(input, len(prompts), endOffset)
	markers := make([]replayMarker, 0, len(anchors))
	turn, offset := 0, 0
	place := func(before int, turnEnds bool) {
		for len(anchors) > 0 && anchors[0].turn == turn && (turnEnds || anchors[0].offset <= offset) {
			markers, anchors = append(markers, replayMarker{before, anchors[0].message}), anchors[1:]
		}
	}
	for i, msg := range input {
		switch {
		case isReplayPrompt(msg):
			place(i, true)
			if turn < len(prompts) && prompts[turn] != promptText(msg) {
				return insertReplayMarkers(input, carryAppliedMarkers(markers, anchors, i))
			}
			turn, offset = turn+1, 0
		case (msg.Role == core.RoleAssistant || msg.Role == core.RoleTool) && cut != len(input):
			place(i, false)
			offset++
		}
	}
	if cut < 0 {
		place(len(input), true)
	} else {
		if cut < len(input) {
			place(len(input), false)
		}
		markers = carryAppliedMarkers(markers, anchors, cut)
	}
	return insertReplayMarkers(input, markers)
}

func carryAppliedMarkers(placed []replayMarker, anchors []markerAnchor, before int) []replayMarker {
	if !slices.ContainsFunc(anchors, func(anchor markerAnchor) bool { return anchor.applied }) {
		return placed
	}
	// A shortened replay can have matched switches after its last prompt.
	// Move those just ahead of the carried switches to preserve switch order.
	for i := len(placed) - 1; i >= 0 && placed[i].before > before; i-- {
		placed[i].before = before
	}
	for _, anchor := range anchors {
		if anchor.applied {
			placed = append(placed, replayMarker{before, anchor.message})
		}
	}
	return placed
}

func insertReplayMarkers(input []core.Message, markers []replayMarker) []core.Message {
	if len(markers) == 0 {
		return input
	}
	out := make([]core.Message, 0, len(input)+len(markers))
	toolEnds := replayToolEnds(input)
	blockedThrough := -1
	for i, msg := range input {
		for i > blockedThrough && len(markers) > 0 && markers[0].before <= i {
			out, markers = append(out, markers[0].message), markers[1:]
		}
		out = append(out, msg)
		blockedThrough = max(blockedThrough, toolEnds[i])
	}
	for _, marker := range markers {
		out = append(out, marker.message)
	}
	return out
}

func replayAnchors(rows []session.Message) (anchors []markerAnchor, prompts []string, offset int) {
	for _, row := range rows {
		if row.CompactionTail {
			continue
		}
		msg := row.ToLLMMessage()
		if marker, ok := core.ParseModelSwapMarker(msg); ok {
			applied := marker.Status == "" || marker.Status == core.ModelSwapSucceeded
			anchors = append(anchors, markerAnchor{len(prompts), offset, msg, applied})
		} else if isReplayPrompt(msg) {
			prompts, offset = append(prompts, promptText(msg)), 0
		} else if msg.Role == core.RoleAssistant || msg.Role == core.RoleTool {
			offset++
		}
	}
	return anchors, prompts, offset
}

// A shortened replay has no diverging prompt. Use its last prompt as the
// insertion point, or append the remaining switches if there are no prompts.
func shortenedReplayBoundary(input []core.Message, storedTurns, storedOffset int) int {
	turns, offset, last := 0, 0, len(input)
	for i, msg := range input {
		if isReplayPrompt(msg) {
			turns, offset, last = turns+1, 0, i
		} else if msg.Role == core.RoleAssistant || msg.Role == core.RoleTool {
			offset++
		}
	}
	if turns < storedTurns || turns == storedTurns && offset < storedOffset {
		return last
	}
	return -1
}

// replayToolEnds maps a call row to the last result it must stay together with.
// Walk backwards and consume matches so a reused call ID doesn't span turns.
func replayToolEnds(input []core.Message) []int {
	ends := make([]int, len(input))
	results := make(map[string]int)
	for i := len(input) - 1; i >= 0; i-- {
		for j := len(input[i].Parts) - 1; j >= 0; j-- {
			part := input[i].Parts[j]
			if result := part.ToolResult; result != nil && result.ID != "" {
				results[result.ID] = i
			}
			if call := part.ToolCall; call != nil && call.ID != "" {
				ends[i] = max(ends[i], results[call.ID])
				delete(results, call.ID)
			}
		}
	}
	return ends
}

func isReplayPrompt(msg core.Message) bool { return msg.Role == core.RoleUser && !isBriefing(msg) }

func promptText(msg core.Message) string { return strings.TrimSpace(core.MessageText(msg)) }

func isBriefing(msg core.Message) bool {
	text := core.MessageText(msg)
	return strings.HasPrefix(text, engine.HandoverDocumentPrefix) || engine.IsInternalCompactionSummaryText(text)
}
