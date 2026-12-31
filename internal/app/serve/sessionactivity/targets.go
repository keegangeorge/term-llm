package sessionactivity

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/term-llm/term-llm/internal/formatutil"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/tools/agentdto"
	"github.com/term-llm/term-llm/internal/tools/agentwait"
)

// maxResultTargets bounds the children linked from one lifecycle result.
const maxResultTargets = 8

// AgentTarget is point-in-time, metadata-only presentation for one child
// named by a persisted wait_agent, continue_agent or cancel_agent receipt. Fields are
// allowlisted from that receipt: never output, errors, prompts or a live
// lookup, so a later relabel cannot repaint history.
type AgentTarget struct {
	AgentID                 string                  `json:"agent_id"`
	Handle                  string                  `json:"handle,omitempty"`
	Label                   string                  `json:"label,omitempty"`
	AgentName               string                  `json:"agent_name,omitempty"`
	RunGeneration           int64                   `json:"run_generation,omitempty"`
	InterventionDisposition string                  `json:"intervention_disposition,omitempty"`
	ModelHandover           *agentdto.ModelHandover `json:"model_handover,omitempty"`
}

// ResultTargets keeps the receipt's original order of children that validate
// as the parent's own; validate returns "" for any other ID. Results that are
// not lifecycle receipts, or name no such child, project nothing.
func ResultTargets(name, content string, validate func(id string) string) ([]string, []AgentTarget) {
	if name != agentwait.WaitToolName && name != agentwait.ContinueToolName && name != agentwait.CancelToolName {
		return nil, nil
	}
	type receipt struct {
		AgentTarget
		SessionID string `json:"session_id"`
	}
	var results []receipt
	if name == agentwait.WaitToolName {
		if json.Unmarshal([]byte(content), &results) != nil {
			return nil, nil
		}
	} else {
		var result receipt
		if json.Unmarshal([]byte(content), &result) != nil {
			return nil, nil
		}
		results = append(results, result)
	}
	ids := make([]string, 0, min(len(results), maxResultTargets))
	targets := make([]AgentTarget, 0, cap(ids))
	for _, result := range results {
		id := strings.TrimSpace(result.SessionID)
		if id == "" {
			id = strings.TrimSpace(result.AgentID)
		}
		id = validate(id)
		if id == "" || slices.Contains(ids, id) {
			continue
		}
		ids = append(ids, id)
		target := AgentTarget{AgentID: id, Label: formatutil.NormalizeDisplayLabel(result.Label), RunGeneration: max(result.RunGeneration, 0)}
		if session.ValidAgentHandle(result.Handle) {
			target.Handle = result.Handle
		}
		target.ModelHandover = boundedHandover(result.ModelHandover)
		target.AgentName = boundedText(strings.TrimSpace(result.AgentName), 256)
		switch result.InterventionDisposition {
		case agentdto.InterventionQueued, agentdto.InterventionConsumed, agentdto.InterventionUndelivered, agentdto.InterventionMixed:
			target.InterventionDisposition = result.InterventionDisposition
		}
		targets = append(targets, target)
		if len(ids) == maxResultTargets {
			break
		}
	}
	if len(ids) == 0 {
		return nil, nil
	}
	return ids, targets
}

// boundedText cuts value to at most maxBytes on a rune boundary.
func boundedText(value string, maxBytes int) string {
	if len(value) <= maxBytes {
		return value
	}
	end := maxBytes
	for end > 0 && !utf8.RuneStart(value[end]) {
		end--
	}
	return value[:end] + "…"
}

// ChildAssignments reads every delegated run of one parent in a single
// batched query; the parent filter is the authorization boundary.
func ChildAssignments(ctx context.Context, store session.Store, parentID string) map[string]session.AgentRun {
	runs := session.AsAgentRunStore(store)
	if runs == nil {
		return nil
	}
	list, err := runs.ListAgentRuns(ctx, parentID)
	if err != nil {
		return nil
	}
	out := make(map[string]session.AgentRun, len(list))
	for _, run := range list {
		if run.ParentSessionID == parentID {
			run.Label = formatutil.NormalizeDisplayLabel(run.Label)
			out[run.ID] = run
		}
	}
	return out
}

func boundedHandover(h *agentdto.ModelHandover) *agentdto.ModelHandover {
	if h == nil || h.ToModel == "" {
		return nil
	}
	h.FromModel, h.ToModel = boundedText(h.FromModel, 256), boundedText(h.ToModel, 256)
	h.FromProvider, h.ToProvider = boundedText(h.FromProvider, 256), boundedText(h.ToProvider, 256)
	if r := h.Refusal; r != nil {
		r.Type, r.Code = boundedText(r.Type, 64), boundedText(r.Code, 128)
	}
	return h
}

// ChildHandovers projects the effective switch even before the parent collects
// a receipt, or when that receipt isn't in the loaded transcript window.
func ChildHandovers(ctx context.Context, store session.Store, children []session.SessionSummary) map[string]*agentdto.ModelHandover {
	reader, ok := session.AsAgentRunStore(store).(session.EventMessageStore)
	if !ok || len(children) == 0 {
		return nil
	}
	ids := make([]string, len(children))
	for i, child := range children {
		ids[i] = child.ID
	}
	events, err := reader.GetEventMessages(ctx, ids)
	if err != nil {
		return nil
	}
	out := make(map[string]*agentdto.ModelHandover)
	for _, row := range events {
		marker, ok := core.ParseModelSwapMarker(row.ToLLMMessage())
		if !ok || marker.Status != "" && marker.Status != core.ModelSwapSucceeded {
			continue
		}
		if h := agentdto.ModelHandoverFromMarker(marker); h != nil {
			out[row.SessionID] = h
		} else if marker.FromProvider != marker.ToProvider || marker.FromModel != marker.ToModel {
			delete(out, row.SessionID)
		}
	}
	return out
}
