package refusalhandover

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/term-llm/term-llm/internal/llm/core"
)

// Target describes the replacement provider and runtime settings built for
// a refusal handover.
type Target struct {
	Provider        core.Provider
	ProviderKey     string
	Model           string
	ReasoningEffort string
	ServiceTier     string
	ServiceTierSet  bool
	Responses       *core.ResponsesOptions
	MaxOutputTokens int
	IndirectVision  *bool
	AutoCompact     *bool
	InputLimit      int
}

// Resolver builds the handover target for a refused request, or returns
// (nil, nil) when no handover is configured for that provider, model, and
// refusal type.
type Resolver func(ctx context.Context, provider, model string, refusal *core.RefusalError) (*Target, error)

// State tracks per-run refusal handover state and the original pre-search
// request settings so search and tool specs can be recomputed after a swap.
type State struct {
	InitialSearch bool
	SearchSpent   bool
	BaseTools     []core.ToolSpec
	// BaseMessageCount, when set, is the caller's count of messages that precede
	// this run. It is lowered by the messages a handover drops from them.
	BaseMessageCount *int
}

// NewState snapshots the caller's initial search flag and tool specs before
// provider-specific search injection mutates req.
func NewState(req core.Request) *State {
	return &State{
		InitialSearch: req.Search,
		BaseTools:     slices.Clone(req.Tools),
	}
}

// MarkSearchSpent records that an initial search turn has completed.
func (s *State) MarkSearchSpent() {
	if s != nil {
		s.SearchSpent = true
	}
}

// Extract returns the *core.RefusalError wrapped in err, or nil.
func Extract(err error) *core.RefusalError {
	if err == nil {
		return nil
	}
	var refusal *core.RefusalError
	if !errors.As(err, &refusal) || refusal == nil {
		return nil
	}
	return refusal
}

// IsRefusal reports whether err wraps a *core.RefusalError.
func IsRefusal(err error) bool {
	return Extract(err) != nil
}

// Eligible checks whether a failed attempt may hand over to another model.
// Excluded cases (persistent turns, /swarm launches, compaction briefs,
// ephemeral helpers, already-used handovers, or requests that already emitted
// tool calls or dispatched synchronous tools) return nil.
func Eligible(req core.Request, cause error, compactionActive bool, toolCalls int, syncToolsExecuted bool) *core.RefusalError {
	if req.RefusalHandoverUsed {
		return nil
	}
	if req.Persistent != nil || req.SwarmModel != "" || compactionActive || req.Ephemeral {
		return nil
	}
	if toolCalls > 0 || syncToolsExecuted {
		return nil
	}
	return Extract(cause)
}

// FormatBuildError returns an error wrapping both the original refusal and the
// target construction failure so callers can inspect either error.
func FormatBuildError(cause, buildErr error) error {
	return fmt.Errorf("%w (refusal handover failed: %w)", cause, buildErr)
}

// ResolvedTargetModel returns the effective model name for target, falling back
// to targetProvider if empty.
func ResolvedTargetModel(target *Target, targetProvider string) string {
	if target != nil {
		if m := strings.TrimSpace(target.Model); m != "" {
			return m
		}
	}
	return strings.TrimSpace(targetProvider)
}

// ApplyTargetToRequest updates req in place with the handover target's model,
// reasoning options, service tier, and a replay-stripped copy of Messages.
func ApplyTargetToRequest(req *core.Request, target *Target, targetModel string, state *State) {
	req.RefusalHandoverUsed = true
	req.Model = targetModel
	req.ReasoningEffort = strings.TrimSpace(target.ReasoningEffort)
	req.ServiceTier = target.ServiceTier
	req.ServiceTierSet = target.ServiceTierSet
	req.Responses = cloneResponsesOptions(target.Responses)
	if target.MaxOutputTokens > 0 {
		req.MaxOutputTokens = target.MaxOutputTokens
	} else if target.MaxOutputTokens < 0 {
		req.MaxOutputTokens = 0
	}
	if state != nil && state.BaseMessageCount != nil {
		before := min(max(*state.BaseMessageCount, 0), len(req.Messages))
		*state.BaseMessageCount = len(StripProviderReplay(req.Messages[:before]))
	}
	req.Messages = StripProviderReplay(req.Messages)
}

// ApplySearchTools recomputes external web_search / read_url injection and
// req.Search for the given provider capabilities. Dynamic non-search tools
// already present in req.Tools are preserved alongside baseTools.
func ApplySearchTools(
	req *core.Request,
	caps core.Capabilities,
	initialSearch bool,
	searchSpent bool,
	baseTools []core.ToolSpec,
	lookup func(name string) (core.ToolSpec, bool),
	filterAllowed func([]core.ToolSpec) []core.ToolSpec,
) {
	tools := mergeBaseAndDynamicTools(baseTools, req.Tools)
	if initialSearch {
		needsExternalSearch := !caps.NativeWebSearch || req.ForceExternalSearch
		needsExternalFetch := (!caps.NativeWebFetch || req.ForceExternalSearch) && !req.DisableExternalWebFetch
		tools = FilterExternalSearchTools(tools, needsExternalSearch, needsExternalFetch)
		if needsExternalSearch && !hasToolNamed(tools, core.WebSearchToolName) {
			if spec, ok := lookup(core.WebSearchToolName); ok {
				tools = append(tools, spec)
			}
		}
		if needsExternalFetch && !hasToolNamed(tools, core.ReadURLToolName) {
			if spec, ok := lookup(core.ReadURLToolName); ok {
				tools = append(tools, spec)
			}
		}
		req.Search = !searchSpent && !(req.ForceExternalSearch && caps.NativeWebSearch)
	} else {
		req.Search = false
	}
	if filterAllowed != nil {
		tools = filterAllowed(tools)
	}
	req.Tools = tools
}

// FilterExternalSearchTools removes external search/fetch specs when the active
// provider handles those capabilities natively.
func FilterExternalSearchTools(tools []core.ToolSpec, keepSearch, keepFetch bool) []core.ToolSpec {
	filtered := make([]core.ToolSpec, 0, len(tools))
	for _, tool := range tools {
		switch tool.Name {
		case core.WebSearchToolName:
			if !keepSearch {
				continue
			}
		case core.ReadURLToolName:
			if !keepFetch {
				continue
			}
		}
		filtered = append(filtered, tool)
	}
	return filtered
}

// CleanupProvider releases per-turn and conversation-scoped resources on a
// provider that is being discarded or replaced by a different instance.
func CleanupProvider(discarded, kept core.Provider) {
	if discarded == nil || discarded == kept {
		return
	}
	if cleaner, ok := discarded.(interface{ CleanupTurn() }); ok {
		cleaner.CleanupTurn()
	}
	if cleaner, ok := discarded.(interface{ CleanupMCP() }); ok {
		cleaner.CleanupMCP()
	}
}

// ResolveTargetIdentity returns the normalized target provider key, model, and
// reasoning effort for a handover target.
func ResolveTargetIdentity(target *Target, fallbackProvider string) (provider, model, effort string) {
	if target != nil {
		provider = strings.TrimSpace(target.ProviderKey)
		effort = strings.TrimSpace(target.ReasoningEffort)
	}
	if provider == "" {
		provider = strings.TrimSpace(fallbackProvider)
	}
	model = ResolvedTargetModel(target, provider)
	return provider, model, effort
}

// SanitizeToolChoices checks both the active choice and those that later
// turns may restore against the replacement provider's tool surface.
func SanitizeToolChoices(req *core.Request, planner core.ToolSurfacePlanner, original *core.ToolChoice) {
	unavailable := func(choice core.ToolChoice) bool {
		if len(req.Tools) == 0 && planner == nil {
			return true
		}
		return choice.Mode == core.ToolChoiceName && !hasToolNamed(req.Tools, choice.Name) &&
			(planner == nil || !planner.CanActivateDeferredTool(choice.Name))
	}
	if unavailable(req.ToolChoice) {
		req.ToolChoice = core.ToolChoice{}
	}
	if req.LastTurnToolChoice != nil && unavailable(*req.LastTurnToolChoice) {
		req.LastTurnToolChoice = nil
	}
	if original != nil && unavailable(*original) {
		*original = core.ToolChoice{}
	}
}

func mergeBaseAndDynamicTools(baseTools, currentTools []core.ToolSpec) []core.ToolSpec {
	out := make([]core.ToolSpec, 0, len(baseTools)+len(currentTools))
	seen := make(map[string]struct{}, len(baseTools)+len(currentTools))
	for _, t := range baseTools {
		if _, ok := seen[t.Name]; ok {
			continue
		}
		seen[t.Name] = struct{}{}
		out = append(out, t)
	}
	for _, t := range currentTools {
		if t.Name == core.WebSearchToolName || t.Name == core.ReadURLToolName {
			continue
		}
		if _, ok := seen[t.Name]; ok {
			continue
		}
		seen[t.Name] = struct{}{}
		out = append(out, t)
	}
	return out
}

func hasToolNamed(tools []core.ToolSpec, name string) bool {
	for _, t := range tools {
		if t.Name == name {
			return true
		}
	}
	return false
}

func cloneResponsesOptions(src *core.ResponsesOptions) *core.ResponsesOptions {
	if src == nil {
		return nil
	}
	cp := *src
	if src.ProgrammaticToolCalling.Tools != nil {
		cp.ProgrammaticToolCalling.Tools = slices.Clone(src.ProgrammaticToolCalling.Tools)
	}
	return &cp
}
