package ask

import (
	"fmt"
	"io"
	"strings"

	"github.com/term-llm/term-llm/internal/app/runtime/bootstrap"
	"github.com/term-llm/term-llm/internal/config"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	runpkg "github.com/term-llm/term-llm/internal/run"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/terminaltext"
	"github.com/term-llm/term-llm/internal/ui"
)

func writeRefusalNotice(stderr io.Writer, marker *core.ModelSwapMarker) {
	if stderr == nil || marker == nil {
		return
	}
	notice := terminaltext.SanitizeSingleLine(core.RefusalNotice(*marker))
	if notice != "" {
		fmt.Fprintln(stderr, notice)
	}
}

func writeProgressivePorcelainEvent(stderr io.Writer, event ui.StreamEvent) {
	switch event.Type {
	case ui.StreamEventGuardian:
		WriteGuardianStatus(stderr, event.Guardian)
	case ui.StreamEventModelSwitch:
		writeRefusalNotice(stderr, event.ModelSwap)
	}
}

func writePlainTextStatusEvent(stderr io.Writer, ev ui.StreamEvent) {
	switch ev.Type {
	case ui.StreamEventPhase:
		if strings.HasPrefix(ev.Phase, core.WarningPhasePrefix) {
			fmt.Fprintf(stderr, "\n%s\n", terminaltext.SanitizeSingleLine(ev.Phase))
		}
	case ui.StreamEventGuardian:
		WriteGuardianStatus(stderr, ev.Guardian)
	case ui.StreamEventModelSwitch:
		writeRefusalNotice(stderr, ev.ModelSwap)
	}
}

func askResumeModel(sess *session.Session) runpkg.ParentModel {
	if sess == nil {
		return runpkg.ParentModel{}
	}
	provider := strings.TrimSpace(sess.ProviderKey)
	model := strings.TrimSpace(sess.Model)
	if provider == "" || model == "" {
		return runpkg.ParentModel{}
	}
	return runpkg.ParentModel{Provider: provider, Model: model}
}

func activeAskProvider(eng *engine.Engine, fallback core.Provider) core.Provider {
	if eng != nil {
		if p := eng.Provider(); p != nil {
			return p
		}
	}
	return fallback
}

func activeAskStatsModel(sess *session.Session, cfg *config.Config) string {
	if sess != nil && strings.TrimSpace(sess.Model) != "" {
		return strings.TrimSpace(sess.Model)
	}
	return bootstrap.ActiveModel(cfg)
}

func emitModelSwitchEvent(e *JSONEmitter, marker *core.ModelSwapMarker) error {
	if marker == nil {
		return nil
	}
	payload := map[string]any{
		"from_provider": marker.FromProvider,
		"from_model":    marker.FromModel,
		"to_provider":   marker.ToProvider,
		"to_model":      marker.ToModel,
		"strategy":      marker.Strategy,
		"message":       core.RefusalNotice(*marker),
	}
	if marker.FromEffort != "" {
		payload["from_effort"] = marker.FromEffort
	}
	if marker.ToEffort != "" {
		payload["to_effort"] = marker.ToEffort
	}
	if marker.BoundaryID != "" {
		payload["boundary_id"] = marker.BoundaryID
	}
	if marker.Refusal != nil {
		payload["refusal"] = marker.Refusal
	}
	return e.emit("model.switch", payload)
}
