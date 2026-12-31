package engine

import "github.com/term-llm/term-llm/internal/llm/engine/toolregistry"

// ToolRegistry stores tools by name for execution.
type ToolRegistry = toolregistry.Registry

// ToolNameConflictError reports an attempt to replace an occupied execution name
// with a tool from a different trusted origin. The existing tool remains active.
type ToolNameConflictError = toolregistry.NameConflictError

// NewToolRegistry constructs an empty tool registry.
func NewToolRegistry() *ToolRegistry {
	return toolregistry.New()
}
