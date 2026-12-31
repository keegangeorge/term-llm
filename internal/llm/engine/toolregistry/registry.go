package toolregistry

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sort"
	"strings"
	"sync"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/runtimeoutput"
)

// Registry stores tools by name for execution.
type Registry struct {
	mu         sync.RWMutex
	tools      map[string]core.Tool
	visible    map[string]bool
	specsCache []core.ToolSpec
	specsDirty bool

	registrations  map[string]toolRegistration
	shadows        map[string][]toolRegistration
	nextGeneration uint64
}

// toolRegistration is the immutable-enough execution binding for one name.
type toolRegistration struct {
	tool       core.Tool
	origin     core.ToolOrigin
	bindingID  string
	generation uint64
	visible    bool
}

type recallSpecTool interface {
	RecallSpec(ctx context.Context, sessionID string) (core.ToolSpec, bool)
}

// NameConflictError reports an attempt to replace an occupied execution name
// with a tool from a different trusted origin. The existing tool remains active.
type NameConflictError struct {
	Name           string
	ExistingOrigin core.ToolOrigin
	IncomingOrigin core.ToolOrigin
	ExistingType   string
	IncomingType   string
}

func (e *NameConflictError) Error() string {
	if e == nil {
		return "tool name conflict"
	}
	return fmt.Sprintf("tool %q is already registered by %s (%s); refusing to replace it with %s (%s)",
		e.Name, e.ExistingOrigin, e.ExistingType, e.IncomingOrigin, e.IncomingType)
}

// ExecutionSnapshot returns a shallow copy of the executable tool map.
func (r *Registry) ExecutionSnapshot() map[string]core.Tool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	result := make(map[string]core.Tool, len(r.tools))
	for n, t := range r.tools {
		result[n] = t
	}
	return result
}

// ExecutionBindingSnapshot captures instance and generation together. Reading
// them separately could pair an old tool's schema with a replacement's binding.
func (r *Registry) ExecutionBindingSnapshot() (map[string]core.Tool, map[string]uint64) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	tools := make(map[string]core.Tool, len(r.tools))
	generations := make(map[string]uint64, len(r.tools))
	for name, tool := range r.tools {
		tools[name] = tool
		generations[name] = r.registrations[name].generation
	}
	return tools, generations
}

// ExecutionBinding reads the current tool and generation atomically.
func (r *Registry) ExecutionBinding(name string) (core.Tool, uint64, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	tool, ok := r.tools[name]
	return tool, r.registrations[name].generation, ok
}

// New constructs an empty tool registry.
func New() *Registry {
	return &Registry{
		tools:          make(map[string]core.Tool),
		visible:        make(map[string]bool),
		registrations:  make(map[string]toolRegistration),
		shadows:        make(map[string][]toolRegistration),
		nextGeneration: 1,
		specsDirty:     true,
	}
}

// Register makes a tool executable and provider-visible. It returns a
// [NameConflictError] when name is owned by a different trusted origin; the
// occupied binding is unchanged. Same-origin refreshes remain valid.
func (r *Registry) Register(tool core.Tool) error {
	return reportToolRegistrationError(r.register(tool, true))
}

// RegisterDeferred makes a tool executable without exposing its schema through AllSpecs.
func (r *Registry) RegisterDeferred(tool core.Tool) error {
	return reportToolRegistrationError(r.register(tool, false))
}

func reportToolRegistrationError(err error) error {
	if err != nil {
		runtimeoutput.Warn("tool registration rejected", "error", err)
	}
	return err
}

func isReservedRecallTool(name string) bool {
	return name == core.SessionSearchToolName || name == core.SessionReadToolName
}

func (r *Registry) register(tool core.Tool, visible bool) error {
	if tool == nil {
		return errors.New("tool registry: cannot register a nil tool")
	}
	spec := tool.Spec()
	if strings.TrimSpace(spec.Name) == "" {
		return fmt.Errorf("tool registry: %T has an empty tool name", tool)
	}
	if core.IsWebMCPToolName(spec.Name) {
		return fmt.Errorf("tool registry: %q is reserved for client/WebMCP tools", spec.Name)
	}
	// Projection, dispatch and compacted transcripts all recognize these
	// names. Reject collisions explicitly instead of hiding an unrelated tool.
	if _, scoped := tool.(recallSpecTool); !scoped && isReservedRecallTool(spec.Name) {
		return fmt.Errorf("tool registry: %q is reserved for session recall", spec.Name)
	}
	origin := core.ToolOriginOf(tool)
	bindingID := core.ToolBindingIDOf(tool)

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.tools == nil {
		r.tools = make(map[string]core.Tool)
	}
	if r.visible == nil {
		r.visible = make(map[string]bool)
	}
	if r.registrations == nil {
		r.registrations = make(map[string]toolRegistration)
	}
	if r.shadows == nil {
		r.shadows = make(map[string][]toolRegistration)
	}
	if r.nextGeneration == 0 {
		r.nextGeneration = 1
	}

	existing, occupied := r.registrations[spec.Name]
	if occupied {
		sameBinding := sameToolInstance(existing.tool, tool) ||
			(bindingID != "" && bindingID == existing.bindingID && origin.SameOrigin(existing.origin))
		switch {
		case sameBinding:
			existing.tool = tool
			existing.visible = visible
			r.storeLocked(spec.Name, existing)
			return nil
		case existing.origin.Class == core.ToolOriginCustomAgent && origin.Class == core.ToolOriginSkill:
			// Skill activation intentionally scopes over an agent custom tool.
			// The custom binding is restored when the skill override is removed.
			r.shadows[spec.Name] = append(r.shadows[spec.Name], existing)
		case origin.SameOrigin(existing.origin):
			// Same trusted origin replaced its binding (for example an MCP
			// catalogue refresh or a reconstructed builtin adapter).
		default:
			return &NameConflictError{
				Name:           spec.Name,
				ExistingOrigin: existing.origin,
				IncomingOrigin: origin,
				ExistingType:   toolTypeName(existing.tool),
				IncomingType:   toolTypeName(tool),
			}
		}
	}

	registration := toolRegistration{
		tool:       tool,
		origin:     origin,
		bindingID:  bindingID,
		generation: r.nextGeneration,
		visible:    visible,
	}
	r.nextGeneration++
	r.storeLocked(spec.Name, registration)
	return nil
}

func (r *Registry) storeLocked(name string, registration toolRegistration) {
	r.registrations[name] = registration
	r.tools[name] = registration.tool
	r.visible[name] = registration.visible
	r.specsDirty = true
}

func sameToolInstance(left, right core.Tool) bool {
	if left == nil || right == nil {
		return left == nil && right == nil
	}
	leftValue, rightValue := reflect.ValueOf(left), reflect.ValueOf(right)
	if leftValue.Type() != rightValue.Type() {
		return false
	}
	if !leftValue.Comparable() || !rightValue.Comparable() {
		return false
	}
	return leftValue.Interface() == rightValue.Interface()
}

func toolTypeName(tool core.Tool) string {
	if tool == nil {
		return "nil"
	}
	return reflect.TypeOf(tool).String()
}

func (r *Registry) Get(name string) (core.Tool, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	tool, ok := r.tools[name]
	return tool, ok
}

// BindingGeneration returns the current execution binding generation for name.
// It never reuses a generation for a previously removed name in this registry.
func (r *Registry) BindingGeneration(name string) (uint64, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	registration, ok := r.registrations[name]
	return registration.generation, ok
}

// Unregister removes name. If a skill tool was scoped over a custom agent tool,
// the shadowed binding is restored with a fresh binding generation.
func (r *Registry) Unregister(name string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.unregisterLocked(name)
}

// UnregisterIf atomically removes the expected instance or an idempotent refresh
// of its explicit origin/binding. A different owner or binding is never deleted.
// Identity callbacks run before the lock, as they may consult host registries.
// A shadowed binding is restored, as in Unregister.
func (r *Registry) UnregisterIf(name string, expected core.Tool) bool {
	origin, bindingID := core.ToolOriginOf(expected), core.ToolBindingIDOf(expected)
	r.mu.Lock()
	defer r.mu.Unlock()
	current, ok := r.registrations[name]
	if !ok {
		return false
	}
	same := sameToolInstance(current.tool, expected) ||
		(bindingID != "" && bindingID == current.bindingID && origin.SameOrigin(current.origin))
	if !same {
		return false
	}
	r.unregisterLocked(name)
	return true
}

func (r *Registry) unregisterLocked(name string) {
	if shadows := r.shadows[name]; len(shadows) > 0 {
		restored := shadows[len(shadows)-1]
		if len(shadows) == 1 {
			delete(r.shadows, name)
		} else {
			r.shadows[name] = shadows[:len(shadows)-1]
		}
		restored.generation = r.nextGeneration
		r.nextGeneration++
		r.storeLocked(name, restored)
		return
	}
	if _, ok := r.registrations[name]; ok {
		delete(r.registrations, name)
		delete(r.tools, name)
		delete(r.visible, name)
		r.specsDirty = true
	}
}

// AllSpecs returns the specs for all registered tools in deterministic name order.
func (r *Registry) AllSpecs() []core.ToolSpec {
	r.mu.RLock()
	if !r.specsDirty {
		specs := copyToolSpecs(r.specsCache)
		r.mu.RUnlock()
		return specs
	}
	r.mu.RUnlock()

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.specsDirty {
		names := make([]string, 0, len(r.tools))
		for name := range r.tools {
			if r.visible[name] {
				names = append(names, name)
			}
		}
		sort.Strings(names)

		specs := make([]core.ToolSpec, 0, len(names))
		for _, name := range names {
			specs = append(specs, r.tools[name].Spec())
		}
		r.specsCache = specs
		r.specsDirty = false
	}
	return copyToolSpecs(r.specsCache)
}

// AllSpecsIncludingDeferred returns every executable tool spec for diagnostics
// and discovery planning, regardless of provider visibility.
func (r *Registry) AllSpecsIncludingDeferred() []core.ToolSpec {
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.tools))
	for name := range r.tools {
		names = append(names, name)
	}
	sort.Strings(names)
	specs := make([]core.ToolSpec, 0, len(names))
	for _, name := range names {
		specs = append(specs, r.tools[name].Spec())
	}
	return specs
}

// copyToolSpecs protects callers from mutating the cached slice or top-level
// core.ToolSpec values. core.ToolSpec.Schema maps are intentionally shared by the
// immutability contract on core.ToolSpec.
func copyToolSpecs(specs []core.ToolSpec) []core.ToolSpec {
	out := make([]core.ToolSpec, len(specs))
	copy(out, specs)
	return out
}
