package core

import "fmt"

// Normalized refusal types used to match on_refusal config keys.
const (
	RefusalTypeCyber  = "cyber"
	RefusalTypePolicy = "policy"
)

// RefusalError reports a request the provider's safety system declined. The
// same request would be declined again, so it is never retried.
type RefusalError struct {
	Provider    string
	Type        string // normalized class: "cyber", "policy", or ""
	Code        string // provider's error code or wire reason, when given
	Category    string // provider's policy category, when given
	Explanation string // provider's human-readable reason, when given
}

// Clone returns a shallow copy of e, or nil when e is nil.
func (e *RefusalError) Clone() *RefusalError {
	if e == nil {
		return nil
	}
	cp := *e
	return &cp
}

func (e *RefusalError) Error() string {
	msg := e.Provider + " refused this request"
	if e.Category != "" {
		msg += fmt.Sprintf(" (%s)", e.Category)
	}
	if e.Explanation != "" {
		return msg + ": " + e.Explanation
	}
	return msg + ": the provider gave no further reason"
}
