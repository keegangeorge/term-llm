// Package usagelog writes the token usage of model requests to term-llm's daily usage log.
package usagelog

import (
	"io"
	"sync"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/usage"
)

// CacheKeepalive is the purpose of requests that only kept a prompt cache alive.
const CacheKeepalive = "cache_keepalive"

// Record logs usage. purpose is empty for a model's ordinary work.
func Record(providerName, model, purpose string, u core.Usage) {
	_ = usage.DefaultLogger().Log(usage.LogEntry{
		Timestamp:           time.Now(),
		Model:               model,
		Provider:            providerName,
		Purpose:             purpose,
		InputTokens:         u.InputTokens,
		OutputTokens:        u.OutputTokens,
		CacheReadTokens:     u.CachedInputTokens,
		CacheWriteTokens:    u.CacheWriteTokens,
		CacheWrite1hTokens:  u.CacheWrite1hTokens,
		WebSearchRequests:   u.WebSearchRequests,
		TrackedExternallyBy: usage.GetTrackedExternallyBy(providerName),
	})
}

// stream wraps a stream to accumulate usage and log it on completion
type stream struct {
	inner        core.Stream
	providerName string
	model        string

	// mu guards the accumulator/logged fields against concurrent Recv/Close.
	mu     sync.Mutex
	total  core.Usage
	logged bool
}

// Wrap logs the usage inner reports once it completes.
func Wrap(inner core.Stream, providerName, model string) core.Stream {
	// If model is empty, use providerName as the model identifier
	// This helps identify what was used when providers auto-select models
	if model == "" {
		model = providerName
	}
	return &stream{inner: inner, providerName: providerName, model: model}
}

func (s *stream) Recv() (core.Event, error) {
	event, err := s.inner.Recv()
	switch {
	case err == nil && event.Type == core.EventUsage && event.Use != nil:
		s.mu.Lock()
		s.total.Add(*event.Use)
		s.mu.Unlock()
	case err == nil && event.Type == core.EventModelSwitch:
		s.switchTarget(event.ProviderName, event.Model)
	case err == io.EOF, err != nil, err == nil && (event.Type == core.EventDone || event.Type == core.EventError):
		s.flush()
	}
	return event, err
}

func (s *stream) Close() error {
	s.flush()
	return s.inner.Close()
}

func (s *stream) switchTarget(providerName, model string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.flushLocked()
	if providerName != "" {
		s.providerName = providerName
	}
	if model != "" {
		s.model = model
	} else if providerName != "" {
		s.model = providerName
	}
	s.total = core.Usage{}
	s.logged = false
}

func (s *stream) flush() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.flushLocked()
}

func (s *stream) flushLocked() {
	if s.logged || !hasLoggableUsage(s.total) {
		return
	}
	s.logged = true
	Record(s.providerName, s.model, "", s.total)
}

func hasLoggableUsage(u core.Usage) bool {
	return u.InputTokens != 0 || u.OutputTokens != 0 || u.CachedInputTokens != 0 || u.CacheWriteTokens != 0 || u.CacheWrite1hTokens != 0 || u.WebSearchRequests != 0
}
