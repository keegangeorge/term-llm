package usagelog

import (
	"bufio"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/usage"
)

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "usagelog")
	if err != nil {
		panic(err)
	}
	os.Setenv("XDG_DATA_HOME", dir) // before the shared logger picks its directory
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// A warming request that read everything from the cache has neither uncached
// input nor output, and still costs something.
func TestFullyCachedWarmingIsLoggedAndLoaded(t *testing.T) {
	Record("anthropic", "claude-opus-5-6", CacheKeepalive, core.Usage{CachedInputTokens: 6000})
	files, err := filepath.Glob(filepath.Join(os.Getenv("XDG_DATA_HOME"), "term-llm", "usage", "*.jsonl"))
	if err != nil || len(files) != 1 {
		t.Fatalf("log files = %v, %v", files, err)
	}
	line, err := os.ReadFile(files[0])
	must.NoErr(t, err)
	if !strings.Contains(string(line), `"purpose":"cache_keepalive"`) {
		t.Errorf("log entry = %s", line)
	}
	result := usage.LoadTermLLMUsage()
	if len(result.Entries) != 1 || result.Entries[0].CacheReadTokens != 6000 {
		t.Errorf("loaded %+v, %v", result.Entries, result.Errors)
	}
}

type sliceStream struct {
	events []core.Event
	idx    int
}

func (s *sliceStream) Recv() (core.Event, error) {
	if s.idx >= len(s.events) {
		return core.Event{}, io.EOF
	}
	ev := s.events[s.idx]
	s.idx++
	return ev, nil
}

func (s *sliceStream) Close() error { return nil }

func clearUsageLogs(t *testing.T) {
	t.Helper()
	files, _ := filepath.Glob(filepath.Join(os.Getenv("XDG_DATA_HOME"), "term-llm", "usage", "*.jsonl"))
	for _, f := range files {
		_ = os.Remove(f)
	}
}

func readUsageLogEntries(t *testing.T) []usage.LogEntry {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(os.Getenv("XDG_DATA_HOME"), "term-llm", "usage", "*.jsonl"))
	must.NoErr(t, err)
	var out []usage.LogEntry
	for _, f := range files {
		file, err := os.Open(f)
		must.NoErr(t, err)
		scanner := bufio.NewScanner(file)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line == "" {
				continue
			}
			var entry usage.LogEntry
			must.NoErr(t, json.Unmarshal([]byte(line), &entry))
			out = append(out, entry)
		}
		must.NoErr(t, scanner.Err())
		_ = file.Close()
	}
	return out
}

func TestWrapSplitsUsageAcrossProviderAndModelSwitch(t *testing.T) {
	clearUsageLogs(t)
	inner := &sliceStream{events: []core.Event{
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 100, OutputTokens: 25}},
		{Type: core.EventAttemptDiscard},
		{Type: core.EventModelSwitch, PreviousProvider: "chatgpt", PreviousModel: "gpt-6.2-sol", Provider: "claude-bin", ProviderName: "Claude CLI (opus, effort=max)", Model: "opus-max"},
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 200, OutputTokens: 40, CachedInputTokens: 10}},
		{Type: core.EventDone},
	}}
	s := Wrap(inner, "chatgpt", "gpt-6.2-sol")
	for {
		_, err := s.Recv()
		if err == io.EOF {
			break
		}
		must.NoErr(t, err)
	}
	// Calling Close twice after EventDone must not double-log.
	must.NoErr(t, s.Close())
	must.NoErr(t, s.Close())

	entries := readUsageLogEntries(t)
	if len(entries) != 2 {
		t.Fatalf("entries = %+v, want 2", entries)
	}
	first, second := entries[0], entries[1]
	if first.Provider != "chatgpt" || first.Model != "gpt-6.2-sol" || first.InputTokens != 100 || first.OutputTokens != 25 {
		t.Fatalf("first entry = %+v, want chatgpt/gpt-6.2-sol 100/25", first)
	}
	if second.Provider != "Claude CLI (opus, effort=max)" || second.Model != "opus-max" || second.InputTokens != 200 || second.OutputTokens != 40 || second.CacheReadTokens != 10 {
		t.Fatalf("second entry = %+v, want Claude CLI/opus-max 200/40/10", second)
	}
}

func TestWrapSkipsZeroUsageBeforeSwitchAndPreservesBeforeError(t *testing.T) {
	clearUsageLogs(t)
	inner := &sliceStream{events: []core.Event{
		{Type: core.EventModelSwitch, PreviousProvider: "chatgpt", PreviousModel: "gpt-6.2-sol", Provider: "anthropic", ProviderName: "anthropic", Model: "claude-opus-4-6"},
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 50, OutputTokens: 12}},
		{Type: core.EventError, Err: io.ErrUnexpectedEOF},
	}}
	s := Wrap(inner, "chatgpt", "gpt-6.2-sol")
	for {
		_, err := s.Recv()
		if err == io.EOF {
			break
		}
		must.NoErr(t, err)
	}
	must.NoErr(t, s.Close())

	entries := readUsageLogEntries(t)
	if len(entries) != 1 {
		t.Fatalf("entries = %+v, want 1", entries)
	}
	if got := entries[0]; got.Provider != "anthropic" || got.Model != "claude-opus-4-6" || got.InputTokens != 50 || got.OutputTokens != 12 {
		t.Fatalf("entry = %+v", got)
	}
}

func TestWrapSameProviderModelSwitchPreservesProvider(t *testing.T) {
	clearUsageLogs(t)
	inner := &sliceStream{events: []core.Event{
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 10, OutputTokens: 5}},
		{Type: core.EventModelSwitch, PreviousModel: "m1", Model: "m2"},
		{Type: core.EventUsage, Use: &core.Usage{InputTokens: 20, OutputTokens: 7}},
		{Type: core.EventDone},
	}}
	s := Wrap(inner, "openai", "m1")
	for {
		_, err := s.Recv()
		if err == io.EOF {
			break
		}
		must.NoErr(t, err)
	}
	must.NoErr(t, s.Close())

	entries := readUsageLogEntries(t)
	if len(entries) != 2 {
		t.Fatalf("entries = %+v, want 2", entries)
	}
	if entries[0].Provider != "openai" || entries[0].Model != "m1" ||
		entries[1].Provider != "openai" || entries[1].Model != "m2" {
		t.Fatalf("entries = %+v", entries)
	}
}
