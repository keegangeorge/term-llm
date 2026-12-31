package opencompat

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestXAICachedCompactionOmitsModelSwitchEvents(t *testing.T) {
	original := defaultHTTPClient
	t.Cleanup(func() { defaultHTTPClient = original })
	requests := make(chan xaiResponsesRequest, 4)
	defaultHTTPClient = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		var wire xaiResponsesRequest
		if err := json.NewDecoder(req.Body).Decode(&wire); err != nil {
			return nil, err
		}
		select {
		case requests <- wire:
		default:
			return nil, errors.New("too many xAI requests")
		}
		body := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"test reply\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{}}\n\n"
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(body)), Header: make(http.Header), Request: req}, nil
	})}
	e := engine.NewEngine(NewXAIProvider("fake", "grok-test"), nil)
	req := core.Request{SessionID: "s1", Model: "grok-test", Search: true, Messages: []core.Message{core.UserText("question")}}
	stream, err := e.Stream(t.Context(), req)
	must.NoErr(t, err)
	_, err = core.CollectTextStream(stream, nil)
	must.NoErr(t, err)
	must.NoErr(t, stream.Close())

	req.Messages = append(req.Messages, core.ModelSwapEventMessage(core.ModelSwapMarker{
		FromModel: "old", ToModel: "grok-test", BoundaryID: "idle_switch", Status: core.ModelSwapSucceeded,
	}), core.AssistantText("test reply"))
	_, err = e.CompactConversation(t.Context(), req, engine.DefaultCompactionConfig(), func() (*engine.CompactionResult, error) {
		return nil, errors.New("unexpected summary fallback")
	})
	must.NoErr(t, err)
	if len(requests) != 2 {
		t.Fatalf("got %d xAI requests, want initial turn and compaction", len(requests))
	}
	<-requests
	summary := <-requests
	for _, item := range summary.Input {
		if item.Role == "event" {
			t.Fatalf("compaction sent a transcript event to xAI: %s", item.Content)
		}
	}
}
