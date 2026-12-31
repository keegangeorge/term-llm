package llm

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/term-llm/term-llm/internal/llm/core"
	corestream "github.com/term-llm/term-llm/internal/llm/core/stream"
	"github.com/term-llm/term-llm/internal/llm/providers/responses"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

type responsesTestProvider struct {
	client *responses.ResponsesClient
}

func (p *responsesTestProvider) Name() string       { return "OpenAI" }
func (p *responsesTestProvider) Credential() string { return "test" }
func (p *responsesTestProvider) Capabilities() core.Capabilities {
	return core.Capabilities{ToolCalls: true}
}
func (p *responsesTestProvider) Stream(ctx context.Context, req core.Request) (core.Stream, error) {
	return p.client.Stream(ctx, responses.ResponsesRequest{
		Model:  req.Model,
		Input:  []responses.ResponsesInputItem{{Type: "message", Role: "user", Content: "hi"}},
		Stream: true,
	}, false)
}

func TestRetryProviderNeverRetriesResponsesRefusalAndPreservesThroughReplayUnsafe(t *testing.T) {
	tests := []struct {
		name           string
		handler        func(w http.ResponseWriter, r *http.Request)
		wantType       string
		wantCode       string
		wantReplayWrap bool
	}{
		{
			name: "HTTP 503 with cyber_policy code is never retried",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = io.WriteString(w, `{"error":{"type":"invalid_request_error","code":"cyber_policy","message":"Blocked; 503 overloaded."}}`)
			},
			wantType: core.RefusalTypeCyber,
			wantCode: "cyber_policy",
		},
		{
			name: "SSE refusal after partial output wraps in ReplayUnsafeError and still matches RefusalError",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"item_id\":\"msg_1\",\"delta\":\"partial\"}\n\n")
				_, _ = io.WriteString(w, "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"cyber_policy\",\"message\":\"Blocked mid-stream.\"}}}\n\n")
			},
			wantType:       core.RefusalTypeCyber,
			wantCode:       "cyber_policy",
			wantReplayWrap: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				tc.handler(w, r)
			}))
			defer srv.Close()

			base := &responsesTestProvider{client: &responses.ResponsesClient{BaseURL: srv.URL, HTTPClient: srv.Client()}}
			wrapped := WrapWithRetry(base, RetryConfig{MaxAttempts: 4})
			stream, err := wrapped.Stream(context.Background(), core.Request{Model: "gpt-test"})
			must.NoErr(t, err)
			defer stream.Close()

			var got error
			for {
				ev, err := stream.Recv()
				if err == io.EOF {
					break
				}
				if err != nil {
					got = err
					break
				}
				if ev.Type == core.EventError {
					got = ev.Err
					break
				}
			}
			if got == nil {
				t.Fatal("expected refusal error")
			}
			if calls.Load() != 1 {
				t.Fatalf("HTTP calls = %d, want 1 (refusal must never be retried)", calls.Load())
			}
			var replayUnsafe *corestream.ReplayUnsafeError
			if errors.As(got, &replayUnsafe) != tc.wantReplayWrap {
				t.Fatalf("errors.As(ReplayUnsafeError) = %v, want %v (err=%v)", !tc.wantReplayWrap, tc.wantReplayWrap, got)
			}
			var refusal *core.RefusalError
			if !errors.As(got, &refusal) {
				t.Fatalf("errors.As(*core.RefusalError) failed for %v", got)
			}
			if refusal.Type != tc.wantType || refusal.Code != tc.wantCode {
				t.Fatalf("refusal = %+v, want Type=%q Code=%q", refusal, tc.wantType, tc.wantCode)
			}
		})
	}
}
