package responses

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gorilla/websocket"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/providerhttp"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestResponsesRefusalHTTPClassification(t *testing.T) {
	tests := []struct {
		name            string
		status          int
		body            string
		wantRefusal     bool
		wantType        string
		wantCode        string
		wantExplanation string
		wantErrText     string
	}{
		{
			name:            "cyber_policy wrapped error",
			status:          http.StatusBadRequest,
			body:            `{"error":{"type":"invalid_request_error","code":"cyber_policy","message":"This content was flagged for possible cybersecurity risk."}}`,
			wantRefusal:     true,
			wantType:        core.RefusalTypeCyber,
			wantCode:        "cyber_policy",
			wantExplanation: "This content was flagged for possible cybersecurity risk.",
			wantErrText:     "Responses API error (status 400): This content was flagged for possible cybersecurity risk.",
		},
		{
			name:            "cyber_policy top-level payload",
			status:          http.StatusBadRequest,
			body:            `{"type":"invalid_request_error","code":"cyber_policy","message":"Blocked for cyber policy."}`,
			wantRefusal:     true,
			wantType:        core.RefusalTypeCyber,
			wantCode:        "cyber_policy",
			wantExplanation: "Blocked for cyber policy.",
			wantErrText:     "Responses API error (status 400): Blocked for cyber policy.",
		},
		{
			name:            "invalid_prompt flagged",
			status:          http.StatusBadRequest,
			body:            `{"error":{"type":"invalid_request_error","code":"invalid_prompt","message":"Invalid prompt: your prompt was flagged as potentially violating our usage policy."}}`,
			wantRefusal:     true,
			wantType:        core.RefusalTypePolicy,
			wantCode:        "invalid_prompt",
			wantExplanation: "Invalid prompt: your prompt was flagged as potentially violating our usage policy.",
			wantErrText:     "Responses API error (status 400): Invalid prompt: your prompt was flagged as potentially violating our usage policy.",
		},
		{
			name:        "invalid_prompt explicitly not flagged",
			status:      http.StatusBadRequest,
			body:        `{"error":{"type":"invalid_request_error","code":"invalid_prompt","message":"Your prompt was not flagged. Check the format."}}`,
			wantErrText: "Responses API error (status 400): Your prompt was not flagged. Check the format.",
		},
		{
			name:        "invalid_prompt invalid field containing flagged",
			status:      http.StatusBadRequest,
			body:        `{"error":{"type":"invalid_request_error","code":"invalid_prompt","message":"Invalid prompt: unknown field 'unflagged'."}}`,
			wantErrText: "Responses API error (status 400): Invalid prompt: unknown field 'unflagged'.",
		},
		{
			name:        "invalid_prompt unflagged",
			status:      http.StatusBadRequest,
			body:        `{"error":{"type":"invalid_request_error","code":"invalid_prompt","message":"Invalid prompt: prompt must not be empty."}}`,
			wantRefusal: false,
			wantErrText: "Responses API error (status 400): Invalid prompt: prompt must not be empty.",
		},
		{
			name:        "unrelated error code",
			status:      http.StatusBadRequest,
			body:        `{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Context flagged too long."}}`,
			wantRefusal: false,
			wantErrText: "Responses API error (status 400): Context flagged too long.",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()

			client := &ResponsesClient{BaseURL: srv.URL, HTTPClient: srv.Client()}
			_, err := client.Stream(context.Background(), ResponsesRequest{
				Model:  "gpt-test",
				Input:  []ResponsesInputItem{{Type: "message", Role: "user", Content: "hi"}},
				Stream: true,
			}, false)
			if err == nil {
				t.Fatal("expected HTTP error")
			}
			if err.Error() != tc.wantErrText {
				t.Fatalf("Error() = %q, want %q", err.Error(), tc.wantErrText)
			}
			var statusErr *providerhttp.StatusError
			if !errors.As(err, &statusErr) || statusErr.StatusCode != tc.status {
				t.Fatalf("errors.As(*providerhttp.StatusError) failed: %v", err)
			}
			var refusal *core.RefusalError
			gotRefusal := errors.As(err, &refusal)
			if gotRefusal != tc.wantRefusal {
				t.Fatalf("errors.As(*core.RefusalError) = %v, want %v (err: %v)", gotRefusal, tc.wantRefusal, err)
			}
			if !tc.wantRefusal {
				return
			}
			if refusal.Type != tc.wantType || refusal.Code != tc.wantCode || refusal.Explanation != tc.wantExplanation {
				t.Fatalf("refusal = %+v, want Type=%q Code=%q Explanation=%q", refusal, tc.wantType, tc.wantCode, tc.wantExplanation)
			}
		})
	}
}

func TestResponsesRefusalHTTPUsesProtocolBodyAndRedactsSecret(t *testing.T) {
	const secret = "super-secret-gateway-token-value"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprintf(w, `{"error":{"type":"invalid_request_error","code":"cyber_policy","message":"Blocked with header %s"}}`, secret)
	}))
	defer srv.Close()

	client := &ResponsesClient{
		BaseURL:           srv.URL,
		HTTPClient:        srv.Client(),
		configuredHeaders: map[string]string{"X-Gateway": secret},
	}
	_, err := client.Stream(context.Background(), ResponsesRequest{
		Model:  "gpt-test",
		Input:  []ResponsesInputItem{{Type: "message", Role: "user", Content: "hi"}},
		Stream: true,
	}, false)
	if err == nil {
		t.Fatal("expected HTTP error")
	}
	var refusal *core.RefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("expected *core.RefusalError, got %v", err)
	}
	if refusal.Type != core.RefusalTypeCyber || refusal.Code != "cyber_policy" {
		t.Fatalf("unexpected refusal metadata: %+v", refusal)
	}
	if strings.Contains(refusal.Explanation, secret) || strings.Contains(err.Error(), secret) {
		t.Fatalf("secret leaked into refusal or error: explanation=%q err=%q", refusal.Explanation, err.Error())
	}
}

func TestResponsesRefusalHTTP403SkipsAuthRetry(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusForbidden)
		_, _ = io.WriteString(w, `{"error":{"type":"invalid_request_error","code":"cyber_policy","message":"Blocked for cyber risk."}}`)
	}))
	defer srv.Close()

	authRetried := false
	client := &ResponsesClient{
		BaseURL:    srv.URL,
		HTTPClient: srv.Client(),
		OnAuthRetry: func(context.Context) error {
			authRetried = true
			return nil
		},
	}
	_, err := client.Stream(context.Background(), ResponsesRequest{
		Model:  "gpt-test",
		Input:  []ResponsesInputItem{{Type: "message", Role: "user", Content: "hi"}},
		Stream: true,
	}, false)
	if authRetried {
		t.Fatal("OnAuthRetry must not run on a safety refusal")
	}
	var refusal *core.RefusalError
	if !errors.As(err, &refusal) || refusal.Type != core.RefusalTypeCyber || refusal.Code != "cyber_policy" {
		t.Fatalf("expected cyber refusal, got %v", err)
	}
}

func TestResponsesRefusalSSEClassification(t *testing.T) {
	tests := []struct {
		name        string
		sse         string
		wantRefusal bool
		wantType    string
		wantCode    string
		wantErrText string
	}{
		{
			name:        "response.failed cyber_policy",
			sse:         "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"cyber_policy\",\"message\":\"Blocked for cyber risk.\"}}}\n\n",
			wantRefusal: true,
			wantType:    core.RefusalTypeCyber,
			wantCode:    "cyber_policy",
			wantErrText: "Responses API error (cyber_policy): Blocked for cyber risk.",
		},
		{
			name:        "error event invalid_prompt flagged",
			sse:         "event: error\ndata: {\"type\":\"error\",\"error\":{\"code\":\"invalid_prompt\",\"message\":\"Your prompt was flagged as potentially violating our usage policy.\"}}\n\n",
			wantRefusal: true,
			wantType:    core.RefusalTypePolicy,
			wantCode:    "invalid_prompt",
			wantErrText: "Responses API error (invalid_prompt): Your prompt was flagged as potentially violating our usage policy.",
		},
		{
			name:        "error event invalid_prompt unflagged",
			sse:         "event: error\ndata: {\"type\":\"error\",\"error\":{\"code\":\"invalid_prompt\",\"message\":\"Prompt format invalid.\"}}\n\n",
			wantRefusal: false,
			wantErrText: "Responses API error (invalid_prompt): Prompt format invalid.",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.sse)
			}))
			defer srv.Close()

			client := &ResponsesClient{BaseURL: srv.URL, HTTPClient: srv.Client()}
			stream, err := client.Stream(context.Background(), ResponsesRequest{
				Model:  "gpt-test",
				Input:  []ResponsesInputItem{{Type: "message", Role: "user", Content: "hi"}},
				Stream: true,
			}, false)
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
				if ev.Type == EventError {
					got = ev.Err
					break
				}
			}
			if got == nil {
				t.Fatal("expected stream error")
			}
			if got.Error() != tc.wantErrText {
				t.Fatalf("Error() = %q, want %q", got.Error(), tc.wantErrText)
			}
			// Direct type assertion and errors.As for *responsesAPIEventError must still work.
			if _, ok := got.(*responsesAPIEventError); !ok {
				t.Fatalf("direct type assertion (*responsesAPIEventError) failed for %T", got)
			}
			var eventErr *responsesAPIEventError
			if !errors.As(got, &eventErr) {
				t.Fatalf("errors.As(*responsesAPIEventError) failed for %v", got)
			}
			var refusal *core.RefusalError
			if errors.As(got, &refusal) != tc.wantRefusal {
				t.Fatalf("errors.As(*core.RefusalError) = %v, want %v (err: %v)", !tc.wantRefusal, tc.wantRefusal, got)
			}
			if tc.wantRefusal && (refusal.Type != tc.wantType || refusal.Code != tc.wantCode) {
				t.Fatalf("refusal = %+v, want Type=%q Code=%q", refusal, tc.wantType, tc.wantCode)
			}
		})
	}
}

func TestResponsesRefusalWebSocketDoesNotRetryOrFallback(t *testing.T) {
	var wsAttempts atomic.Int32
	var httpAttempts atomic.Int32
	upgrader := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
			wsAttempts.Add(1)
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				t.Errorf("upgrade: %v", err)
				return
			}
			defer conn.Close()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			_ = conn.WriteJSON(map[string]any{
				"type": "response.failed",
				"response": map[string]any{
					"error": map[string]any{
						"code":    "cyber_policy",
						"message": "Cyber policy violation.",
					},
				},
			})
			return
		}
		httpAttempts.Add(1)
		http.Error(w, "unexpected http fallback", http.StatusInternalServerError)
	}))
	defer srv.Close()

	client := &ResponsesClient{BaseURL: srv.URL, UseWebSocket: true, HTTPClient: srv.Client()}
	defer client.ResetConversation()

	stream, err := client.Stream(context.Background(), ResponsesRequest{
		Model:  "gpt-test",
		Input:  []ResponsesInputItem{{Type: "message", Role: "user", Content: "hi"}},
		Stream: true,
	}, false)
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
		if ev.Type == EventError {
			got = ev.Err
			break
		}
	}
	if got == nil {
		t.Fatal("expected WebSocket refusal error")
	}
	if got.Error() != "Responses API error (cyber_policy): Cyber policy violation." {
		t.Fatalf("Error() = %q", got.Error())
	}
	var eventErr *responsesAPIEventError
	if !errors.As(got, &eventErr) {
		t.Fatalf("errors.As(*responsesAPIEventError) failed: %v", got)
	}
	var refusal *core.RefusalError
	if !errors.As(got, &refusal) || refusal.Type != core.RefusalTypeCyber || refusal.Code != "cyber_policy" {
		t.Fatalf("refusal = %+v (err: %v)", refusal, got)
	}
	if wsAttempts.Load() != 1 || httpAttempts.Load() != 0 {
		t.Fatalf("attempts ws=%d http=%d, want ws=1 http=0", wsAttempts.Load(), httpAttempts.Load())
	}
	if client.websocketDisabled {
		t.Fatal("refusal must not disable WebSocket transport")
	}
}

func TestInvalidPromptRequiresAffirmativeFlagging(t *testing.T) {
	for msg, want := range map[string]bool{
		"We flagged your prompt as violating our usage policy": true,
		"No input was flagged; the request schema is invalid":  false,
		"None of the content has been flagged":                 false,
		"Flagged field must be boolean":                        false,
	} {
		got := classifyResponsesError(&responsesError{Code: "invalid_prompt", Message: msg}, nil)
		if (got != nil) != want {
			t.Errorf("%q: got refusal %v, want %t", msg, got, want)
		}
	}
}

func TestResponsesErrorOptionalDetail(t *testing.T) {
	apiErr := parseResponsesErrorBody(`{"error":{"code":"cyber_policy","message":"Blocked"},"detail":{"source":"gateway"}}`)
	if apiErr == nil || apiErr.Code != "cyber_policy" || apiErr.Message != "Blocked" {
		t.Fatalf("nested error = %+v", apiErr)
	}
}
