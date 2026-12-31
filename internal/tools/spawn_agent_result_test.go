package tools

import (
	"reflect"
	"testing"
)

func TestParseSpawnAgentResult(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    SpawnAgentResult
		wantErr bool
	}{
		{name: "success", content: `{"agent_name":"reviewer","output":"done","duration_ms":12,"session_id":"child"}`, want: SpawnAgentResult{AgentName: "reviewer", Output: "done", Duration: 12, SessionID: "child"}},
		{name: "partial error", content: `{"output":"partial","error":"timed out","type":"timeout","session_id":"child"}`, want: SpawnAgentResult{Output: "partial", Error: "timed out", Type: "timeout", SessionID: "child"}},
		{name: "unknown fields tolerated", content: `{"output":"done","future":true}`, want: SpawnAgentResult{Output: "done"}},
		{name: "plain text", content: "done", wantErr: true},
		{name: "empty object", content: `{}`, wantErr: true},
		{name: "empty", content: "", wantErr: true},
		{
			name:    "interventions",
			content: `{"agent_name":"dev","output":"ok","interventions":["use the v2 API"],"intervention_disposition":"consumed"}`,
			want:    SpawnAgentResult{AgentName: "dev", Output: "ok", Interventions: []string{"use the v2 API"}, InterventionDisposition: InterventionConsumed},
		},
		{
			name:    "cancelled by user",
			content: `{"agent_name":"dev","error":"cancelled","type":"CANCELLED_BY_USER","cancelled_by_user":true}`,
			want:    SpawnAgentResult{AgentName: "dev", Error: "cancelled", Type: string(ErrCancelledByUser), CancelledByUser: true},
		},
		{
			name:    "model handover",
			content: `{"agent_name":"dev","output":"ok","configured_model":"chatgpt:gpt-6.2-sol","model_handover":{"from_provider":"chatgpt","from_model":"gpt-6.2-sol","to_provider":"claude-bin","to_model":"opus-max","refusal":{"type":"cyber","code":"cyber_policy"}}}`,
			want: SpawnAgentResult{
				AgentName: "dev", Output: "ok", ConfiguredModel: "chatgpt:gpt-6.2-sol",
				ModelHandover: &ModelHandover{
					FromProvider: "chatgpt", FromModel: "gpt-6.2-sol",
					ToProvider: "claude-bin", ToModel: "opus-max",
					Refusal: &ModelHandoverRefusal{Type: "cyber", Code: "cyber_policy"},
				},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParseSpawnAgentResult(tt.content)
			if (err != nil) != tt.wantErr {
				t.Fatalf("error=%v wantErr=%v", err, tt.wantErr)
			}
			if !tt.wantErr && !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %#v want %#v", got, tt.want)
			}
		})
	}
}
