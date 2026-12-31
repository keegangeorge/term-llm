package serve

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/session"
	"github.com/term-llm/term-llm/internal/testutil/must"
	"github.com/term-llm/term-llm/internal/testutil/sessiontest"
	"github.com/term-llm/term-llm/internal/tools"
)

func TestBeginResponseModelSwapRestoresWorkspace(t *testing.T) {
	for _, tc := range []struct {
		name            string
		requestedModel  string
		removeWorkspace bool
	}{
		{name: "effort-only switch", requestedModel: "old-model"},
		{name: "model switch", requestedModel: "new-model"},
		{name: "restoration failure rolls back", requestedModel: "new-model", removeWorkspace: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			srv, store := newServeProjectTestServer(t)
			project := &session.Project{Name: "Swap project", CanonicalDir: t.TempDir()}
			must.NoErr(t, store.CreateProject(ctx, project))
			sess := &session.Session{
				ID: session.NewID(), Provider: "mock", ProviderKey: "mock", Model: "old-model",
				Mode: session.ModeChat, Origin: session.OriginWeb,
				ProjectID: project.ID, CWD: project.CanonicalDir,
			}
			must.NoErr(t, store.Create(ctx, sess))
			newToolManager := func() *tools.ToolManager {
				t.Helper()
				cfg := tools.ToolConfig{Enabled: []string{tools.ReadFileToolName}, RequireExplicitWorkingDir: true}
				mgr, err := tools.NewToolManager(&cfg, nil)
				must.NoErr(t, err)
				return mgr
			}
			previous, prevProvider := newCloseTrackingServeRuntime()
			previous.providerKey, previous.defaultModel = "mock", "old-model"
			previous.store, previous.toolMgr = store, newToolManager()
			candidate, candProvider := newCloseTrackingServeRuntime()
			candidate.providerKey, candidate.defaultModel = "mock", tc.requestedModel
			candidate.store, candidate.toolMgr = store, newToolManager()
			manager := newServeSessionManager(time.Minute, 10, nil)
			t.Cleanup(manager.Close)
			srv.sessionMgr = manager
			putTestSession(manager, sess.ID, previous)
			srv.runtimeFactory = func(_ context.Context, request serveRuntimeRequest) (*serveRuntime, error) {
				// The previous runtime has already been restored by this point.
				// Make only the candidate's workspace initialization fail.
				if tc.removeWorkspace {
					if err := os.RemoveAll(project.CanonicalDir); err != nil {
						return nil, err
					}
				}
				return candidate, nil
			}

			must.NoErr(t, srv.ensureRuntimeBaseDirForSession(ctx, sess.ID, previous))
			previous.toolMgr.ApprovalMgr.WorkspacePromptFunc = func(string) (tools.WorkspaceApprovalResult, error) {
				return tools.WorkspaceApprovalResult{Approved: true}, nil
			}
			path := filepath.Join(project.CanonicalDir, "file.txt")
			must.NoErr(t, os.WriteFile(path, []byte("workspace fixture"), 0o600))
			if outcome, err := previous.toolMgr.ApprovalMgr.CheckPathApproval(tools.ReadFileToolName, path, path, false); err != nil || outcome != tools.ProceedAlways {
				t.Fatalf("confirm primary workspace: outcome=%v err=%v", outcome, err)
			}
			grantsBefore, err := store.ListWorkspaceGrants(ctx, sess.ID)
			if err != nil || len(grantsBefore) != 1 {
				t.Fatalf("initial workspace grants = %#v, err=%v", grantsBefore, err)
			}
			candidate.toolMgr.ApprovalMgr.WorkspacePromptFunc = func(string) (tools.WorkspaceApprovalResult, error) {
				t.Error("model switch requested another primary workspace approval")
				return tools.WorkspaceApprovalResult{}, nil
			}

			plan := responseModelSwapPlan{
				enabled: true, previousProvider: "mock", previousModel: "old-model", previousEffort: "medium",
				requestedProvider: "mock", requestedModel: tc.requestedModel, requestedEffort: "high",
			}
			swap, err := srv.beginResponseModelSwap(ctx, sess.ID, plan, []core.Message{core.UserText("continue")})
			if swap != nil {
				t.Cleanup(swap.markRolledBack)
			}
			if tc.removeWorkspace {
				if err == nil || swap != nil {
					t.Fatalf("workspace restoration should fail: swap=%p err=%v", swap, err)
				}
				if current, ok := manager.Get(sess.ID); !ok || current != previous {
					t.Fatalf("rollback runtime = %p, want previous %p", current, previous)
				}
				if !candProvider.closed.Load() || prevProvider.closed.Load() {
					t.Fatalf("rollback cleanup: candidate closed=%v, previous closed=%v", candProvider.closed.Load(), prevProvider.closed.Load())
				}
				return
			}
			must.NoErr(t, err)
			if got := swap.candidate.toolMgr.BaseDir(); !sameServePath(got, project.CanonicalDir) {
				t.Fatalf("candidate working directory = %q, want %q", got, project.CanonicalDir)
			}
			approval := swap.candidate.toolMgr.ApprovalMgr
			capabilities := approval.WorkspaceCapabilities()
			if len(capabilities) != 1 || !capabilities[0].Primary || capabilities[0].Status != "confirmed" || !sameServePath(capabilities[0].Path, project.CanonicalDir) {
				t.Fatalf("candidate lost confirmed primary workspace: %#v", capabilities)
			}
			if outcome, err := approval.CheckPathApproval(tools.ReadFileToolName, path, path, false); err != nil || outcome != tools.ProceedAlways {
				t.Fatalf("resumed path approval: outcome=%v err=%v", outcome, err)
			}
			grant, err := approval.GrantWorkspace(ctx, project.CanonicalDir, session.WorkspaceAccessWrite, "continue work in the same project")
			if err != nil || grant.Changed || !grant.Persisted || !grant.Capability.Primary {
				t.Fatalf("grant of existing primary was not idempotent: %#v, err=%v", grant, err)
			}
			grantsAfter, err := store.ListWorkspaceGrants(ctx, sess.ID)
			if err != nil || !reflect.DeepEqual(grantsAfter, grantsBefore) {
				t.Fatalf("swap changed persisted grants: before=%#v after=%#v err=%v", grantsBefore, grantsAfter, err)
			}
		})
	}
}

func TestModelSwapStartMessageNamesEffortOnlyChange(t *testing.T) {
	plan := responseModelSwapPlan{
		previousProvider:  "chatgpt",
		previousModel:     "gpt-5.6-sol",
		previousEffort:    "medium",
		requestedProvider: "chatgpt",
		requestedModel:    "gpt-5.6-sol",
		requestedEffort:   "high",
	}
	got := plan.startMessage(nil)
	want := "Switching reasoning effort on chatgpt:gpt-5.6-sol: medium → high; trying existing context…"
	if got != want {
		t.Fatalf("startMessage() = %q, want %q", got, want)
	}
}

func TestModelSwapStartMessageIncludesEffortWhenModelAlsoChanges(t *testing.T) {
	plan := responseModelSwapPlan{
		previousProvider:  "chatgpt",
		previousModel:     "gpt-5.6-sol",
		previousEffort:    "",
		requestedProvider: "chatgpt",
		requestedModel:    "gpt-5.6-luna",
		requestedEffort:   "high",
	}
	got := plan.startMessage(nil)
	want := "Switching model: chatgpt:gpt-5.6-sol / auto → chatgpt:gpt-5.6-luna / high; trying existing context…"
	if got != want {
		t.Fatalf("startMessage() = %q, want %q", got, want)
	}
}

// The swap fallback must load what runtime hydration loads: the active
// context. A whole-transcript read fed archived rows to the model and, through
// ReplaceMessages, copied them into the compacted session's active tail.
func TestLoadPersistedLLMHistoryReturnsActiveContext(t *testing.T) {
	store := sessiontest.New(t)
	ctx := context.Background()
	sess := &session.Session{ID: session.NewID(), Provider: "p", Model: "m", Mode: session.ModeChat}
	must.NoErr(t, store.Create(ctx, sess))
	for _, msg := range []core.Message{core.UserText("archived prompt"), core.AssistantText("archived reply")} {
		must.NoErr(t, store.AddMessage(ctx, sess.ID, session.NewMessage(sess.ID, msg, -1)))
	}
	must.NoErr(t, store.CompactMessages(ctx, sess.ID, []session.Message{
		*session.NewMessage(sess.ID, core.UserText("summary"), -1),
		*session.NewMessage(sess.ID, core.AssistantText("ack"), -1),
	}))

	got := (&serveServer{store: store}).loadPersistedLLMHistory(ctx, sess.ID)
	if len(got) != 2 || core.MessageText(got[0]) != "summary" || core.MessageText(got[1]) != "ack" {
		t.Fatalf("history = %+v, want only the active context [summary ack]", got)
	}
}
