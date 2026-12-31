import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/preact';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import type { SessionStats, StatsChild } from '../api/endpoints';
import { StoreContext } from '../app/context';
import { initialProjection } from '../domain/response';
import { convertServerMessages } from '../domain/transcript';
import type { Session, ToolCall } from '../domain/types';
import { AppStore } from '../stores/app-store';
import { installSnapshot, projectSnapshot } from '../stores/response-recovery';
import { testConfig, testSession } from '../stores/store-test-fixtures';
import { activityChild, activitySnapshot } from '../test/activity-fixtures';
import { ActivitySheet } from './ActivitySheet';
import { Header } from './Header';
import { RuntimePicker } from './RuntimePicker';
import { StatsModal } from './StatsModal';
import { LazyModelSwapBoundary, Transcript } from './Transcript';

beforeAll(async () => {
  await LazyModelSwapBoundary.preload();
});

const CHILD_A = '20261231-212700-1a2b3c4df8ac9841';
const CHILD_B = '20261231-212701-9f9e8d7c6b5a4f3e';

let store: AppStore | undefined;
afterEach(() => {
  store?.dispose();
  store = undefined;
  localStorage.clear();
  vi.restoreAllMocks();
});

function createStore(sessionOverrides: Partial<Session> = {}) {
  const app = new AppStore(testConfig);
  store = app;
  const session = testSession({
    id: 's1',
    activeProvider: 'chatgpt',
    activeModel: 'gpt-6.2-sol-medium',
    activeEffort: 'medium',
    confirmedEffort: 'medium',
    messages: [],
    ...sessionOverrides,
  });
  app.providers.value = [
    {
      id: 'chatgpt',
      name: 'ChatGPT',
      models: [{ id: 'gpt-6.2-sol-medium', name: 'gpt-6.2-sol-medium' }],
    },
    {
      id: 'claude-bin',
      name: 'Claude',
      models: [{ id: 'opus-max', name: 'opus-max' }],
    },
  ];
  app.runtime.modelCatalogs.value = {
    chatgpt: [{ id: 'gpt-6.2-sol-medium', name: 'gpt-6.2-sol-medium', provider: 'chatgpt' }],
    'claude-bin': [{ id: 'opus-max', name: 'opus-max', provider: 'claude-bin' }],
  };
  app.endpoints.models = vi.fn(async (provider) => ({
    object: 'list',
    data: app.runtime.modelCatalogs.peek()[provider] || [],
  }));
  app.endpoints.diffComments = vi.fn(async () => ({ comments: [], transcript_rev: 0 }));
  app.sessions.value = [session];
  app.activeSessionId.value = session.id;
  app.draftActive.value = false;
  app.composer.syncRuntimeFromSession(session);
  return app;
}

function attachRun(app: AppStore, responseId = 'r1') {
  app.sessionStore.patch('s1', { activeRun: true, activeResponseId: responseId });
  app.runs.value = {
    ...app.runs.peek(),
    s1: initialProjection({
      responseId,
      sessionId: 's1',
      epoch: 1,
      status: 'streaming',
      lastSequence: 0,
      startedRev: 1,
      reconnects: 0,
    }),
  };
}

describe('refusal handover rendering and reconciliation', () => {
  it('renders an amber accessible refusal notice with Details above the existing divider as one row', async () => {
    const app = createStore();
    attachRun(app);
    const { container } = render(
      <StoreContext.Provider value={app}>
        <Transcript />
      </StoreContext.Provider>,
    );

    act(() => {
      app.applyResponseEvent('s1', {
        type: 'response.model_switch',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        boundary_id: 'r1:model-switch:1',
        from_provider: 'chatgpt',
        from_model: 'gpt-6.2-sol-medium',
        to_provider: 'claude-bin',
        to_model: 'opus-max',
        swap_status: 'succeeded',
        swap_strategy: 'refusal',
        refusal: {
          type: 'cyber',
          code: 'cyber_policy',
          message: 'This content was flagged for possible cybersecurity risk.',
        },
      });
    });

    const boundaries = container.querySelectorAll('.model-swap-divider');
    expect(boundaries).toHaveLength(1);
    const boundary = boundaries[0] as HTMLElement;
    expect(boundary.classList.contains('has-refusal')).toBe(true);
    expect(boundary.classList.contains('failed')).toBe(false);

    const refusalCard = boundary.querySelector('.model-swap-refusal') as HTMLElement;
    const dividerRow = boundary.querySelector('.model-swap-divider-row') as HTMLElement;
    expect(refusalCard).toBeTruthy();
    expect(dividerRow).toBeTruthy();
    // Refusal notice sits above the divider row within the same single row.
    expect(refusalCard.compareDocumentPosition(dividerRow) & Node.DOCUMENT_POSITION_FOLLOWING).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    );

    expect(refusalCard).toHaveTextContent(
      'chatgpt:gpt-6.2-sol-medium refused this request · cyber',
    );
    expect(dividerRow.querySelector('.model-swap-from')?.textContent).toBe(
      'chatgpt:gpt-6.2-sol-medium',
    );
    expect(dividerRow.querySelector('.model-swap-to')?.textContent).toBe('claude-bin:opus-max');
    expect(dividerRow.querySelector('.model-swap-detail')?.textContent).toBe('after refusal');

    const status = container.querySelector('.model-swap-status');
    expect(status).toHaveTextContent(
      'chatgpt:gpt-6.2-sol-medium refused this request (cyber); switched to claude-bin:opus-max after refusal',
    );

    const toggle = within(refusalCard).getByRole('button', { name: /Details/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    const detailsId = toggle.getAttribute('aria-controls');
    expect(detailsId).toBeTruthy();
    const detailsPanel = document.getElementById(detailsId!) as HTMLElement;
    expect(detailsPanel).toHaveAttribute('hidden');

    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(detailsPanel).not.toHaveAttribute('hidden');
    expect(detailsPanel).toHaveTextContent(
      'This content was flagged for possible cybersecurity risk.',
    );
    expect(detailsPanel).toHaveTextContent('cyber_policy');

    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(detailsPanel).toHaveAttribute('hidden');

    // Reconciling the durable row keeps one identical row with no duplicate divider.
    const durable = convertServerMessages([
      {
        id: 55,
        sequence: 5,
        role: 'event',
        parts: [
          {
            type: 'model_swap',
            model_swap: {
              boundary_id: 'r1:model-switch:1',
              from_provider: 'chatgpt',
              from_model: 'gpt-6.2-sol-medium',
              to_provider: 'claude-bin',
              to_model: 'opus-max',
              strategy: 'refusal',
              status: 'succeeded',
              refusal: {
                type: 'cyber',
                code: 'cyber_policy',
                message: 'This content was flagged for possible cybersecurity risk.',
              },
            },
          },
        ],
      },
    ]);
    act(() => {
      app.sessionStore.patch('s1', { messages: durable });
    });

    expect(container.querySelectorAll('.model-swap-divider')).toHaveLength(1);
    expect(container.querySelectorAll('.model-swap-refusal')).toHaveLength(1);
    expect(container.querySelector('[data-message-id="srv_55"]')).toBeTruthy();
  });

  it('handles optional refusal fields cleanly across reloaded and recovered views', () => {
    const app = createStore();
    const reloaded = convertServerMessages([
      {
        id: 70,
        sequence: 1,
        role: 'event',
        parts: [
          {
            type: 'model_swap',
            model_swap: {
              boundary_id: 'r0:model-switch:1',
              from_provider: 'anthropic',
              from_model: 'claude-sonnet',
              to_provider: 'grok',
              to_model: 'grok-4.7-high',
              strategy: 'refusal',
              status: 'succeeded',
              refusal: {},
            },
          },
        ],
      },
    ]);
    app.sessionStore.patch('s1', { messages: reloaded });

    const { container } = render(
      <StoreContext.Provider value={app}>
        <Transcript />
      </StoreContext.Provider>,
    );

    const card = container.querySelector('.model-swap-refusal') as HTMLElement;
    expect(card).toHaveTextContent('anthropic:claude-sonnet refused this request');
    expect(card).not.toHaveTextContent('·');
    expect(within(card).queryByRole('button', { name: /Details/i })).toBeNull();
    expect(container.querySelector('.model-swap-detail')?.textContent).toBe('after refusal');

    // Recovery snapshot with message-only refusal renders Details without a type dot.
    attachRun(app, 'r2');
    const snapshot = {
      id: 'r2',
      status: 'in_progress',
      provider: 'claude-bin',
      model: 'opus-max',
      last_sequence_number: 2,
      recovery: {
        messages: [
          {
            id: 'r2:model-switch:1',
            role: 'model-swap',
            boundary_id: 'r2:model-switch:1',
            from_provider: 'chatgpt',
            from_model: 'gpt-6.2-sol',
            to_provider: 'claude-bin',
            to_model: 'opus-max',
            swap_status: 'succeeded',
            swap_strategy: 'refusal',
            refusal: { message: 'Safety block without type.' },
          },
        ],
      },
    };
    act(() => {
      installSnapshot(
        app.runEngine,
        snapshot,
        projectSnapshot(snapshot, 's1', 'r2', app.runs.value.s1, testConfig),
      );
    });
    const recoveredBoundary = container.querySelector(
      '[data-message-id="r2:model-switch:1"]',
    ) as HTMLElement;
    expect(recoveredBoundary.querySelector('.model-swap-refusal-type')).toBeNull();
    expect(within(recoveredBoundary).getByRole('button', { name: /Details/i })).toBeVisible();
  });

  it('updates header, runtime picker, and open stats modal to target and does not regress on completion', async () => {
    const app = createStore({ parentSessionId: 'parent-root' });
    let statsModel = 'gpt-6.2-sol-medium';
    const baseMetrics = {
      input_tokens: 100,
      output_tokens: 20,
      cached_input_tokens: 0,
      cache_write_tokens: 0,
      tool_calls: 0,
      llm_turns: 1,
    };
    app.endpoints.sessionStats = vi.fn(async (): Promise<SessionStats> => ({
      metrics: baseMetrics,
      scope: 'runtime_local',
      models: [{ ...baseMetrics, model: statsModel }],
      sections: [],
    }));
    app.endpoints.sessionChildren = vi.fn(async () => ({ children: [] }));
    app.modal.value = 'stats';

    render(
      <StoreContext.Provider value={app}>
        <Header />
        <RuntimePicker />
        <StatsModal />
      </StoreContext.Provider>,
    );

    expect(screen.getByTitle('gpt-6.2-sol-medium')).toHaveTextContent('gpt-6.2-sol-medium');
    expect(
      screen.getByRole('button', { name: /Runtime settings: gpt-6\.2-sol-medium/ }),
    ).toBeVisible();
    await waitFor(() =>
      expect(
        within(screen.getByRole('region', { name: 'Model usage' })).getByRole('rowheader', {
          name: /gpt-6\.2-sol-medium/,
        }),
      ).toBeVisible(),
    );

    attachRun(app);
    statsModel = 'opus-max';
    act(() => {
      app.applyResponseEvent('s1', {
        type: 'response.model_switch',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        boundary_id: 'r1:model-switch:1',
        from_provider: 'chatgpt',
        from_model: 'gpt-6.2-sol-medium',
        from_reasoning_effort: 'medium',
        to_provider: 'claude-bin',
        to_model: 'opus-max',
        swap_status: 'succeeded',
        swap_strategy: 'refusal',
        refusal: { type: 'cyber', code: 'cyber_policy' },
      });
    });

    expect(screen.getByRole('button', { name: /Runtime settings: opus-max/ })).toBeVisible();
    await waitFor(() =>
      expect(
        within(screen.getByRole('region', { name: 'Model usage' })).getByRole('rowheader', {
          name: /opus-max/,
        }),
      ).toBeVisible(),
    );

    // Complete with stale pre-refusal model/provider: header, picker, and stats stay on target.
    act(() => {
      app.applyResponseEvent('s1', {
        type: 'response.completed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 2,
        response: {
          id: 'r1',
          provider: 'chatgpt',
          model: 'gpt-6.2-sol-medium',
          reasoning_effort: 'medium',
        },
      });
    });

    expect(screen.getByTitle('opus-max')).toHaveTextContent('opus-max');
    expect(screen.getByRole('button', { name: /Runtime settings: opus-max/ })).toBeVisible();
    expect(
      within(screen.getByRole('region', { name: 'Model usage' })).getByRole('rowheader', {
        name: /opus-max/,
      }),
    ).toBeVisible();
  });

  it('shows short refusal handover inline on spawn_agent and wait_agent cards and in ActivitySheet with no second row', async () => {
    const childA: StatsChild = {
      ...activityChild({
        session_id: CHILD_A,
        parent_session_id: 's1',
        parent_spawn_call_id: 'spawn-1',
        agent: 'developer',
        label: 'Audit auth',
        handle: 'ak7m4',
        model: 'claude-bin:opus-max',
        live: false,
        state: 'complete',
      }),
    };
    const childB: StatsChild = {
      ...activityChild({
        session_id: CHILD_B,
        parent_session_id: 's1',
        agent: 'reviewer',
        label: 'Check policy',
        handle: 'ap9x2',
        model: 'grok:grok-4.7-high',
        live: false,
        state: 'complete',
      }),
    };

    const spawnTool: ToolCall = {
      id: 'spawn-1',
      name: 'spawn_agent',
      status: 'done',
      arguments: JSON.stringify({ agent_name: 'developer', label: 'Audit auth' }),
      result: JSON.stringify({
        agent_name: 'developer',
        session_id: CHILD_A,
        handle: 'ak7m4',
        label: 'Audit auth',
        output: 'Completed safely.',
        model_handover: {
          from_provider: 'chatgpt',
          from_model: 'gpt-6.2-sol-medium',
          to_provider: 'claude-bin',
          to_model: 'opus-max',
          refusal: { type: 'cyber', code: 'cyber_policy' },
        },
      }),
    };
    const waitTool: ToolCall = {
      id: 'wait-1',
      name: 'wait_agent',
      status: 'done',
      arguments: JSON.stringify({ agent_ids: [CHILD_A, CHILD_B] }),
      result: JSON.stringify([
        {
          agent_id: CHILD_A,
          handle: 'ak7m4',
          label: 'Audit auth',
          agent_name: 'developer',
          status: 'completed',
          output: 'Done A',
        },
        {
          agent_id: CHILD_B,
          handle: 'ap9x2',
          label: 'Check policy',
          agent_name: 'reviewer',
          status: 'completed',
          output: 'Done B',
          model_handover: {
            from_provider: 'chatgpt',
            from_model: 'gpt-6.2-sol-medium',
            to_provider: 'grok',
            to_model: 'grok-4.7-high',
            refusal: {},
          },
        },
      ]),
    };

    const app = createStore({
      messages: [
        { id: 'g-spawn', role: 'tool-group', content: '', created: 1, tools: [spawnTool] },
        { id: 'g-wait', role: 'tool-group', content: '', created: 2, tools: [waitTool] },
      ],
    });
    app.childSessionStore.children.value = [childA, childB];
    app.childSessionStore.activitySessionId.value = 's1';
    app.childSessionStore.activity.value = activitySnapshot({
      session_id: 's1',
      agents: [childA, childB],
    });

    const { container } = render(
      <StoreContext.Provider value={app}>
        <Transcript />
        <ActivitySheet onClose={vi.fn()} />
      </StoreContext.Provider>,
    );

    // Spawn card shows handover inline on the same row (no second row).
    const spawnCard = container.querySelector('[data-tool-id="spawn-1"]') as HTMLElement;
    expect(spawnCard.querySelectorAll('.tool-row')).toHaveLength(1);
    expect(spawnCard.querySelector('.tool-summary')).toHaveTextContent(
      'Audit auth · refused (cyber) → claude-bin:opus-max',
    );
    expect(spawnCard.querySelector('.tool-handover')).toHaveTextContent(
      'refused (cyber) → claude-bin:opus-max',
    );

    // Wait card shows handover inline on the row and on the matching child when expanded.
    const waitCard = container.querySelector('[data-tool-id="wait-1"]') as HTMLElement;
    expect(waitCard.querySelectorAll('.tool-row')).toHaveLength(1);
    expect(waitCard.querySelector('.tool-summary')).toHaveTextContent(
      '2 subagents · refused → grok:grok-4.7-high',
    );
    fireEvent.click(within(waitCard).getByRole('button', { name: /^wait_agent/ }));
    const identity = await waitFor(() => {
      const node = waitCard.querySelector('.subagent-identity');
      expect(node).toBeTruthy();
      return node as HTMLElement;
    });
    expect(identity.children).toHaveLength(2);
    expect(identity.children[0]).not.toHaveTextContent('refused');
    expect(identity.children[1]).toHaveTextContent('refused → grok:grok-4.7-high');

    // ActivitySheet shows each handover inline in its existing agent row (no second row).
    const dialog = screen.getByRole('dialog', { name: 'Activity' });
    const rows = dialog.querySelectorAll('.activity-row');
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent('Audit auth');
    expect(rows[0].querySelector('.activity-handover')).toHaveTextContent(
      'refused (cyber) → claude-bin:opus-max',
    );
    expect(rows[1]).toHaveTextContent('Check policy');
    expect(rows[1].querySelector('.activity-handover')).toHaveTextContent(
      'refused → grok:grok-4.7-high',
    );
  });

  it('renders reloaded spawn_agent model_handover from server parts on both card and ActivitySheet', () => {
    const reloaded = convertServerMessages([
      {
        id: 10,
        sequence: 1,
        role: 'assistant',
        parts: [
          {
            type: 'tool_call',
            tool_call_id: 'spawn-reloaded',
            tool_name: 'spawn_agent',
            tool_arguments: JSON.stringify({ agent_name: 'developer', label: 'Reloaded audit' }),
          },
        ],
      },
      {
        id: 11,
        sequence: 2,
        role: 'tool',
        parts: [
          {
            type: 'tool_result',
            tool_call_id: 'spawn-reloaded',
            tool_name: 'spawn_agent',
            spawn_agent: {
              agent_name: 'developer',
              session_id: CHILD_A,
              handle: 'ak7m4',
              label: 'Reloaded audit',
              model_handover: {
                from_provider: 'chatgpt',
                from_model: 'gpt-6.2-sol-medium',
                to_provider: 'claude-bin',
                to_model: 'opus-max',
                refusal: { type: 'policy', code: 'invalid_prompt' },
              },
            },
          },
        ],
      },
    ]);
    const childA = activityChild({
      session_id: CHILD_A,
      parent_session_id: 's1',
      parent_spawn_call_id: 'spawn-reloaded',
      agent: 'developer',
      label: 'Reloaded audit',
      handle: 'ak7m4',
      model: 'claude-bin:opus-max',
      live: false,
      state: 'complete',
    });
    const app = createStore({ messages: reloaded });
    app.childSessionStore.children.value = [childA];
    app.childSessionStore.activitySessionId.value = 's1';
    app.childSessionStore.activity.value = activitySnapshot({
      session_id: 's1',
      agents: [childA],
    });

    const { container } = render(
      <StoreContext.Provider value={app}>
        <Transcript />
        <ActivitySheet onClose={vi.fn()} />
      </StoreContext.Provider>,
    );

    const spawnCard = container.querySelector('[data-tool-id="spawn-reloaded"]') as HTMLElement;
    expect(spawnCard.querySelectorAll('.tool-row')).toHaveLength(1);
    expect(spawnCard.querySelector('.tool-handover')).toHaveTextContent(
      'refused (policy) → claude-bin:opus-max',
    );
    const dialog = screen.getByRole('dialog', { name: 'Activity' });
    expect(dialog.querySelectorAll('.activity-row')).toHaveLength(1);
    expect(dialog.querySelector('.activity-handover')).toHaveTextContent(
      'refused (policy) → claude-bin:opus-max',
    );
  });
});
