import { beforeEach, describe, expect, it, vi } from 'vitest';
import { effect } from '@preact/signals';
import type { AppConfig } from '../app/config';
import { initialProjection } from '../domain/response';
import type { Session } from '../domain/types';
import { AppStore } from './app-store';
import { installSnapshot, mergeTranscript, projectSnapshot } from './response-recovery';

const config: AppConfig = {
  prefix: '/ui',
  version: 'v1',
  sidebarCategories: ['all'],
  agentName: '',
  agentNames: [],
  title: '',
  locationSharing: true,
  worktrees: true,
  hub: null,
  vapidKey: '',
};

function makeSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 's1',
    title: 'Shared Session',
    name: '',
    mode: 'chat',
    origin: 'web',
    archived: false,
    pinned: false,
    created: 1,
    lastMessageAt: 1,
    messages: [],
    activeProvider: 'provider-a',
    activeModel: 'model-a',
    activeEffort: 'high',
    confirmedEffort: 'high',
    activeRun: false,
    activeResponseId: null,
    lastResponseId: 'resp_prev',
    ...overrides,
  };
}

function setupFollower(sessionOverrides: Partial<Session> = {}) {
  const store = new AppStore(config);
  const session = makeSession(sessionOverrides);
  store.sessions.value = [session];
  store.activeSessionId.value = session.id;
  store.draftActive.value = false;
  store.providers.value = [
    { id: 'provider-a', name: 'Provider A', models: [{ id: 'model-a', name: 'Model A' }] },
    { id: 'provider-b', name: 'Provider B', models: [{ id: 'model-b', name: 'Model B' }] },
    { id: 'provider-c', name: 'Provider C', models: [{ id: 'model-c', name: 'Model C' }] },
  ];
  store.endpoints.models = vi.fn(async (provider) => ({
    object: 'list',
    data: [{ id: provider === 'provider-b' ? 'model-b' : 'model-a', name: provider }],
  }));
  store.composer.syncRuntimeFromSession(session);
  return store;
}

function attachActiveRun(store: AppStore, sessionId = 's1', responseId = 'r1') {
  store.sessionStore.patch(sessionId, { activeRun: true, activeResponseId: responseId });
  store.runs.value = {
    ...store.runs.peek(),
    [sessionId]: initialProjection({
      responseId,
      sessionId,
      epoch: 1,
      status: 'streaming',
      lastSequence: 0,
      startedRev: 1,
      reconnects: 0,
    }),
  };
}

beforeEach(() => localStorage.clear());

describe('cross-window committed runtime sync', () => {
  it('does not rewind a nested effort change when the opening switch settles', () => {
    const store = setupFollower();
    attachActiveRun(store);
    const apply = (type: string, sequence_number: number, fields: Record<string, unknown>) =>
      store.applyResponseEvent('s1', {
        type,
        response_id: 'r1',
        run_epoch: 1,
        sequence_number,
        ...fields,
      });
    const opening = {
      boundary_id: 'r1:model-swap',
      from_model: 'model-a',
      to_model: 'model-b',
      to_provider: 'provider-b',
      to_reasoning_effort: 'low',
    };
    try {
      apply('response.created', 1, {
        response: { id: 'r1', provider: 'provider-b', model: 'model-b', reasoning_effort: 'low' },
      });
      apply('response.model_switch', 2, { ...opening, swap_status: 'started' });
      apply('response.model_switch', 3, {
        ...opening,
        boundary_id: 'toolrun_nested:model-switch:1',
        from_model: 'model-b',
        to_reasoning_effort: '',
        swap_status: 'succeeded',
      });
      expect(store.activeSession.value?.confirmedEffort).toBe('');
      apply('response.model_switch', 4, { ...opening, swap_status: 'succeeded' });
      expect(store.activeSession.value?.confirmedEffort).toBe('');
      apply('response.model_swap.progress', 5, {
        stage: 'complete',
        target_provider: 'provider-b',
        target_model: 'model-b',
        target_effort: 'low',
      });
      expect(store.activeSession.value?.confirmedEffort).toBe('');
      apply('response.completed', 6, {
        response: { id: 'r1', provider: 'provider-b', model: 'model-b', reasoning_effort: '' },
      });
      expect(store.activeSession.value).toMatchObject({ confirmedEffort: '', activeRun: false });
    } finally {
      store.dispose();
    }
  });

  it.each(['failed', 'cancelled'])(
    'reconciles a nested %s outcome without adopting its target runtime',
    (swapStatus) => {
      const store = setupFollower();
      attachActiveRun(store);
      const boundaryId = 'toolrun_nested:model-switch:1';
      const fields = {
        boundary_id: boundaryId,
        from_model: 'model-a',
        to_model: 'model-b',
        to_provider: 'provider-b',
        to_reasoning_effort: 'low',
      };
      const apply = (sequence_number: number, outcome: string, patch = {}) =>
        store.applyResponseEvent('s1', {
          type: 'response.model_switch',
          response_id: 'r1',
          run_epoch: 1,
          sequence_number,
          ...fields,
          ...patch,
          swap_status: outcome,
        });
      const snapshot = (sequence: number, status: string) => ({
        last_sequence_number: sequence,
        recovery: {
          messages: [
            {
              id: 'recovered',
              role: 'model-swap',
              ...fields,
              swap_status: status,
            },
          ],
        },
      });
      try {
        apply(1, 'succeeded');
        const [live] = store.runs.value.s1.messages;
        store.sessionStore.patch('s1', { messages: [{ ...live, id: 'saved', durableRowId: 62 }] });
        if (swapStatus === 'cancelled') store.runEngine.locallyStoppedResponses.add('r1');
        apply(2, swapStatus, {
          to_model: 'model-c',
          to_provider: 'provider-c',
          to_reasoning_effort: 'high',
        });
        expect(store.runs.value.s1.messages).toEqual([
          expect.objectContaining({ id: boundaryId, swapStatus, eventSequence: 2 }),
        ]);
        expect(store.visibleMessages.value).toEqual([
          expect.objectContaining({ id: 'saved', durableRowId: 62, swapStatus }),
        ]);
        expect(store.activeSession.value).toMatchObject({
          activeModel: 'model-b',
          confirmedEffort: 'low',
        });
        const current = store.runs.value.s1;
        expect(
          projectSnapshot(snapshot(2, swapStatus), 's1', 'r1', current, config).next.messages[0]
            .swapStatus,
        ).toBe(swapStatus);
        expect(
          projectSnapshot(snapshot(1, 'succeeded'), 's1', 'r1', current, config).next.messages[0]
            .swapStatus,
        ).toBe(swapStatus);
      } finally {
        store.dispose();
      }
    },
  );

  it.each(['SSE', 'snapshot'])('overlays a settled %s switch onto the saved row', (source) => {
    const store = setupFollower();
    const boundaryId = 'r1:model-swap';
    const saved = {
      id: 'saved',
      boundaryId,
      durableRowId: 42,
      serverSeq: 8,
      role: 'model-swap' as const,
      content: 'trying',
      created: 1,
      fromModel: 'model-a',
      toModel: 'model-b',
      swapStatus: 'started',
    };
    store.sessionStore.patch('s1', { messages: [saved] });
    attachActiveRun(store);
    const fields = { boundary_id: boundaryId, from_model: 'model-a', to_model: 'model-b' };
    const outcome = { swap_status: 'failed', swap_strategy: 'handover' };
    try {
      if (source === 'SSE') {
        store.applyResponseEvent('s1', {
          type: 'response.model_switch',
          response_id: 'r1',
          run_epoch: 1,
          sequence_number: 1,
          ...fields,
          swap_status: 'started',
        });
        store.applyResponseEvent('s1', {
          type: 'response.model_switch',
          response_id: 'r1',
          run_epoch: 1,
          sequence_number: 2,
          ...fields,
          ...outcome,
          message: 'rolled back',
        });
      } else {
        const snapshot = {
          last_sequence_number: 8,
          recovery: {
            messages: [
              {
                id: 'recovered',
                role: 'model-swap',
                content: 'rolled back',
                ...fields,
                ...outcome,
              },
            ],
          },
        };
        installSnapshot(
          store.runEngine,
          snapshot,
          projectSnapshot(snapshot, 's1', 'r1', store.runs.value.s1, config),
        );
      }
      expect(store.visibleMessages.value).toEqual([
        expect.objectContaining({
          ...saved,
          content: 'rolled back',
          swapStatus: 'failed',
          swapStrategy: 'handover',
        }),
      ]);
    } finally {
      store.dispose();
    }
  });

  it.each(['cancelled', 'failed'])(
    'applies restored runtime from a %s terminal response',
    (outcome) => {
      const store = setupFollower();
      attachActiveRun(store);
      const runtimeOnUnlock: Array<string | undefined> = [];
      const stopWatching = effect(() => {
        if (!store.runActive.value) runtimeOnUnlock.push(store.activeSession.peek()?.activeModel);
      });
      const apply = (type: string, sequence_number: number, response: Record<string, unknown>) =>
        store.applyResponseEvent('s1', {
          type,
          response_id: 'r1',
          run_epoch: 1,
          sequence_number,
          response,
        });
      try {
        apply('response.created', 1, {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: 'low',
        });
        expect(store.activeSession.value).toMatchObject({
          activeModel: 'model-b',
          activeRun: true,
        });
        apply(`response.${outcome}`, 2, {
          id: 'r1',
          provider: 'provider-a',
          model: 'model-a',
          reasoning_effort: '',
        });
        expect(store.activeSession.value).toMatchObject({
          activeRun: false,
          activeProvider: 'provider-a',
          activeModel: 'model-a',
          confirmedEffort: '',
          activeEffort: '',
        });
        expect(runtimeOnUnlock).toEqual(['model-a']);
        expect(store.selectedModel.value).toBe('model-a');
      } finally {
        stopWatching();
        store.dispose();
      }
    },
  );

  it.each(['cancelled', 'failed'])(
    'keeps runtime on a legacy %s frame without runtime fields',
    (outcome) => {
      const store = setupFollower();
      attachActiveRun(store);
      try {
        store.applyResponseEvent('s1', {
          type: `response.${outcome}`,
          response_id: 'r1',
          run_epoch: 1,
          sequence_number: 1,
        });
        expect(store.activeSession.value).toMatchObject({
          activeRun: false,
          activeProvider: 'provider-a',
          activeModel: 'model-a',
          confirmedEffort: 'high',
          activeEffort: 'high',
        });
      } finally {
        store.dispose();
      }
    },
  );

  it('keeps shifted handover rows unique and ordered after refreshing the transcript', () => {
    const store = setupFollower();
    attachActiveRun(store);
    const boundaryId = 'r1:model-swap';
    const user = {
      id: 41,
      role: 'user',
      sequence: 5,
      client_message_id: 'client-1',
      parts: [{ type: 'text', text: 'question' }],
    };
    const marker = (status: string, sequence: number) => ({
      id: 42,
      role: 'event',
      sequence,
      parts: [
        {
          type: 'model_swap',
          model_swap: {
            boundary_id: boundaryId,
            from_model: 'model-a',
            to_model: 'model-b',
            status,
          },
        },
      ],
    });
    const install = (rev: number, messages: object[]) =>
      mergeTranscript(
        {
          selected_session: { id: 's1', compaction_count: rev - 1 },
          selected_transcript: { bodies: { rev, messages } },
        },
        's1',
        0,
        true,
        store.sessionStore,
        store.runs,
        new Set(),
      );
    try {
      const run = store.runs.value.s1;
      store.runs.value = {
        s1: {
          ...run,
          messages: [
            {
              id: 'optimistic',
              role: 'user',
              content: 'question',
              created: 1,
              clientMessageId: 'client-1',
            },
            {
              id: boundaryId,
              role: 'model-swap',
              content: '',
              created: 2,
              responseId: 'r1',
              boundaryId,
              swapStatus: 'succeeded',
            },
          ],
        },
      };
      install(1, [user, marker('started', 6)]);
      const oldRows = store.visibleMessages.value.map(({ id, serverSeq }) => [id, serverSeq]);
      expect(oldRows.map(([, sequence]) => sequence)).toEqual([5, 6]);
      install(2, [
        { id: 43, role: 'user', sequence: 5, parts: [{ type: 'text', text: 'handover briefing' }] },
        {
          id: 44,
          role: 'assistant',
          sequence: 6,
          compaction_tail: true,
          parts: [{ type: 'text', text: 'acknowledgement' }],
        },
        { ...user, sequence: 7 },
        marker('succeeded', 8),
      ]);
      expect(store.visibleMessages.value.map(({ id, serverSeq }) => [id, serverSeq])).toEqual([
        [expect.any(String), 5],
        [oldRows[0][0], 7],
        [oldRows[1][0], 8],
      ]);
      expect(store.visibleMessages.value[0].content).toBe('handover briefing');
    } finally {
      store.dispose();
    }
  });

  it('follows cross-provider handover from real response.created -> complete -> completed and sends without model_swap', async () => {
    const store = setupFollower();
    attachActiveRun(store);
    const sendRequests: Array<Record<string, unknown>> = [];
    store.endpoints.createResponse = vi.fn(async (body) => {
      sendRequests.push(body);
      throw new Error('stop after capturing request');
    });
    try {
      // Server sends provisional target runtime in response.created before handover commits.
      store.applyResponseEvent('s1', {
        type: 'response.created',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: '',
        },
      });
      // Follower stays on committed runtime until handover commits.
      expect(store.selectedProvider.value).toBe('provider-a');
      expect(store.selectedModel.value).toBe('model-a');
      expect(store.selectedEffort.value).toBe('high');

      store.applyResponseEvent('s1', {
        type: 'response.model_swap.progress',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 2,
        stage: 'complete',
        message: 'Switched to provider-b / model-b',
        previous_provider: 'provider-a',
        previous_model: 'model-a',
        previous_effort: 'high',
        target_provider: 'provider-b',
        target_model: 'model-b',
        target_effort: '',
      });

      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
      expect(store.endpoints.models).toHaveBeenCalledWith('provider-b', expect.any(AbortSignal));

      store.applyResponseEvent('s1', {
        type: 'response.completed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 3,
        response: {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: '',
        },
      });
      store.sessionStore.patch('s1', { activeRun: false, activeResponseId: null });
      store.runs.value = {};

      store.prompt.value = 'follow-up from window 2';
      await store.send({ fromComposer: true });

      expect(sendRequests).toHaveLength(1);
      expect(sendRequests[0].provider).toBe('provider-b');
      expect(sendRequests[0].model).toBe('model-b');
      expect(sendRequests[0].reasoning_effort).toBeUndefined();
      expect(sendRequests[0].model_swap).toBeUndefined();
    } finally {
      store.dispose();
    }
  });

  it('keeps a follower on provider-a when response.created is followed by a failed handover rollback', () => {
    const store = setupFollower();
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.created',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: 'low',
        },
      });
      store.applyResponseEvent('s1', {
        type: 'response.model_swap.progress',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 2,
        stage: 'failed',
        message: 'Handover failed',
        previous_provider: 'provider-a',
        previous_model: 'model-a',
        previous_effort: 'high',
        target_provider: 'provider-b',
        target_model: 'model-b',
        target_effort: 'low',
      });

      expect(store.activeSession.value).toMatchObject({
        activeProvider: 'provider-a',
        activeModel: 'model-a',
        activeEffort: 'high',
      });
      expect(store.selectedProvider.value).toBe('provider-a');
      expect(store.selectedModel.value).toBe('model-a');
      expect(store.selectedEffort.value).toBe('high');
    } finally {
      store.dispose();
    }
  });

  it('preserves the initiating window retry target across failed live frames, snapshot recovery, and loadSession', async () => {
    const store = setupFollower();
    // Initiator picked provider-b / model-b / low before submitting.
    store.setPreference('provider', 'provider-b');
    store.setPreference('model', 'model-b');
    store.setPreference('effort', 'low');
    attachActiveRun(store);
    const internals = store as unknown as {
      streamResponse(responseId: string, sessionId: string, after: number): Promise<void>;
    };
    internals.streamResponse = vi.fn(async () => undefined);
    store.endpoints.sessionState = vi.fn(async () => ({
      provider: 'provider-b',
      model: 'model-b',
      reasoning_effort: '',
    }));
    store.endpoints.selectedSession = vi.fn(async () => ({
      selected_session: { id: 's1', provider: 'provider-b', model: 'model-b', transcript_rev: 2 },
      selected_transcript: { bodies: { rev: 2, messages: [] } },
    }));
    store.endpoints.response = vi.fn(async () => ({
      id: 'r1',
      status: 'failed',
      provider: 'provider-a',
      model: 'model-a',
      reasoning_effort: 'high',
      last_sequence_number: 5,
      recovery: {},
    }));
    store.endpoints.sessionState = vi.fn(async () => ({
      provider: 'provider-a',
      model: 'model-a',
      reasoning_effort: 'high',
      last_response_id: 'resp_prev',
    }));
    store.endpoints.selectedSession = vi.fn(async () => ({
      selected_session: {
        id: 's1',
        provider: 'provider-a',
        model: 'model-a',
        transcript_rev: 2,
      },
      selected_transcript: { bodies: { rev: 2, messages: [] } },
    }));
    try {
      // Provisional response.created puts target on session, then window misses live failed frame
      // and recovers a terminal failed snapshot naming provider-a.
      store.applyResponseEvent('s1', {
        type: 'response.created',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: 'low',
        },
      });
      await store.runEngine.resumeResponse('s1', 'r1');
      await store.loadSession('s1');

      expect(store.activeSession.value).toMatchObject({
        activeProvider: 'provider-a',
        activeModel: 'model-a',
        activeEffort: 'high',
      });
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('low');
    } finally {
      store.dispose();
    }
  });

  it('follows subsequent remote handovers in a window that previously initiated a successful swap', () => {
    const store = setupFollower();
    // Window 1 initiates A -> B.
    store.setPreference('provider', 'provider-b');
    store.setPreference('model', 'model-b');
    store.setPreference('effort', 'low');
    attachActiveRun(store, 's1', 'r1');
    try {
      store.applyResponseEvent('s1', {
        type: 'response.completed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: 'low',
        },
      });
      // Later, Window 2 hands over B -> C.
      attachActiveRun(store, 's1', 'r2');
      store.applyResponseEvent('s1', {
        type: 'response.model_swap.progress',
        response_id: 'r2',
        run_epoch: 1,
        sequence_number: 1,
        stage: 'complete',
        message: 'Switched to provider-c / model-c',
        previous_provider: 'provider-b',
        previous_model: 'model-b',
        previous_effort: 'low',
        target_provider: 'provider-c',
        target_model: 'model-c',
        target_effort: '',
      });

      expect(store.selectedProvider.value).toBe('provider-c');
      expect(store.selectedModel.value).toBe('model-c');
      expect(store.selectedEffort.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('follows same-provider model switches over live SSE', () => {
    const store = setupFollower();
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.model_switch',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        from_provider: 'provider-a',
        from_model: 'model-a',
        from_reasoning_effort: 'high',
        to_model: 'model-a-2',
        to_reasoning_effort: 'medium',
        boundary_id: 'r1:model-switch:1',
      });

      expect(store.selectedProvider.value).toBe('provider-a');
      expect(store.selectedModel.value).toBe('model-a-2');
      expect(store.selectedEffort.value).toBe('medium');
    } finally {
      store.dispose();
    }
  });

  it('follows committed runtime when an unattached window catches up via loadSession even with unsent draft text', async () => {
    const store = setupFollower();
    // Typing unsent text stamps the draft with the old effort; remote model swap must still update effort.
    store.prompt.value = 'half-written reply in window 2';
    store.composer.persist();
    store.endpoints.sessionState = vi.fn(async () => ({
      provider: 'provider-b',
      model: 'model-b',
      reasoning_effort: '',
      last_response_id: 'resp_after',
    }));
    store.endpoints.selectedSession = vi.fn(async () => ({
      selected_session: {
        id: 's1',
        provider: 'provider-b',
        model: 'model-b',
        transcript_rev: 3,
      },
      selected_transcript: { bodies: { rev: 3, messages: [] } },
    }));
    try {
      await store.loadSession('s1');
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('stays on target when the target also fails after a refusal handover', () => {
    const store = setupFollower({
      activeProvider: 'provider-a',
      activeModel: 'model-a',
      activeEffort: 'high',
      confirmedEffort: 'high',
    });
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.model_switch',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        boundary_id: 'r1:model-switch:1',
        from_provider: 'provider-a',
        from_model: 'model-a',
        from_reasoning_effort: 'high',
        to_provider: 'provider-b',
        to_model: 'model-b',
        to_reasoning_effort: '',
        swap_status: 'succeeded',
        swap_strategy: 'refusal',
        refusal: { type: 'cyber', code: 'cyber_policy' },
      });
      store.applyResponseEvent('s1', {
        type: 'response.failed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 2,
        error: { message: 'Target refused too' },
        response: {
          id: 'r1',
          provider: 'provider-a',
          model: 'model-a',
          reasoning_effort: 'high',
        },
      });
      expect(store.activeSession.value).toMatchObject({
        activeRun: false,
        activeProvider: 'provider-b',
        activeModel: 'model-b',
        activeEffort: '',
      });
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('clears stale effort on catalog refresh before loadSession and then adopts confirmedEffort', async () => {
    const store = setupFollower();
    store.endpoints.sessions = vi.fn(async () => ({
      data: [
        {
          id: 's1',
          provider: 'provider-b',
          model: 'model-b',
          transcript_rev: 3,
        },
      ],
    }));
    store.endpoints.sessionState = vi.fn(async () => ({
      provider: 'provider-b',
      model: 'model-b',
      reasoning_effort: 'medium',
      last_response_id: 'resp_after',
    }));
    store.endpoints.selectedSession = vi.fn(async () => ({
      selected_session: {
        id: 's1',
        provider: 'provider-b',
        model: 'model-b',
        transcript_rev: 3,
      },
      selected_transcript: { bodies: { rev: 3, messages: [] } },
    }));
    try {
      await store.refreshSidebar();
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');

      await store.loadSession('s1');
      expect(store.selectedEffort.value).toBe('medium');
    } finally {
      store.dispose();
    }
  });

  it('follows committed runtime when refreshSessionMessages lands first', async () => {
    const store = setupFollower();
    store.endpoints.sessionState = vi.fn(async () => ({
      provider: 'provider-b',
      model: 'model-b',
      reasoning_effort: 'low',
      last_response_id: 'resp_after',
    }));
    store.endpoints.selectedSession = vi.fn(async () => ({
      selected_session: {
        id: 's1',
        provider: 'provider-b',
        model: 'model-b',
        transcript_rev: 4,
      },
      selected_transcript: { bodies: { rev: 4, messages: [] } },
    }));
    try {
      await store.runEngine.refreshSessionMessages('s1');
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('low');
    } finally {
      store.dispose();
    }
  });

  it('follows committed runtime on terminal snapshot recovery but not on provisional in_progress snapshots', async () => {
    const store = setupFollower();
    attachActiveRun(store);
    const internals = store as unknown as {
      streamResponse(responseId: string, sessionId: string, after: number): Promise<void>;
    };
    internals.streamResponse = vi.fn(async () => undefined);
    store.endpoints.response = vi
      .fn()
      .mockResolvedValueOnce({
        id: 'r1',
        status: 'in_progress',
        provider: 'provider-b',
        model: 'model-b',
        reasoning_effort: '',
        last_sequence_number: 5,
        recovery: {},
      })
      .mockResolvedValueOnce({
        id: 'r1',
        status: 'completed',
        provider: 'provider-b',
        model: 'model-b',
        reasoning_effort: '',
        last_sequence_number: 6,
        recovery: {},
      });
    try {
      await store.runEngine.resumeResponse('s1', 'r1');
      expect(store.selectedProvider.value).toBe('provider-a');
      expect(store.selectedModel.value).toBe('model-a');

      await store.runEngine.resumeResponse('s1', 'r1');
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('preserves a deliberate local model override in an idle window when remote runtime changes', async () => {
    const store = setupFollower();
    store.setPreference('provider', 'provider-c');
    store.setPreference('model', 'model-c');
    store.endpoints.sessionState = vi.fn(async () => ({
      provider: 'provider-b',
      model: 'model-b',
      reasoning_effort: 'low',
      last_response_id: 'resp_after',
    }));
    store.endpoints.selectedSession = vi.fn(async () => ({
      selected_session: {
        id: 's1',
        provider: 'provider-b',
        model: 'model-b',
        transcript_rev: 3,
      },
      selected_transcript: { bodies: { rev: 3, messages: [] } },
    }));
    try {
      await store.loadSession('s1');
      expect(store.selectedProvider.value).toBe('provider-c');
      expect(store.selectedModel.value).toBe('model-c');
      expect(store.selectedEffort.value).toBe('high');
    } finally {
      store.dispose();
    }
  });

  it('does not pin an Auto picker to a concrete default model on first completion', () => {
    const store = new AppStore(config);
    const session = makeSession({
      activeProvider: '',
      activeModel: '',
      activeEffort: '',
      confirmedEffort: undefined,
    });
    store.sessions.value = [session];
    store.activeSessionId.value = 's1';
    store.draftActive.value = false;
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.completed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-a',
          model: 'model-a',
          reasoning_effort: '',
        },
      });
      expect(store.selectedProvider.value).toBe('');
      expect(store.selectedModel.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('follows remote handovers even when the session stored a suffixed model id migrated in the picker', () => {
    const store = setupFollower({
      activeProvider: 'provider-a',
      activeModel: 'gpt-5-high',
      activeEffort: '',
      confirmedEffort: undefined,
    });
    // Simulate RuntimeStore.applyModels splitting gpt-5-high -> gpt-5 + high.
    store.setPreference('model', 'gpt-5', false);
    store.setPreference('effort', 'high', false);
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.completed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-b',
          model: 'model-b',
          reasoning_effort: 'low',
        },
      });
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('low');
    } finally {
      store.dispose();
    }
  });

  it('never updates the global picker when a background session changes runtime', () => {
    const store = setupFollower();
    const other = makeSession({
      id: 's2',
      title: 'Background',
      activeProvider: 'provider-a',
      activeModel: 'model-a',
    });
    store.sessions.value = [...store.sessions.peek(), other];
    attachActiveRun(store, 's2', 'r2');
    try {
      store.applyResponseEvent('s2', {
        type: 'response.model_swap.progress',
        response_id: 'r2',
        run_epoch: 1,
        sequence_number: 1,
        stage: 'complete',
        message: 'Switched background session',
        previous_provider: 'provider-a',
        previous_model: 'model-a',
        previous_effort: 'high',
        target_provider: 'provider-b',
        target_model: 'model-b',
        target_effort: '',
      });

      expect(store.selectedProvider.value).toBe('provider-a');
      expect(store.selectedModel.value).toBe('model-a');
      expect(store.selectedEffort.value).toBe('high');
    } finally {
      store.dispose();
    }
  });

  it('updates header and picker to target on live refusal handover and does not regress on completion', () => {
    const store = setupFollower({
      activeProvider: 'provider-a',
      activeModel: 'model-a',
      activeEffort: 'high',
      confirmedEffort: 'high',
    });
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.created',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        response: {
          id: 'r1',
          provider: 'provider-a',
          model: 'model-a',
          reasoning_effort: 'high',
        },
      });
      store.applyResponseEvent('s1', {
        type: 'response.model_switch',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 2,
        boundary_id: 'r1:model-switch:1',
        from_provider: 'provider-a',
        from_model: 'model-a',
        from_reasoning_effort: 'high',
        to_provider: 'provider-b',
        to_model: 'model-b',
        swap_status: 'succeeded',
        swap_strategy: 'refusal',
        refusal: {
          type: 'cyber',
          code: 'cyber_policy',
          message: 'This content was flagged for possible cybersecurity risk.',
        },
      });

      expect(store.activeSession.value).toMatchObject({
        activeProvider: 'provider-b',
        activeModel: 'model-b',
        activeEffort: '',
        confirmedEffort: '',
      });
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');

      // Even if response.completed carries stale pre-refusal runtime fields, do not regress.
      store.applyResponseEvent('s1', {
        type: 'response.completed',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 3,
        response: {
          id: 'r1',
          provider: 'provider-a',
          model: 'model-a',
          reasoning_effort: 'high',
        },
      });

      expect(store.activeSession.value).toMatchObject({
        activeRun: false,
        activeProvider: 'provider-b',
        activeModel: 'model-b',
        activeEffort: '',
        confirmedEffort: '',
      });
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('updates picker on first-turn refusal handover in a newly created chat without prior appliedRuntime', () => {
    const store = new AppStore(config);
    store.providers.value = [
      { id: 'provider-a', name: 'Provider A', models: [{ id: 'model-a', name: 'Model A' }] },
      { id: 'provider-b', name: 'Provider B', models: [{ id: 'model-b', name: 'Model B' }] },
    ];
    store.endpoints.models = vi.fn(async () => ({ object: 'list', data: [] }));
    store.setPreference('provider', 'provider-a', false);
    store.setPreference('model', 'model-a', false);
    store.setPreference('effort', 'high', false);
    store.sessions.value = [
      makeSession({
        activeProvider: 'provider-a',
        activeModel: 'model-a',
        activeEffort: 'high',
        lastResponseId: null,
      }),
    ];
    store.activeSessionId.value = 's1';
    store.draftActive.value = false;
    // Deliberately skip syncRuntimeFromSession to simulate a freshly materialized new chat.
    attachActiveRun(store);
    try {
      store.applyResponseEvent('s1', {
        type: 'response.model_switch',
        response_id: 'r1',
        run_epoch: 1,
        sequence_number: 1,
        boundary_id: 'r1:model-switch:1',
        from_provider: 'provider-a',
        from_model: 'model-a',
        from_reasoning_effort: 'high',
        to_provider: 'provider-b',
        to_model: 'model-b',
        to_reasoning_effort: '',
        swap_status: 'succeeded',
        swap_strategy: 'refusal',
        refusal: { type: 'policy', code: 'invalid_prompt' },
      });

      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
    } finally {
      store.dispose();
    }
  });

  it('recovers refusal metadata and target runtime from an in-progress snapshot and reconciles with durable transcript', () => {
    const store = setupFollower();
    attachActiveRun(store);
    const snapshot = {
      id: 'r1',
      status: 'in_progress',
      provider: 'provider-b',
      model: 'model-b',
      reasoning_effort: '',
      last_sequence_number: 7,
      recovery: {
        messages: [
          {
            id: 'r1:model-switch:1',
            role: 'model-swap',
            boundary_id: 'r1:model-switch:1',
            from_provider: 'provider-a',
            from_model: 'model-a',
            from_reasoning_effort: 'high',
            to_provider: 'provider-b',
            to_model: 'model-b',
            to_reasoning_effort: '',
            swap_status: 'succeeded',
            swap_strategy: 'refusal',
            refusal: {
              type: 'cyber',
              code: 'cyber_policy',
              message: 'Flagged by safety filter.',
            },
          },
        ],
      },
    };
    try {
      const projected = projectSnapshot(snapshot, 's1', 'r1', store.runs.value.s1, config);
      installSnapshot(store.runEngine, snapshot, projected);

      expect(store.activeSession.value).toMatchObject({
        activeProvider: 'provider-b',
        activeModel: 'model-b',
        activeEffort: '',
      });
      expect(store.selectedProvider.value).toBe('provider-b');
      expect(store.selectedModel.value).toBe('model-b');
      expect(store.selectedEffort.value).toBe('');
      expect(store.visibleMessages.value).toEqual([
        expect.objectContaining({
          role: 'model-swap',
          boundaryId: 'r1:model-switch:1',
          swapStrategy: 'refusal',
          swapStatus: 'succeeded',
          refusal: {
            type: 'cyber',
            code: 'cyber_policy',
            message: 'Flagged by safety filter.',
          },
        }),
      ]);

      // Durable transcript reconciliation keeps a single boundary row and stays on target.
      mergeTranscript(
        {
          selected_session: {
            id: 's1',
            provider: 'provider-b',
            model: 'model-b',
            transcript_rev: 5,
          },
          selected_transcript: {
            bodies: {
              rev: 5,
              messages: [
                {
                  id: 91,
                  sequence: 4,
                  role: 'event',
                  parts: [
                    {
                      type: 'model_swap',
                      model_swap: {
                        boundary_id: 'r1:model-switch:1',
                        from_provider: 'provider-a',
                        from_model: 'model-a',
                        from_effort: 'high',
                        to_provider: 'provider-b',
                        to_model: 'model-b',
                        status: 'succeeded',
                        strategy: 'refusal',
                        refusal: {
                          type: 'cyber',
                          code: 'cyber_policy',
                          message: 'Flagged by safety filter.',
                        },
                      },
                    },
                  ],
                },
              ],
            },
          },
        },
        's1',
        0,
        true,
        store.sessionStore,
        store.runs,
        new Set(),
      );

      expect(store.visibleMessages.value).toHaveLength(1);
      expect(store.visibleMessages.value[0]).toMatchObject({
        id: 'srv_91',
        serverSeq: 4,
        boundaryId: 'r1:model-switch:1',
        swapStrategy: 'refusal',
        refusal: {
          type: 'cyber',
          code: 'cyber_policy',
          message: 'Flagged by safety filter.',
        },
      });
    } finally {
      store.dispose();
    }
  });
});
