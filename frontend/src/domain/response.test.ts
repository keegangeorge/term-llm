import { describe, expect, it } from 'vitest';
import { initialProjection, reduceResponse, ResponseProtocolError } from './response';
import { convertServerMessages, mergeDurableProjection } from './transcript';
import type { ActiveRun } from './types';
import { voiceInputLabel } from './voice-input';

const run: ActiveRun = {
  responseId: 'r1',
  sessionId: 's1',
  epoch: 1,
  status: 'connecting',
  lastSequence: 0,
  startedRev: 0,
  reconnects: 0,
};
const event = (type: string, sequence_number: number, rest: Record<string, unknown> = {}) => ({
  type,
  response_id: 'r1',
  run_epoch: 1,
  sequence_number,
  ...rest,
});

describe('response projection', () => {
  it('keeps the voice receipt on just its user bubble, from admission through reload', () => {
    const initial = initialProjection(run);
    const user = {
      id: 'pending_m1',
      clientMessageId: 'm1',
      role: 'user' as const,
      content: 'Lunch',
      created: 1,
    };
    initial.messages = [user];
    const voice_input = {
      source: 'dictation',
      duration_ms: 8140,
      playback_id: 'a'.repeat(64),
    };
    const started = reduceResponse(
      initial,
      event('response.created', 1, {
        response: { id: 'r1', client_message_id: 'm1', voice_input },
      }),
    );
    const visible = mergeDurableProjection([user], started.messages);
    expect(visible).toHaveLength(1);
    expect(visible[0].voiceInput).toEqual(voice_input);
    expect(voiceInputLabel(visible[0].voiceInput!)).toBe('Dictation · Audio + text · 8.1s');
    const steering = reduceResponse(
      started,
      event('response.steering', 2, {
        client_message_id: 'm2',
        text: 'Dinner',
        voice_input: { source: 'live', reason: 'timeout', playback_id: 'b'.repeat(64) },
      }),
    );
    expect(voiceInputLabel(steering.messages[1].voiceInput!)).toBe('Live · Text only · Timed out');
    const rows = convertServerMessages([
      {
        role: 'user',
        id: 1,
        client_message_id: 'm1',
        voice_input,
        parts: [{ type: 'text', text: 'Lunch' }],
      },
      {
        role: 'user',
        id: 2,
        client_message_id: 'm2',
        voice_input: { source: 'live', reason: 'timeout' },
        parts: [{ type: 'text', text: 'Dinner' }],
      },
      { role: 'user', id: 3, parts: [{ type: 'text', text: 'Typed' }] },
    ]);
    const merged = mergeDurableProjection(rows, steering.messages);
    expect(merged.map((row) => row.voiceInput)).toEqual([
      voice_input,
      { source: 'live', reason: 'timeout' },
      undefined,
    ]);
    expect(merged.map((row) => row.content)).toEqual(['Lunch', 'Dinner', 'Typed']);
  });

  it('marks only the server-confirmed /swarm user row through reconciliation and reload', () => {
    const initial = initialProjection(run);
    const swarm = {
      id: 'pending_m1',
      clientMessageId: 'm1',
      role: 'user' as const,
      content: '/swarm',
      created: 1,
    };
    const other = { ...swarm, id: 'pending_m2', clientMessageId: 'm2' };
    const assistant = { ...swarm, id: 'assistant', role: 'assistant' as const };
    initial.messages = [swarm, other, assistant];
    const unconfirmed = reduceResponse(
      initial,
      event('response.created', 1, { response: { id: 'r1', client_message_id: 'm1' } }),
    );
    const unmatched = reduceResponse(
      unconfirmed,
      event('response.swarm_instructions', 2, { client_message_id: 'missing' }),
    );
    expect(unmatched.messages).toEqual(initial.messages);
    expect(unmatched.messages.every((message) => message.swarmInstructions === undefined)).toBe(
      true,
    );

    const confirmed = reduceResponse(
      unmatched,
      event('response.swarm_instructions', 3, { client_message_id: 'm1' }),
    );
    expect(confirmed.messages).toEqual([{ ...swarm, swarmInstructions: true }, other, assistant]);
    const savedUser = {
      id: 1,
      role: 'user',
      client_message_id: 'm1',
      parts: [{ type: 'text', text: '/swarm' }],
    };
    for (const rows of [[swarm], convertServerMessages([savedUser])]) {
      const visibleUsers = mergeDurableProjection(rows, confirmed.messages).filter(
        (row) => row.role === 'user',
      );
      expect(visibleUsers.map((row) => [row.clientMessageId, row.swarmInstructions])).toEqual([
        ['m1', true],
        ['m2', undefined],
      ]);
    }

    const reloaded = convertServerMessages([
      { ...savedUser, swarm_instructions: true },
      { ...savedUser, id: 2, client_message_id: 'm2' },
      { ...savedUser, id: 3, role: 'assistant', swarm_instructions: true },
      { ...savedUser, id: 4, swarm_instructions: 'true' },
    ]);
    expect(reloaded.map((row) => row.swarmInstructions)).toEqual([
      true,
      undefined,
      undefined,
      undefined,
    ]);
  });

  it('captures the completed cursor without changing ownership or accepting stale cursors', () => {
    const completed = reduceResponse(
      initialProjection(run),
      event('response.completed', 1, { response: { id: 'resp_msg_42' } }),
    );
    expect(completed.run).toMatchObject({
      responseId: 'r1',
      continuationResponseId: 'resp_msg_42',
    });
    expect(
      reduceResponse(
        completed,
        event('response.completed', 1, { response: { id: 'resp_msg_99' } }),
      ),
    ).toBe(completed);
    for (const invalid of [{ response_id: 'other' }, { run_epoch: 2 }])
      expect(() =>
        reduceResponse(
          completed,
          event('response.completed', 2, { ...invalid, response: { id: 'resp_msg_99' } }),
        ),
      ).toThrow(ResponseProtocolError);
    expect(completed.run).toMatchObject({ continuationResponseId: 'resp_msg_42' });
  });

  it('prefers the top-level failure reason over the response body', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.failed', 1, {
        error: { type: 'timeout_error', message: 'response timed out' },
        response: { id: 'r1', status: 'failed', error: { message: 'stale body reason' } },
      }),
    );
    expect(projection.run.error).toBe('response timed out');
  });

  it('reads a terminal failure reason carried only on the response body', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.failed', 1, {
        response: {
          id: 'r1',
          status: 'failed',
          error: { type: 'server_error', message: 'response persistence could not be verified' },
        },
      }),
    );
    expect(projection.run.error).toBe('response persistence could not be verified');
    expect(projection.messages.at(-1)).toMatchObject({
      role: 'error',
      content: 'response persistence could not be verified',
    });
  });

  it('accepts early absolute subagent progress, rejects stale seq, and folds terminal state', () => {
    let projection = reduceResponse(
      initialProjection(run),
      event('response.tool_exec.progress', 1, {
        call_id: 'spawn-early',
        tool_name: 'spawn_agent',
        seq: 2,
        state: 'running',
        phase: 'running_tools',
        calls_started: 12,
        calls_active: 2,
        current_tool: 'shell',
      }),
    );
    expect(projection.messages[0].tools?.[0].subagentProgress).toMatchObject({
      seq: 2,
      callsStarted: 12,
      callsActive: 2,
      currentTool: 'shell',
    });
    projection = reduceResponse(
      projection,
      event('response.tool_exec.progress', 2, {
        call_id: 'spawn-early',
        seq: 1,
        state: 'running',
        calls_started: 99,
        calls_active: 99,
      }),
    );
    expect(projection.messages[0].tools?.[0].subagentProgress?.callsStarted).toBe(12);
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 3, { call_id: 'spawn-early', success: true }),
    );
    expect(projection.messages[0].tools?.[0].subagentProgress).toMatchObject({
      state: 'completed',
      callsStarted: 12,
      callsActive: 0,
    });
  });

  it('tracks authoritative tool timing without resetting the original start', () => {
    let projection = reduceResponse(
      initialProjection(run),
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'spawn-1', name: 'spawn_agent' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.start', 2, { call_id: 'spawn-1', started_at: 10_000 }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.start', 3, { call_id: 'spawn-1', started_at: 20_000 }),
    );
    expect(projection.messages[0].tools?.[0].startedAt).toBe(10_000);

    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 4, {
        call_id: 'spawn-1',
        success: true,
        started_at: 10_000,
        ended_at: 22_345,
        duration_ms: 12_345,
      }),
    );
    expect(projection.messages[0].tools?.[0]).toMatchObject({
      status: 'done',
      startedAt: 10_000,
      endedAt: 22_345,
      durationMs: 12_345,
    });
  });

  it('adopts the server epoch from the initial response.created event', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.created', 1, { run_epoch: 1788084563000000 }),
    );

    expect(projection.run).toMatchObject({
      responseId: 'r1',
      epoch: 1788084563000000,
      lastSequence: 1,
      status: 'streaming',
    });
    expect(() =>
      reduceResponse(projection, event('response.output_text.delta', 2, { run_epoch: 1 })),
    ).toThrow(ResponseProtocolError);
  });

  it('does not project the compaction resume handoff below its transcript boundary', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.phase', 1, { text: 'Compacting: summarize history' }),
    );
    expect(projection.phase).toBe('Compacting: summarize history');

    projection = reduceResponse(
      projection,
      event('response.compaction', 2, { compaction_seq: 41, compaction_count: 3 }),
    );
    expect(projection.messages.at(-1)).toMatchObject({
      role: 'compaction-boundary',
      content: 'Context compacted',
      compactionSeq: 41,
      compactionCount: 3,
    });
    expect(projection.phase).toBeUndefined();

    projection = reduceResponse(
      projection,
      event('response.phase', 3, { text: 'Compacting: resume task' }),
    );
    expect(projection.phase).toBeUndefined();
  });

  it('projects an authoritative model boundary between tool groups', () => {
    let projection = reduceResponse(
      initialProjection(run),
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'before', name: 'shell' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, { call_id: 'before', success: true }),
    );
    projection = reduceResponse(
      projection,
      event('response.model_switch', 3, {
        boundary_id: 'r1:model-switch:1',
        from_provider: 'chatgpt',
        from_model: 'gpt-5.6-luna-high',
        from_reasoning_effort: 'high',
        to_provider: 'chatgpt',
        to_model: 'gpt-5.6-sol-high',
        to_reasoning_effort: 'high',
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 4, {
        item: { type: 'function_call', call_id: 'after', name: 'read_file' },
      }),
    );

    expect(projection.messages.map((message) => message.role)).toEqual([
      'tool-group',
      'model-swap',
      'tool-group',
    ]);
    expect(projection.messages[1]).toMatchObject({
      id: 'r1:model-switch:1',
      eventSequence: 3,
      fromModel: 'gpt-5.6-luna-high',
      toModel: 'gpt-5.6-sol-high',
    });
  });

  it('rejects model boundaries without both authoritative endpoints', () => {
    expect(() =>
      reduceResponse(
        initialProjection(run),
        event('response.model_switch', 1, {
          boundary_id: 'r1:model-switch:1',
          to_model: 'gpt-5.6-sol-high',
        }),
      ),
    ).toThrow(ResponseProtocolError);
  });

  it('keeps a recorded switch in place from start to outcome', () => {
    const swap = (status: string, sequence: number, strategy = '') =>
      event('response.model_switch', sequence, {
        boundary_id: 'r1:model-swap',
        from_model: 'opus',
        to_model: 'sol',
        swap_status: status,
        swap_strategy: strategy,
      });
    let projection = reduceResponse(
      initialProjection(run),
      event('response.model_swap.progress', 1, { stage: 'naive_start' }),
    );
    projection = reduceResponse(projection, swap('started', 2));
    expect(projection.modelSwap?.stage).toBe('naive_start');
    projection = reduceResponse(
      projection,
      event('response.output_text.delta', 3, { delta: 'hello' }),
    );
    expect(projection.messages.map((message) => message.role)).toEqual(['model-swap', 'assistant']);

    projection = reduceResponse(projection, swap('succeeded', 4, 'handover'));
    projection = reduceResponse(projection, event('response.completed', 5));
    expect(projection.messages.map((message) => message.role)).toEqual(['model-swap', 'assistant']);
    expect(projection.messages[0]).toMatchObject({
      id: 'r1:model-swap',
      toModel: 'sol',
      swapStatus: 'succeeded',
      swapStrategy: 'handover',
    });
  });

  it('does not project terminal model-swap progress below the chronological transcript', () => {
    let projection = reduceResponse(
      initialProjection(run),
      event('response.model_swap.progress', 1, {
        stage: 'naive_start',
        message:
          'Switching model: chatgpt:gpt-6-astra → chatgpt:gpt-5.6-sol; trying existing context…',
        previous_provider: 'chatgpt',
        previous_model: 'gpt-6-astra',
        previous_effort: 'high',
        target_provider: 'chatgpt',
        target_model: 'gpt-5.6-sol',
        target_effort: 'high',
      }),
    );
    expect(projection.modelSwap).toMatchObject({
      content:
        'Switching model: chatgpt:gpt-6-astra → chatgpt:gpt-5.6-sol; trying existing context…',
      fromProvider: 'chatgpt',
      fromModel: 'gpt-6-astra',
      toProvider: 'chatgpt',
      toModel: 'gpt-5.6-sol',
      swapStatus: 'started',
    });

    projection = reduceResponse(
      projection,
      event('response.output_item.added', 2, {
        item: { type: 'function_call', call_id: 'after-switch', name: 'read_file' },
      }),
    );
    expect(projection.modelSwap).toBeUndefined();

    projection = reduceResponse(
      projection,
      event('response.model_swap.progress', 3, {
        stage: 'handover_done',
        message: 'Handover ready…',
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.model_swap.progress', 4, {
        stage: 'complete',
        message: 'Continuing on the new model.',
      }),
    );
    expect(projection.modelSwap).toBeUndefined();

    projection = reduceResponse(
      projection,
      event('response.model_swap.progress', 5, {
        stage: 'handover_start',
        message: 'Preparing handover…',
      }),
    );
    projection = reduceResponse(projection, event('response.attempt.discard', 6));
    expect(projection.modelSwap).toBeUndefined();

    projection = reduceResponse(
      projection,
      event('response.model_swap.progress', 7, {
        stage: 'handover_start',
        message: 'Preparing handover…',
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_text.new_segment', 8, { assistant_segment_ordinal: 1 }),
    );
    expect(projection.modelSwap).toBeUndefined();

    projection = reduceResponse(
      projection,
      event('response.model_swap.progress', 9, {
        stage: 'handover_start',
        message: 'Preparing handover…',
      }),
    );
    projection = reduceResponse(projection, event('response.completed', 10));
    expect(projection.modelSwap).toBeUndefined();
  });

  it('keeps structured model identities across progress stages', () => {
    let projection = reduceResponse(
      initialProjection(run),
      event('response.model_swap.progress', 1, {
        stage: 'naive_start',
        message: 'Trying existing context…',
        previous_provider: 'chatgpt',
        previous_model: 'gpt-6-astra',
        target_provider: 'chatgpt',
        target_model: 'gpt-5.6-sol',
      }),
    );

    projection = reduceResponse(
      projection,
      event('response.model_swap.progress', 2, {
        stage: 'handover_start',
        message: 'Preparing handover…',
        previous_provider: '',
        previous_model: '',
        previous_effort: '',
        target_provider: '',
        target_model: '',
        target_effort: '',
      }),
    );

    expect(projection.modelSwap).toMatchObject({
      fromProvider: 'chatgpt',
      fromModel: 'gpt-6-astra',
      toProvider: 'chatgpt',
      toModel: 'gpt-5.6-sol',
      swapStatus: 'started',
      swapStrategy: 'handover',
    });
  });

  it('projects refusal metadata on response.model_switch with optional fields handled cleanly', () => {
    const withAll = reduceResponse(
      initialProjection(run),
      event('response.model_switch', 1, {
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
      }),
    );
    expect(withAll.messages).toEqual([
      expect.objectContaining({
        id: 'r1:model-switch:1',
        role: 'model-swap',
        fromProvider: 'chatgpt',
        fromModel: 'gpt-6.2-sol-medium',
        toProvider: 'claude-bin',
        toModel: 'opus-max',
        swapStatus: 'succeeded',
        swapStrategy: 'refusal',
        refusal: {
          type: 'cyber',
          code: 'cyber_policy',
          message: 'This content was flagged for possible cybersecurity risk.',
        },
      }),
    ]);

    const emptyRefusal = reduceResponse(
      initialProjection(run),
      event('response.model_switch', 1, {
        boundary_id: 'r1:model-switch:2',
        from_provider: 'anthropic',
        from_model: 'sonnet',
        to_provider: 'grok',
        to_model: 'grok-4.7-high',
        swap_status: 'succeeded',
        swap_strategy: 'refusal',
        refusal: {},
      }),
    );
    expect(emptyRefusal.messages[0]).toMatchObject({
      role: 'model-swap',
      swapStatus: 'succeeded',
      swapStrategy: 'refusal',
    });
    expect(emptyRefusal.messages[0].refusal).toBeUndefined();
  });

  it('preserves committed prose and tool groups on turn-scoped attempt discard while keeping legacy discard unchanged', () => {
    let seq = 0;
    const step = (
      projection: ReturnType<typeof initialProjection>,
      type: string,
      rest: Record<string, unknown> = {},
    ) => reduceResponse(projection, event(type, ++seq, rest));

    let projection = initialProjection(run);
    projection = step(projection, 'response.output_text.delta', {
      assistant_segment_ordinal: 0,
      delta: 'Checking auth config.',
    });
    projection = step(projection, 'response.output_item.added', {
      item: { type: 'function_call', call_id: 'c1', name: 'read_file' },
    });
    projection = step(projection, 'response.tool_exec.end', {
      call_id: 'c1',
      tool_name: 'read_file',
      success: true,
      output: 'ok',
    });
    projection = step(projection, 'response.reasoning.delta', {
      reasoning_index: 1,
      delta: 'Provisional thought before refusal',
    });
    projection = step(projection, 'response.output_text.new_segment', {
      assistant_segment_ordinal: 1,
    });
    projection = step(projection, 'response.output_text.delta', {
      assistant_segment_ordinal: 1,
      delta: 'Provisional text before refusal',
    });
    // Uncommitted function call started on the refused turn should also be dropped.
    projection = step(projection, 'response.output_item.added', {
      item: { type: 'function_call', call_id: 'uncommitted', name: 'shell' },
    });

    // Turn-scoped discard (provider_turn_index: 1) keeps turn 0 prose + committed tool group.
    const afterScoped = step(projection, 'response.attempt.discard', {
      provider_turn_index: 1,
    });
    expect(afterScoped.messages.map((message) => message.role)).toEqual([
      'assistant',
      'tool-group',
    ]);
    expect(afterScoped.messages[0].content).toBe('Checking auth config.');
    expect(afterScoped.messages[1].tools?.map((tool) => tool.id)).toEqual(['c1']);

    // Follow with refusal switch and target answer: chronological order is preserved.
    let handedOver = step(afterScoped, 'response.model_switch', {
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
        message: 'Flagged for cybersecurity risk.',
      },
    });
    handedOver = step(handedOver, 'response.output_text.delta', {
      assistant_segment_ordinal: 1,
      delta: 'Safe analysis from target.',
    });
    expect(handedOver.messages.map((message) => message.role)).toEqual([
      'assistant',
      'tool-group',
      'model-swap',
      'assistant',
    ]);
    expect(handedOver.messages[3].content).toBe('Safe analysis from target.');

    // Turn 0 discard drops provisional output when there are no earlier tool turns.
    let turn0 = initialProjection(run);
    turn0 = reduceResponse(
      turn0,
      event('response.reasoning.delta', 1, { reasoning_index: 0, delta: 'Thinking…' }),
    );
    turn0 = reduceResponse(
      turn0,
      event('response.output_text.delta', 2, { delta: 'Partial turn 0' }),
    );
    turn0 = reduceResponse(turn0, event('response.attempt.discard', 3, { provider_turn_index: 0 }));
    expect(turn0.messages).toEqual([]);

    // Legacy discard without provider_turn_index keeps existing behavior (drops all turn output).
    const afterLegacy = reduceResponse(
      projection,
      event('response.attempt.discard', projection.run.lastSequence + 1),
    );
    expect(afterLegacy.messages).toEqual([]);

    // Multi-turn tool loop + steering: provider_turn_index 2 preserves both tool turns and steering.
    let multi = initialProjection(run);
    let mseq = 0;
    const mstep = (type: string, rest: Record<string, unknown> = {}) => {
      multi = reduceResponse(multi, event(type, ++mseq, rest));
    };
    mstep('response.output_text.delta', { assistant_segment_ordinal: 0, delta: 'Turn 0 prose' });
    mstep('response.output_item.added', {
      item: { type: 'function_call', call_id: 't1', name: 'read_file' },
    });
    mstep('response.tool_exec.end', { call_id: 't1', tool_name: 'read_file', success: true });
    mstep('response.output_text.new_segment', { assistant_segment_ordinal: 1 });
    mstep('response.output_text.delta', { assistant_segment_ordinal: 1, delta: 'Turn 1 prose' });
    mstep('response.output_item.added', {
      item: { type: 'function_call', call_id: 't2', name: 'grep' },
    });
    mstep('response.tool_exec.end', { call_id: 't2', tool_name: 'grep', success: true });
    mstep('response.steering', { client_message_id: 'steer-1', text: 'also check tests' });
    mstep('response.output_text.new_segment', { assistant_segment_ordinal: 2 });
    mstep('response.output_text.delta', {
      assistant_segment_ordinal: 2,
      delta: 'Provisional turn 2',
    });
    mstep('response.attempt.discard', { provider_turn_index: 2 });
    expect(multi.messages.map((message) => message.role)).toEqual([
      'assistant',
      'tool-group',
      'assistant',
      'tool-group',
      'user',
    ]);
    expect(multi.messages[0].content).toBe('Turn 0 prose');
    expect(multi.messages[2].content).toBe('Turn 1 prose');
    expect(multi.messages[4].content).toBe('also check tests');
  });

  it('projects file-only steering chips without a downloadable URL', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.steering', 1, {
        text: '',
        client_message_id: 'steering-file',
        attachments: [{ name: 'archive.zip', type: 'application/zip', mention: true }],
      }),
    );
    expect(projection.messages[0].attachments).toEqual([
      { name: 'archive.zip', type: 'application/zip', url: '', mention: true },
    ]);
  });

  it('projects steering uploads with a download URL and size', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.steering', 1, {
        text: '',
        client_message_id: 'steering-upload',
        attachments: [
          {
            name: 'archive.zip',
            type: 'application/zip',
            kind: 'upload',
            file_url: '/ui/uploads/archive_a1b2.zip',
            size_bytes: 1234,
          },
        ],
      }),
    );
    expect(projection.messages[0].attachments).toEqual([
      {
        name: 'archive.zip',
        type: 'application/zip',
        url: '/ui/uploads/archive_a1b2.zip',
        size: 1234,
        downloadURL: '/ui/uploads/archive_a1b2.zip',
      },
    ]);
  });

  it('projects steering reference chips as inert without pretending to be images', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.steering', 1, {
        text: '',
        client_message_id: 'steering-reference',
        attachments: [
          { name: 'notes.md', type: 'text/markdown', kind: 'reference', mention: true },
        ],
      }),
    );
    expect(projection.messages[0].attachments).toEqual([
      { name: 'notes.md', type: 'text/markdown', url: '', mention: true, reference: true },
    ]);
  });

  it('projects steering image attachments before transcript reload', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.steering', 1, {
        text: 'inspect this image',
        client_message_id: 'steering-image-1',
        attachments: [
          {
            name: 'image 1',
            type: 'image/png',
            url: '/ui/images/steering.png',
            width: 320,
            height: 180,
          },
        ],
      }),
    );

    expect(projection.messages).toEqual([
      expect.objectContaining({
        role: 'user',
        content: 'inspect this image',
        attachments: [
          {
            name: 'image 1',
            type: 'image/png',
            url: '/ui/images/steering.png',
            width: 320,
            height: 180,
          },
        ],
      }),
    ]);
  });

  it('projects image-only steering before transcript reload', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.steering', 1, {
        text: '',
        client_message_id: 'steering-image-only-1',
        attachments: [
          {
            name: 'image 1',
            type: 'image/png',
            url: '/ui/images/image-only.png',
          },
        ],
      }),
    );

    expect(projection.messages[0]).toMatchObject({
      role: 'user',
      content: '',
      attachments: [
        {
          name: 'image 1',
          type: 'image/png',
          url: '/ui/images/image-only.png',
        },
      ],
    });
  });

  it('streams stable assistant segments without replacing earlier content', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(projection, event('response.created', 1));
    projection = reduceResponse(
      projection,
      event('response.output_text.delta', 2, { delta: 'Hello', assistant_segment_ordinal: 0 }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_text.new_segment', 3, { assistant_segment_ordinal: 1 }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_text.delta', 4, { delta: 'after tool', assistant_segment_ordinal: 1 }),
    );
    expect(projection.messages.map((message) => message.content)).toEqual(['Hello', 'after tool']);
    expect(projection.messages.map((message) => message.id)).toEqual([
      'r1:assistant:0',
      'r1:assistant:1',
    ]);
  });

  it('keeps server text/thought segment boundaries aligned with replay and saved parts', () => {
    // Matches TestWebReasoningTextSegmentsMatchRecoveryAndReload on the server.
    const events = [
      event('response.reasoning.delta', 1, {
        reasoning_index: 0,
        kind: 'summary',
        delta: 'first',
      }),
      event('response.output_text.delta', 2, { assistant_segment_ordinal: 0, delta: 'A' }),
      event('response.reasoning.delta', 3, {
        reasoning_index: 1,
        kind: 'summary',
        delta: 'second',
      }),
      event('response.reasoning.delta', 4, {
        reasoning_index: 1,
        kind: 'summary',
        delta: ' thought',
      }),
      event('response.output_text.new_segment', 5, { assistant_segment_ordinal: 1 }),
      event('response.output_text.delta', 6, { assistant_segment_ordinal: 1, delta: 'B' }),
      event('response.output_text.delta', 7, { assistant_segment_ordinal: 1, delta: 'C' }),
    ];
    const live = events.reduce(reduceResponse, initialProjection(run));
    expect(live.messages.map((message) => [message.role, message.content])).toEqual([
      ['reasoning', 'first'],
      ['assistant', 'A'],
      ['reasoning', 'second thought'],
      ['assistant', 'BC'],
    ]);
    expect(
      live.messages
        .filter((message) => message.role === 'assistant')
        .map((message) => message.assistantSegmentOrdinal),
    ).toEqual([0, 1]);
    for (const cut of [2, 4, 5]) {
      const before = events.slice(0, cut).reduce(reduceResponse, initialProjection(run));
      const resumed = events.slice(cut).reduce(reduceResponse, before);
      expect(
        resumed.messages.map((message) => [
          message.role,
          message.content,
          message.assistantSegmentOrdinal,
          message.reasoningIndex,
        ]),
      ).toEqual(
        live.messages.map((message) => [
          message.role,
          message.content,
          message.assistantSegmentOrdinal,
          message.reasoningIndex,
        ]),
      );
    }
    const saved = convertServerMessages([
      {
        id: 12,
        role: 'assistant',
        response_id: run.responseId,
        assistant_segment_ordinal: 0,
        parts: [
          { type: 'reasoning', reasoning_kind: 'summary', text: 'first' },
          { type: 'text', text: 'A' },
          { type: 'reasoning', reasoning_kind: 'summary', text: 'second thought' },
          { type: 'text', text: 'BC' },
        ],
      },
    ]);
    expect(saved.map((message) => [message.role, message.content])).toEqual(
      live.messages.map((message) => [message.role, message.content]),
    );
    expect(
      mergeDurableProjection(saved, live.messages).map((message) => [
        message.role,
        message.content,
      ]),
    ).toEqual(saved.map((message) => [message.role, message.content]));
  });

  it('assembles tool calls, arguments, guardian review and completion', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'c1', name: 'shell' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.function_call_arguments.delta', 2, { call_id: 'c1', delta: '{"command":' }),
    );
    projection = reduceResponse(
      projection,
      event('response.function_call_arguments.delta', 3, { call_id: 'c1', delta: '"pwd"}' }),
    );
    projection = reduceResponse(
      projection,
      event('response.guardian.review', 4, { call_id: 'c1', outcome: 'approved', message: 'safe' }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 5, { call_id: 'c1', output: '/tmp' }),
    );
    expect(projection.messages[0].tools?.[0]).toMatchObject({
      name: 'shell',
      arguments: '{"command":"pwd"}',
      status: 'done',
      result: '/tmp',
      guardianReviews: [{ outcome: 'approved', message: 'safe' }],
    });
  });

  it('attaches live ask_user answers to the originating tool call', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.ask_user.prompt', 1, {
        call_id: 'ask-1',
        questions: [{ question: 'Choose?', options: [] }],
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, {
        call_id: 'ask-1',
        tool_name: 'ask_user',
        success: true,
        ask_user_summary: 'Frontend: Vendor xterm.js',
      }),
    );

    expect(projection.messages).toHaveLength(1);
    expect(projection.messages[0].tools?.[0]).toMatchObject({
      id: 'ask-1',
      name: 'ask_user',
      status: 'done',
      arguments: '{"questions":[{"question":"Choose?","options":[]}]}',
      argumentsFinalized: true,
      askUserAnswer: 'Frontend: Vendor xterm.js',
    });
  });

  it('prompts for a delegated ask_user without adding a parent transcript card', () => {
    const projection = reduceResponse(
      initialProjection(run),
      event('response.ask_user.prompt', 1, {
        call_id: 'child-1:ask-1',
        questions: [{ header: 'Target', question: 'Which schema?', options: [] }],
        origin: { child_session_id: 'child-1', child_agent: 'researcher' },
      }),
    );
    expect(projection.messages).toEqual([]);
    expect(projection.askUser).toEqual({
      sessionId: 's1',
      callId: 'child-1:ask-1',
      questions: [{ header: 'Target', question: 'Which schema?', options: [] }],
      origin: { childSessionId: 'child-1', childAgent: 'researcher' },
    });
  });

  it('keeps interleaved parallel tool arguments attached to stable call and item identities', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { id: 'item-1', type: 'function_call', call_id: 'call-1', name: 'shell' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 2, {
        item: { id: 'item-2', type: 'function_call', call_id: 'call-2', name: 'read_file' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.function_call_arguments.delta', 3, {
        item_id: 'item-1',
        delta: '{"command":',
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.function_call_arguments.delta', 4, {
        call_id: 'call-2',
        delta: '{"path":"README"}',
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.function_call_arguments.delta', 5, {
        call_id: 'call-1',
        delta: '"pwd"}',
      }),
    );

    expect(projection.messages[0].tools).toEqual([
      expect.objectContaining({
        id: 'call-1',
        itemId: 'item-1',
        arguments: '{"command":"pwd"}',
      }),
      expect.objectContaining({
        id: 'call-2',
        itemId: 'item-2',
        arguments: '{"path":"README"}',
      }),
    ]);
  });

  it('rejects an unidentified argument delta when parallel tools are running', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { id: 'item-1', type: 'function_call', call_id: 'call-1', name: 'shell' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 2, {
        item: { id: 'item-2', type: 'function_call', call_id: 'call-2', name: 'read_file' },
      }),
    );

    expect(() =>
      reduceResponse(
        projection,
        event('response.function_call_arguments.delta', 3, { delta: '{}' }),
      ),
    ).toThrow(ResponseProtocolError);
  });

  it('keeps sequential tool activity in one group until a transcript boundary', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'c1', name: 'shell' },
      }),
    );
    const groupID = projection.messages[0].id;
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, { call_id: 'c1', output: '/tmp' }),
    );
    expect(projection.messages[0]).toMatchObject({ status: 'done', toolGroupClosed: false });

    projection = reduceResponse(
      projection,
      event('response.output_item.added', 3, {
        item: { type: 'function_call', call_id: 'c2', name: 'read_file' },
      }),
    );
    expect(projection.messages).toHaveLength(1);
    expect(projection.messages[0]).toMatchObject({ id: groupID, status: 'running' });
    expect(projection.messages[0].tools?.map((tool) => tool.id)).toEqual(['c1', 'c2']);

    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 4, { call_id: 'c2', output: 'contents' }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_text.delta', 5, {
        delta: 'between batches',
        assistant_segment_ordinal: 0,
      }),
    );
    expect(projection.messages[0]).toMatchObject({ status: 'done', toolGroupClosed: true });
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 6, {
        item: { type: 'function_call', call_id: 'c3', name: 'grep' },
      }),
    );
    expect(projection.messages.map((message) => message.role)).toEqual([
      'tool-group',
      'assistant',
      'tool-group',
    ]);
    expect(projection.messages[2].tools?.map((tool) => tool.id)).toEqual(['c3']);
  });

  it('does not reopen a closed tool-group that remains at the transcript tail', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'c1', name: 'shell' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, { call_id: 'c1', output: '/tmp' }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_text.new_segment', 3, { assistant_segment_ordinal: 1 }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 4, {
        item: { type: 'function_call', call_id: 'c2', name: 'read_file' },
      }),
    );

    expect(projection.messages.map((message) => message.role)).toEqual([
      'tool-group',
      'assistant',
      'tool-group',
    ]);
    expect(projection.messages[0]).toMatchObject({
      role: 'tool-group',
      toolGroupClosed: true,
    });
    expect(projection.messages[2].tools?.map((tool) => tool.id)).toEqual(['c2']);
  });

  it('closes recovery-seeded membership without fabricating tool completion', () => {
    let projection: ReturnType<typeof initialProjection> = {
      ...initialProjection(run),
      messages: [
        {
          id: 'recovered-tools',
          role: 'tool-group' as const,
          content: '',
          created: 1,
          responseId: 'r1',
          status: 'done',
          tools: [{ id: 'c1', name: 'shell', status: 'running' as const }],
        },
      ],
    };
    projection = reduceResponse(
      projection,
      event('response.output_text.delta', 1, {
        delta: 'after recovery',
        assistant_segment_ordinal: 1,
      }),
    );

    expect(projection.messages[0]).toMatchObject({
      toolGroupClosed: true,
      tools: [{ id: 'c1', status: 'running' }],
    });
  });

  it('preserves recovery provenance when a sibling tool joins before closure', () => {
    let projection: ReturnType<typeof initialProjection> = {
      ...initialProjection(run),
      messages: [
        {
          id: 'recovered-tools',
          role: 'tool-group' as const,
          content: '',
          created: 1,
          responseId: 'r1',
          status: 'done',
          tools: [{ id: 'c1', name: 'shell', status: 'running' as const }],
        },
      ],
    };
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'c2', name: 'read_file' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, { call_id: 'c2', output: 'contents' }),
    );
    projection = reduceResponse(projection, event('response.completed', 3));

    expect(projection.messages).toHaveLength(1);
    expect(projection.messages[0]).toMatchObject({
      toolGroupClosed: true,
      tools: [
        { id: 'c1', status: 'running' },
        { id: 'c2', status: 'done' },
      ],
    });
  });

  it('matches durable grouping for sequential completed tool calls', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'c1', name: 'shell', arguments: '{}' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, { call_id: 'c1', output: '/tmp' }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 3, {
        item: { type: 'function_call', call_id: 'c2', name: 'read_file', arguments: '{}' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 4, { call_id: 'c2', output: 'contents' }),
    );

    const durable = convertServerMessages([
      {
        id: 1,
        role: 'assistant',
        response_id: 'r1',
        parts: [{ type: 'function_call', call_id: 'c1', name: 'shell', arguments: '{}' }],
      },
      {
        id: 2,
        role: 'tool',
        response_id: 'r1',
        parts: [{ type: 'tool_result', call_id: 'c1', name: 'shell', output: '/tmp' }],
      },
      {
        id: 3,
        role: 'assistant',
        response_id: 'r1',
        parts: [{ type: 'function_call', call_id: 'c2', name: 'read_file', arguments: '{}' }],
      },
      {
        id: 4,
        role: 'tool',
        response_id: 'r1',
        parts: [{ type: 'tool_result', call_id: 'c2', name: 'read_file', output: 'contents' }],
      },
    ]);
    const shape = (messages: typeof projection.messages) =>
      messages.map((message) => ({
        role: message.role,
        tools: message.tools?.map((tool) => ({
          id: tool.id,
          name: tool.name,
          status: tool.status,
        })),
      }));
    expect(shape(projection.messages)).toEqual(shape(durable));
  });

  it('ignores duplicates and rejects sequence gaps or stale epochs for snapshot recovery', () => {
    const first = reduceResponse(
      initialProjection(run),
      event('response.output_text.delta', 1, { delta: 'one' }),
    );
    expect(
      reduceResponse(first, event('response.output_text.delta', 1, { delta: 'duplicate' })),
    ).toBe(first);
    expect(() =>
      reduceResponse(first, event('response.output_text.delta', 3, { delta: 'gap' })),
    ).toThrow(ResponseProtocolError);
    expect(() =>
      reduceResponse(first, {
        ...event('response.output_text.delta', 2, { delta: 'old' }),
        run_epoch: 0,
      }),
    ).toThrow(ResponseProtocolError);
  });

  it('rejects incomplete ownership envelopes instead of accepting ambiguous events', () => {
    const projection = initialProjection(run);
    expect(() =>
      reduceResponse(projection, {
        type: 'response.output_text.delta',
        run_epoch: 1,
        sequence_number: 1,
        delta: 'missing owner',
      }),
    ).toThrow(ResponseProtocolError);
    expect(() =>
      reduceResponse(projection, {
        type: 'response.output_text.delta',
        response_id: 'r1',
        sequence_number: 1,
        delta: 'missing epoch',
      }),
    ).toThrow(ResponseProtocolError);
  });

  it('ignores empty and finalized argument deltas and flushes unmatched guardian reviews', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(projection, event('response.output_text.delta', 1, { delta: '' }));
    expect(projection.messages).toEqual([]);
    projection = reduceResponse(
      projection,
      event('response.output_item.added', 2, {
        item: { type: 'function_call', call_id: 'c1', name: 'shell', arguments: '{"done":true}' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.output_item.done', 3, {
        item: { type: 'function_call', call_id: 'c1', arguments: '{"done":true}' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.function_call_arguments.delta', 4, { call_id: 'c1', delta: 'ignored' }),
    );
    projection = reduceResponse(
      projection,
      event('response.guardian.review', 5, {
        call_id: 'missing',
        outcome: 'warning',
        message: 'manual review',
      }),
    );
    projection = reduceResponse(projection, event('response.completed', 6));
    expect(projection.messages[0].tools?.[0].arguments).toBe('{"done":true}');
    expect(projection.messages.at(-1)).toMatchObject({
      role: 'guardian-notice',
      content: 'manual review (unmatched tool call missing)',
    });
  });

  it('projects prompts, plans, file changes and terminal states', () => {
    let projection = initialProjection(run);
    projection = reduceResponse(
      projection,
      event('response.ask_user.prompt', 1, {
        call_id: 'ask1',
        questions: [{ question: 'Choose?', options: [] }],
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.approval.prompt', 2, { approval_id: 'a1', path: '/tmp' }),
    );
    projection = reduceResponse(projection, event('response.file_change', 3));
    projection = reduceResponse(
      projection,
      event('response.completed', 4, { usage: { total_tokens: 12 } }),
    );
    expect(projection.askUser?.callId).toBe('ask1');
    expect(projection.approval?.id).toBe('a1');
    expect(projection.approval?.scope).toBe('local');
    expect(projection.fileChangeRevision).toBe(1);
    expect(projection.run.status).toBe('completed');
    expect(projection.usage?.total_tokens).toBe(12);
  });

  it('projects typed media from live tool completion events', () => {
    let projection = reduceResponse(
      initialProjection(run),
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'media-1', name: 'show_media' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, {
        call_id: 'media-1',
        media: [
          {
            reference: '0123456789abcdef0123456789abcdef',
            url: '/ui/media/hash.mp4',
            type: 'video/mp4',
            name: 'demo.mp4',
            caption: 'Demo',
          },
        ],
      }),
    );
    expect(projection.messages[0].tools?.[0].media).toEqual([
      {
        reference: '0123456789abcdef0123456789abcdef',
        url: '/ui/media/hash.mp4',
        type: 'video/mp4',
        name: 'demo.mp4',
        caption: 'Demo',
      },
    ]);
  });
});

describe('live and recovered published media', () => {
  it.each([
    'audio/mpeg',
    'audio/wav',
    'audio/ogg',
    'audio/flac',
    'audio/mp4',
    'audio/webm',
    'text/html',
    'text/markdown',
    'text/plain',
  ])('preserves %s metadata through completion and recovery-seeded updates', (type) => {
    const name =
      (
        {
          'text/html': 'demo.html',
          'text/markdown': 'notes.md',
          'text/plain': 'code.rb',
        } as Record<string, string>
      )[type] || 'narration.wav';
    const artifact = {
      reference: '0123456789abcdef0123456789abcdef',
      url: `/ui/media/${type === 'text/plain' ? 'code.txt' : name}`,
      type,
      name,
      caption: 'Summary',
    };
    let projection = reduceResponse(
      initialProjection(run),
      event('response.output_item.added', 1, {
        item: { type: 'function_call', call_id: 'audio', name: 'show_media' },
      }),
    );
    projection = reduceResponse(
      projection,
      event('response.tool_exec.end', 2, {
        call_id: 'audio',
        media: [artifact, { url: '/not-media', type: 'application/pdf' }],
      }),
    );
    expect(projection.messages[0].tools?.[0].media).toEqual([artifact]);
    const recovered = {
      ...initialProjection({ ...run, lastSequence: 2 }),
      messages: projection.messages,
    };
    const updated = reduceResponse(
      recovered,
      event('response.output_text.delta', 3, {
        delta: 'Listen above.',
        assistant_segment_ordinal: 1,
      }),
    );
    expect(updated.messages[0].tools?.[0].media).toEqual([artifact]);
  });
});

it('preserves nested parent IDs and ordered explicit screenshot parts', () => {
  let p = initialProjection(run);
  p = reduceResponse(
    p,
    event('response.tool_exec.start', 1, {
      call_id: 'child',
      tool_name: 'computer__click',
      parent_tool_call_id: 'cell',
    }),
  );
  p = reduceResponse(
    p,
    event('response.tool_exec.end', 2, {
      call_id: 'child',
      tool_name: 'computer__click',
      parent_tool_call_id: 'cell',
      success: true,
    }),
  );
  p = reduceResponse(
    p,
    event('response.tool_exec.end', 3, {
      call_id: 'cell',
      tool_name: 'code_mode',
      success: true,
      content_parts: [
        { type: 'text', text: 'before' },
        { type: 'image', url: '/ui/images/frame.png' },
        { type: 'text', text: 'after' },
      ],
    }),
  );
  const tools = p.messages.flatMap((m) => m.tools || []);
  expect(tools.find((t) => t.id === 'child')).toMatchObject({
    parentToolCallId: 'cell',
    status: 'done',
  });
  expect(tools.find((t) => t.id === 'cell')?.contentParts?.map((p) => p.type)).toEqual([
    'text',
    'image',
    'text',
  ]);
});

it('recovers ordered screenshot output and bounded child audit without provider calls', () => {
  const messages = convertServerMessages([
    {
      id: 'audit',
      role: 'tool',
      parts: [
        {
          type: 'tool_result',
          tool_name: 'code_mode',
          tool_call_id: 'cell',
          content_parts: [
            { type: 'text', text: 'before' },
            { type: 'image', url: '/ui/images/frame.png' },
            { type: 'text', text: 'after' },
          ],
          child_calls: [
            {
              call_id: 'child',
              name: 'computer__click',
              status: 'completed',
              outcome: 'completed',
              arguments: { x: 1, y: 2 },
            },
          ],
        },
      ],
    },
  ]);
  const tools = messages.flatMap((m) => m.tools || []);
  expect(tools.find((t) => t.id === 'cell')?.contentParts?.map((p) => p.type)).toEqual([
    'text',
    'image',
    'text',
  ]);
  expect(tools.find((t) => t.id === 'child')).toMatchObject({
    parentToolCallId: 'cell',
    status: 'done',
    arguments: '{"x":1,"y":2}',
  });
});
