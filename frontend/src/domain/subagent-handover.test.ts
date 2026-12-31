import { describe, expect, it } from 'vitest';
import {
  formatSubagentModelHandover,
  parseSubagentModelHandover,
  subagentHandoversFromMessages,
  subagentModelHandoverTitle,
} from './subagent-handover';
import { subagentTargets } from './subagent-targets';
import { activityRows } from './session-activity';
import { activityChild, activitySnapshot } from '../test/activity-fixtures';
import type { Message, ToolCall } from './types';

describe('subagent model_handover formatting and extraction', () => {
  it.each([
    [
      'full fields',
      {
        from_provider: 'chatgpt',
        from_model: 'gpt-6.2-sol-medium',
        to_provider: 'claude-bin',
        to_model: 'opus-max',
        refusal: { type: 'cyber', code: 'cyber_policy' },
      },
      'refused (cyber) → claude-bin:opus-max',
      'chatgpt:gpt-6.2-sol-medium refused (cyber) → claude-bin:opus-max',
    ],
    [
      'code without type',
      {
        to_provider: 'claude-bin',
        to_model: 'opus-max',
        refusal: { code: 'cyber_policy' },
      },
      'refused (cyber_policy) → claude-bin:opus-max',
      'refused (cyber_policy) → claude-bin:opus-max',
    ],
    [
      'empty refusal object',
      {
        to_provider: 'grok',
        to_model: 'grok-4.7-high',
        refusal: {},
      },
      'refused → grok:grok-4.7-high',
      'refused → grok:grok-4.7-high',
    ],
    [
      'omitted refusal object',
      {
        from_provider: 'chatgpt',
        from_model: 'gpt-6.2-sol',
        to_model: 'opus-max',
      },
      'refused → opus-max',
      'chatgpt:gpt-6.2-sol refused → opus-max',
    ],
    [
      'provider-only target',
      {
        to_provider: 'claude-bin',
        refusal: { type: 'policy' },
      },
      'refused (policy) → claude-bin',
      'refused (policy) → claude-bin',
    ],
    [
      'missing target',
      {
        refusal: { type: 'cyber' },
      },
      'refused (cyber)',
      'refused (cyber)',
    ],
    [
      'only from fields',
      {
        from_provider: 'chatgpt',
        from_model: 'gpt-6.2-sol',
      },
      'refused',
      'chatgpt:gpt-6.2-sol refused',
    ],
  ])('formats %s cleanly without empty parens or stray separators', (_name, raw, label, title) => {
    const parsed = parseSubagentModelHandover(raw);
    expect(parsed).toBeDefined();
    expect(formatSubagentModelHandover(parsed)).toBe(label);
    expect(subagentModelHandoverTitle(parsed)).toBe(title);
  });

  it('ignores empty or non-object model_handover values', () => {
    expect(parseSubagentModelHandover(null)).toBeUndefined();
    expect(parseSubagentModelHandover({})).toBeUndefined();
    expect(parseSubagentModelHandover({ refusal: {} })).toBeUndefined();
    expect(parseSubagentModelHandover([])).toBeUndefined();
    expect(formatSubagentModelHandover(undefined)).toBe('');
  });

  it('extracts handovers from spawn_agent and wait_agent tool results into targets and activity rows', () => {
    const spawnTool: ToolCall = {
      id: 'spawn-1',
      name: 'spawn_agent',
      status: 'done',
      result: JSON.stringify({
        agent_name: 'developer',
        session_id: 'child-a',
        handle: 'ak7m4',
        label: 'Audit auth',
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
      agentTargets: [
        { agentId: 'child-b', handle: 'ap9x2', label: 'Check policy', agentName: 'reviewer' },
        { agentId: 'child-c', handle: 'aq3z7', label: 'Clean child', agentName: 'codebase' },
      ],
      result: JSON.stringify([
        {
          agent_id: 'child-b',
          handle: 'ap9x2',
          status: 'completed',
          model_handover: {
            from_provider: 'chatgpt',
            from_model: 'gpt-6.2-sol',
            to_provider: 'grok',
            to_model: 'grok-4.7-high',
            refusal: { type: 'policy' },
          },
        },
        {
          agent_id: 'child-c',
          handle: 'aq3z7',
          status: 'completed',
          output: 'ok',
        },
      ]),
    };

    const spawnTargets = subagentTargets(spawnTool, [], 'parent');
    expect(spawnTargets[0]?.modelHandover).toEqual({
      fromProvider: 'chatgpt',
      fromModel: 'gpt-6.2-sol-medium',
      toProvider: 'claude-bin',
      toModel: 'opus-max',
      refusal: { type: 'cyber', code: 'cyber_policy' },
    });

    const waitTargets = subagentTargets(waitTool, [], 'parent');
    expect(waitTargets.map((target) => formatSubagentModelHandover(target.modelHandover))).toEqual([
      'refused (policy) → grok:grok-4.7-high',
      '',
    ]);

    const messages: Message[] = [
      { id: 'g1', role: 'tool-group', content: '', created: 1, tools: [spawnTool, waitTool] },
    ];
    const index = subagentHandoversFromMessages(messages);
    const rows = activityRows(
      activitySnapshot({
        agents: [
          activityChild({
            session_id: 'child-a',
            model: 'claude-bin:opus-max',
            label: 'Audit auth',
            live: false,
            state: 'complete',
          }),
          activityChild({
            session_id: 'child-b',
            model: 'grok:grok-4.7-high',
            label: 'Check policy',
            live: false,
            state: 'complete',
          }),
          activityChild({
            session_id: 'child-c',
            model: 'chatgpt:gpt-6.2-sol',
            label: 'Clean child',
            live: false,
            state: 'complete',
          }),
        ],
      }),
      Date.now(),
      index,
    );

    expect(
      rows.map((row) => ({ title: row.title, handover: row.handover, subtitle: row.subtitle })),
    ).toEqual([
      {
        title: 'Audit auth',
        handover: 'refused (cyber) → claude-bin:opus-max',
        subtitle: '1k tokens',
      },
      {
        title: 'Check policy',
        handover: 'refused (policy) → grok:grok-4.7-high',
        subtitle: '1k tokens',
      },
      {
        title: 'Clean child',
        handover: undefined,
        subtitle: 'chatgpt:gpt-6.2-sol · 1k tokens',
      },
    ]);
  });
});
