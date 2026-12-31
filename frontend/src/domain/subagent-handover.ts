import { modelSwapRefusal } from './response';
import type { Message, SubagentModelHandover, ToolCall } from './types';

function record(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

function parse(value: string | undefined): unknown {
  try {
    return JSON.parse(value || 'null');
  } catch {
    return null;
  }
}

function text(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

export function parseSubagentModelHandover(value: unknown): SubagentModelHandover | undefined {
  const source = record(value);
  if (!source) return undefined;
  const fromProvider = text(source.from_provider ?? source.fromProvider);
  const fromModel = text(source.from_model ?? source.fromModel);
  const toProvider = text(source.to_provider ?? source.toProvider);
  const toModel = text(source.to_model ?? source.toModel);
  const refusal = modelSwapRefusal(source.refusal);
  if (!fromProvider && !fromModel && !toProvider && !toModel && !refusal) return undefined;
  return {
    ...(fromProvider ? { fromProvider } : {}),
    ...(fromModel ? { fromModel } : {}),
    ...(toProvider ? { toProvider } : {}),
    ...(toModel ? { toModel } : {}),
    ...(refusal ? { refusal } : {}),
  };
}

export function subagentModelHandoverTarget(handover: SubagentModelHandover | undefined): string {
  if (!handover) return '';
  if (handover.toProvider && handover.toModel) return `${handover.toProvider}:${handover.toModel}`;
  return handover.toModel || handover.toProvider || '';
}

export function formatSubagentModelHandover(handover: SubagentModelHandover | undefined): string {
  if (!handover) return '';
  const reason = handover.refusal?.type || handover.refusal?.code || '';
  const head = reason ? `refused (${reason})` : 'refused';
  const target = subagentModelHandoverTarget(handover);
  return target ? `${head} → ${target}` : head;
}

export function subagentModelHandoverTitle(handover: SubagentModelHandover | undefined): string {
  if (!handover) return '';
  const from =
    handover.fromProvider && handover.fromModel
      ? `${handover.fromProvider}:${handover.fromModel}`
      : handover.fromModel || handover.fromProvider || '';
  const summary = formatSubagentModelHandover(handover);
  return from ? `${from} ${summary}` : summary;
}

export interface ToolResultHandoverRow {
  id: string;
  handle: string;
  handover: SubagentModelHandover;
}

export function extractResultHandoverRows(tool: ToolCall): ToolResultHandoverRow[] {
  const name = tool.name.toLowerCase();
  if (name === 'spawn_agent') {
    const subagent = record(tool.subagent);
    const parsed = record(parse(tool.result));
    const handover = parseSubagentModelHandover(
      subagent?.modelHandover ?? subagent?.model_handover ?? parsed?.model_handover,
    );
    if (!handover) return [];
    const id =
      text(subagent?.childSessionId) ||
      text(subagent?.session_id) ||
      text(subagent?.agent_id) ||
      text(parsed?.session_id) ||
      text(parsed?.agent_id);
    const handle = text(subagent?.handle) || text(parsed?.handle);
    return [{ id, handle, handover }];
  }
  if (name !== 'wait_agent') return [];

  const rows: ToolResultHandoverRow[] = [];
  const seen = new Set<string>();
  const add = (id: string, handle: string, value: unknown) => {
    const handover = parseSubagentModelHandover(value);
    if (!handover) return;
    const key = id || handle;
    if (key && seen.has(key)) return;
    if (key) seen.add(key);
    rows.push({ id, handle, handover });
  };
  for (const target of tool.agentTargets || []) {
    if (target.modelHandover) add(target.agentId, target.handle || '', target.modelHandover);
  }
  const result = parse(tool.result);
  const resultObj = record(result);
  const items = Array.isArray(result)
    ? result
    : Array.isArray(resultObj?.results)
      ? resultObj.results
      : Array.isArray(resultObj?.agents)
        ? resultObj.agents
        : resultObj
          ? [resultObj]
          : [];
  for (const entry of items) {
    const item = record(entry);
    if (!item) continue;
    add(text(item.session_id) || text(item.agent_id), text(item.handle), item.model_handover);
  }
  return rows;
}

export function toolModelHandovers(
  tool: ToolCall,
  targets?: readonly { modelHandover?: SubagentModelHandover }[],
): SubagentModelHandover[] {
  const fromTargets = (targets || [])
    .map((target) => target.modelHandover)
    .filter((handover): handover is SubagentModelHandover => Boolean(handover));
  if (fromTargets.length) return fromTargets;
  return extractResultHandoverRows(tool).map((row) => row.handover);
}

export interface SubagentHandoverIndex {
  bySessionId: Map<string, SubagentModelHandover>;
  byHandle: Map<string, SubagentModelHandover>;
  bySpawnCallId: Map<string, SubagentModelHandover>;
}

export function subagentHandoversFromMessages(messages: readonly Message[]): SubagentHandoverIndex {
  const bySessionId = new Map<string, SubagentModelHandover>();
  const byHandle = new Map<string, SubagentModelHandover>();
  const bySpawnCallId = new Map<string, SubagentModelHandover>();
  for (const message of messages) {
    if (message.role !== 'tool-group' || !message.tools?.length) continue;
    for (const tool of message.tools) {
      const name = tool.name.toLowerCase();
      if (name !== 'spawn_agent' && name !== 'wait_agent') continue;
      for (const row of extractResultHandoverRows(tool)) {
        if (row.id) bySessionId.set(row.id, row.handover);
        if (row.handle) byHandle.set(row.handle, row.handover);
        if (name === 'spawn_agent' && tool.id) bySpawnCallId.set(tool.id, row.handover);
      }
    }
  }
  return { bySessionId, byHandle, bySpawnCallId };
}
