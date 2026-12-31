import { useStore } from '../app/context';
import { Icon } from './Icon';
import {
  formatSubagentModelHandover,
  subagentModelHandoverTitle,
} from '../domain/subagent-handover';
import { subagentTitles, type SubagentTarget } from '../domain/subagent-targets';

/** Opens one child by canonical session ID; the visible text is never identity. */
export function SubagentLink({
  title,
  sessionId,
  iconOnly = false,
}: {
  title: string;
  sessionId: string;
  iconOnly?: boolean;
}) {
  const store = useStore();
  return (
    <button
      class="text-action subagent-link"
      type="button"
      aria-label={`Open subagent: ${title}`}
      title={iconOnly ? `Open subagent: ${title}` : undefined}
      onClick={() => void store.resolveAndSelectSession(sessionId, false, { prepend: false })}
    >
      {!iconOnly && title}
      <Icon class="glyph-icon" name="arrow-up-right" />
    </button>
  );
}

/**
 * Each resolved child's identity, in expanded details only. The child a row
 * already opens directly keeps its identity here but gets no second action.
 */
export function SubagentTargetDetails({
  targets,
  rowSessionId,
}: {
  targets: SubagentTarget[];
  rowSessionId?: string;
}) {
  if (!targets.some((target) => target.sessionId)) return null;
  const titles = subagentTitles(targets);
  const showPerTargetHandover = targets.length > 1;
  return (
    <div class="subagent-identity">
      {targets.map(({ sessionId, handle, modelHandover }, index) => {
        if (!sessionId) return null;
        const handoverLabel = showPerTargetHandover
          ? formatSubagentModelHandover(modelHandover)
          : '';
        return (
          <div key={sessionId}>
            {sessionId !== rowSessionId && (
              <>
                <SubagentLink title={titles[index]} sessionId={sessionId} />{' '}
              </>
            )}
            {handle && <code>{handle}</code>}
            {handle && ' · '}
            <code>{sessionId}</code>
            {handoverLabel && (
              <>
                {' · '}
                <span
                  class="subagent-handover"
                  title={subagentModelHandoverTitle(modelHandover) || handoverLabel}
                >
                  {handoverLabel}
                </span>
              </>
            )}
          </div>
        );
      })}
    </div>
  );
}
