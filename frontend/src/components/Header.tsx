import { useRef } from 'preact/hooks';
import { useStore } from '../app/context';
import { useBlurAfterPointer } from '../hooks/use-blur-after-pointer';
import { planSummary } from '../domain/plan';
import { compactModelLabel } from '../domain/runtime';
import { composerOpen } from './composer-open';
import { ContextMeter } from './ContextMeter';
import { Icon } from './Icon';
import { lazyComponent } from './lazyComponent';
import { HeaderExtensions } from './HeaderExtensions';
import { HeaderBreadcrumb } from './HeaderBreadcrumb';
import { resolveProjectContext } from '../domain/project-context';

// Activity is optional presentation; keep it out of the initial chat bundle.
const ActivityMeter = lazyComponent(() =>
  import('./ActivityMeter').then((module) => module.ActivityMeter).catch(() => () => null),
);

/** Always 30×3px, so the header holds still whatever the step count. */
function PlanStrip({ position, total }: { position: number; total: number }) {
  // More than ten segments would blur together, so a longer plan fills one bar in proportion.
  const segmented = total <= 10;
  const count = segmented ? Math.max(1, total) : 1;
  const gap = count <= 5 ? 2 : 1;
  const width = (30 + gap) / count - gap;
  return (
    <svg
      class="plan-toggle-progress"
      width="30"
      height="3"
      viewBox="0 0 30 3"
      aria-hidden="true"
      focusable="false"
    >
      {Array.from({ length: count }, (_, index) => (
        <rect
          key={index}
          class={segmented && index < position ? 'plan-toggle-progress-fill' : undefined}
          x={index * (width + gap)}
          width={width}
          height="3"
          rx={Math.min(1.5, width / 2)}
        />
      ))}
      {!segmented && (
        <rect
          class="plan-toggle-progress-fill"
          width={(30 * position) / total}
          height="3"
          rx="1.5"
        />
      )}
    </svg>
  );
}

export function Header() {
  const store = useStore();
  const header = useRef<HTMLElement>(null);
  useBlurAfterPointer(header, '.header-action, .mobile-menu, .header-crumb, .header-title-badge');
  const session = store.activeSession.value;
  const resumableShell = Boolean(
    session &&
    store.shellStore.enabled.value &&
    !store.shellStore.visible.value &&
    store.shellStore.shellId.value &&
    store.shellStore.sessionId.value === session.id &&
    store.shellStore.status.value !== 'idle',
  );
  const loadedDiff =
    session && store.diff.value.sessionId === session.id && store.diff.value.files.length
      ? store.diff.value.files
      : null;
  const summary = session?.fileChangeSummary;
  const diffFileCount = loadedDiff?.length ?? summary?.fileCount ?? 0;
  const diffAdds =
    loadedDiff?.reduce((sum, file) => sum + (file.additions || 0), 0) ?? summary?.additions ?? 0;
  const diffDels =
    loadedDiff?.reduce((sum, file) => sum + (file.deletions || 0), 0) ?? summary?.deletions ?? 0;
  const showDiff = Boolean(
    session &&
    (diffFileCount > 0 ||
      summary?.git ||
      store.worktreesAvailable() ||
      store.worktreesEnabled.value),
  );
  const diffTitle = `${diffFileCount} changed ${diffFileCount === 1 ? 'file' : 'files'}${diffAdds || diffDels ? ` (${diffAdds ? `+${diffAdds}` : ''}${diffAdds && diffDels ? ' ' : ''}${diffDels ? `−${diffDels}` : ''})` : ''}`;
  const projectContext = resolveProjectContext(
    store.projectsEnabled.value,
    store.projects.value,
    session,
    store.activeProjectId.value,
  );
  const currentPlan = store.currentPlan.value;
  const currentPlanSummary = planSummary(currentPlan);
  const planStatus = currentPlanSummary.complete
    ? `All ${currentPlanSummary.total} steps complete`
    : `Step ${currentPlanSummary.position} of ${currentPlanSummary.total}, ${currentPlanSummary.completed} of ${currentPlanSummary.total} complete`;
  const planTitle = [planStatus, currentPlanSummary.activeStep].filter(Boolean).join('\n');
  return (
    <header ref={header} class="main-header" tabIndex={-1}>
      <div class="header-title-row">
        <div class="header-left">
          <button
            class="icon-btn mobile-menu"
            id="mobileMenuBtn"
            aria-label="Open sidebar"
            aria-expanded={store.sidebarOpen.value}
            aria-controls="sidebar"
            onClick={() => {
              store.sidebarOpen.value = true;
            }}
          >
            <Icon name="menu" />
          </button>
          <HeaderBreadcrumb context={projectContext} />
          {store.networkState.value !== 'online' && (
            <span
              class={`connection-state ${store.networkState.value === 'offline' ? 'bad' : ''}`}
              id="connectionState"
              aria-live="polite"
            >
              {store.networkState.value === 'retrying' ? 'Reconnecting…' : store.networkState.value}
            </span>
          )}
        </div>
        <HeaderExtensions />
        {store.selectionStore.headerLoading.value ? (
          <div
            class="header-controls-row"
            role="status"
            aria-label="Loading session controls"
            aria-busy="true"
          />
        ) : (
          <div class="header-controls-row">
            {!composerOpen(store) && (
              <>
                {session?.activeModel && (
                  <span class="header-model" title={session.activeModel}>
                    {compactModelLabel(session.activeModel)}
                  </span>
                )}
                <ContextMeter />
              </>
            )}
            <ActivityMeter />
            <div class="header-context-actions">
              {resumableShell && session && (
                <button
                  type="button"
                  class={`header-action shell-return shell-return-${store.shellStore.status.value}`}
                  aria-label="Return to shell"
                  title="Return to shell"
                  onClick={() => store.shellStore.show(session.id)}
                >
                  <span class="shell-return-dot" aria-hidden="true" />
                  <Icon class="shell-return-icon" name="terminal" />
                  <span class="shell-return-label">Shell</span>
                </button>
              )}
              {currentPlan && (
                <button
                  class={`header-action plan-toggle ${currentPlanSummary.complete ? 'complete' : ''}`}
                  id="planToggleBtn"
                  type="button"
                  aria-expanded={store.planVisible.value}
                  aria-controls="planSurface"
                  aria-label={`${store.planVisible.value ? 'Close' : 'Open'} current plan. ${planStatus}`}
                  title={planTitle}
                  onClick={() => {
                    if (store.planVisible.value) store.closePlan();
                    else store.openPlan();
                  }}
                >
                  {currentPlanSummary.complete ? (
                    <Icon class="plan-toggle-check" name="check" />
                  ) : (
                    <>
                      <span class="plan-toggle-word">Plan</span>
                      <PlanStrip
                        position={currentPlanSummary.position}
                        total={currentPlanSummary.total}
                      />
                    </>
                  )}
                </button>
              )}
            </div>
            {showDiff && (
              <button
                class={`icon-btn diff-toggle header-action ${store.diff.value.open ? 'active' : ''}`}
                id="diffToggleBtn"
                type="button"
                aria-label={`Toggle file changes: ${diffTitle}`}
                aria-expanded={store.diff.value.open}
                aria-controls="diffSidebar"
                title={diffTitle}
                onClick={() => void store.toggleDiff()}
              >
                <span class={`diff-toggle-badge ${!diffAdds && !diffDels ? 'no-stats' : ''}`}>
                  <span class="diff-toggle-file-count">
                    <span class="diff-toggle-file-icon" aria-hidden="true" />
                  </span>
                  {!store.diff.value.open && (
                    <>
                      {diffAdds > 0 && <span class="diff-toggle-stat-add">+{diffAdds}</span>}
                      {diffDels > 0 && <span class="diff-toggle-stat-del">−{diffDels}</span>}
                    </>
                  )}
                </span>
              </button>
            )}
          </div>
        )}
      </div>
    </header>
  );
}
