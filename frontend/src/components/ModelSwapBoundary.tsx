import { useId, useState } from 'preact/hooks';
import type { CoreRefusalDetails } from '../api/generated/types';
import { useStore } from '../app/context';
import { modelSwitchResponseId, modelSwitchWasAbandoned } from '../domain/response';
import type { AppStore } from '../stores/app-store';
import { Icon } from './Icon';
import './model-swap.css';

function modelIdentity(provider: unknown, model: unknown, effort: unknown, showEffort: boolean) {
  const providerText = String(provider || '').trim();
  const modelText = String(model || '').trim();
  const base = providerText && modelText ? `${providerText}:${modelText}` : modelText;
  if (!showEffort) return base;
  return `${base} · ${String(effort || '').trim() || 'auto'}`;
}

function legacyModelSwapText(content: string) {
  return content
    .trim()
    .replace(/^↔\s*/, '')
    .replace(/^Model switch:\s*/i, '');
}

interface ModelSwapPresentation {
  boundaryId?: string;
  responseId?: string;
  id?: string;
  durableRowId?: number;
  content: string;
  fromProvider?: string;
  fromModel?: string;
  fromEffort?: string;
  toProvider?: string;
  toModel?: string;
  toEffort?: string;
  swapStatus?: string;
  swapStrategy?: string;
  refusal?: CoreRefusalDetails;
}

function activeModelSwitchResponse(store: AppStore) {
  const run = store.activeProjection.value?.run;
  if (run && ['connecting', 'checking', 'streaming', 'cancelling'].includes(run.status))
    return run.responseId;
  const responseId = store.activeSession.value?.activeResponseId;
  return responseId !== run?.responseId ? responseId : undefined;
}

function modelSwapDetails(store: AppStore, swap: ModelSwapPresentation, transient: boolean) {
  const activeResponseId = activeModelSwitchResponse(store);
  const { fromModel, toModel = '' } = swap;
  const effortChanged = (swap.fromEffort || '') !== (swap.toEffort || '');
  const structured = Boolean(toModel && (fromModel || swap.swapStatus !== undefined));
  const from = fromModel
    ? modelIdentity(swap.fromProvider, fromModel, swap.fromEffort, effortChanged)
    : 'previous model';
  const refusedBy = fromModel
    ? modelIdentity(swap.fromProvider, fromModel, '', false)
    : 'previous model';
  const to = modelIdentity(swap.toProvider, toModel, swap.toEffort, effortChanged);
  const interrupted =
    swap.boundaryId &&
    swap.swapStatus === 'started' &&
    !store.selectionStore.unverifiedSessionId.value &&
    (!activeResponseId || modelSwitchResponseId(swap) !== activeResponseId);
  const status = interrupted ? 'interrupted' : swap.swapStatus;
  const abandoned = modelSwitchWasAbandoned(status);
  const pending = status === 'started' && (transient || swap.boundaryId);
  const handover = swap.swapStrategy === 'handover';
  const isRefusal = !transient && (swap.swapStrategy === 'refusal' || Boolean(swap.refusal));
  const refusalType = swap.refusal?.type?.trim() || '';
  const refusalCode = swap.refusal?.code?.trim() || '';
  const refusalMessage = swap.refusal?.message?.trim() || '';
  const handoverDetail = handover ? ' using handover' : '';
  const dividerLabel = !structured
    ? legacyModelSwapText(swap.content)
    : abandoned
      ? `Switch from ${from} to ${to} ${status}; continuing on ${from}`
      : pending
        ? `Switching from ${from} to ${to}${handoverDetail}`
        : isRefusal
          ? `Model changed from ${from} to ${to} after refusal`
          : `Model changed from ${from} to ${to}${handoverDetail}`;
  const label =
    structured && isRefusal
      ? `${refusedBy} refused this request${refusalType ? ` (${refusalType})` : ''}; switched to ${to} after refusal`
      : dividerLabel;
  return {
    structured,
    from,
    refusedBy,
    to,
    label,
    dividerLabel,
    failed: status === 'failed',
    isRefusal,
    refusalType,
    refusalCode,
    refusalMessage,
    detail: abandoned
      ? status
      : pending
        ? handover
          ? 'switching via handover'
          : 'switching'
        : isRefusal
          ? 'after refusal'
          : handover
            ? 'handover'
            : undefined,
  };
}

export interface ModelSwapProps {
  swap: ModelSwapPresentation;
  transient?: boolean;
  announce?: boolean;
}

export function ModelSwapBoundary({ swap, transient = false, announce }: ModelSwapProps) {
  const store = useStore();
  const [detailsOpen, setDetailsOpen] = useState(false);
  const detailsId = useId();
  const {
    structured,
    from,
    refusedBy,
    to,
    label,
    dividerLabel,
    failed,
    isRefusal,
    refusalType,
    refusalCode,
    refusalMessage,
    detail,
  } = modelSwapDetails(store, swap, transient);
  if (announce) return <>{label}</>;
  const hasRefusalDetails = Boolean(refusalMessage || refusalCode);
  const classes = [
    'message',
    'model-swap-divider',
    failed && 'failed',
    transient && 'transient',
    isRefusal && 'has-refusal',
  ]
    .filter(Boolean)
    .join(' ');
  const dividerContent = (
    <>
      {!transient && <span class="visually-hidden">{isRefusal ? dividerLabel : label}</span>}
      <span class="model-swap-line" aria-hidden="true" />
      <span class="model-swap-label" aria-hidden="true">
        {structured ? (
          <>
            <span class="model-swap-from">{from}</span>
            <span class="model-swap-arrow" aria-hidden="true">
              <Icon class="glyph-icon" name="arrow-right" />
            </span>
            <span class="model-swap-to">{to}</span>
            {detail && (
              <>
                {isRefusal && (
                  <span class="model-swap-sep" aria-hidden="true">
                    ·
                  </span>
                )}
                <span class="model-swap-detail">{detail}</span>
              </>
            )}
          </>
        ) : (
          legacyModelSwapText(swap.content)
        )}
      </span>
      <span class="model-swap-line" aria-hidden="true" />
    </>
  );
  const content = isRefusal ? (
    <>
      <div class="model-swap-refusal">
        <div class="model-swap-refusal-header">
          <Icon class="model-swap-refusal-icon" name="alert-circle" />
          <span class="model-swap-refusal-summary">
            <strong class="model-swap-refusal-model">{refusedBy}</strong> refused this request
            {refusalType && <span class="model-swap-refusal-type"> · {refusalType}</span>}
          </span>
          {hasRefusalDetails && (
            <button
              type="button"
              class="model-swap-refusal-toggle"
              aria-expanded={detailsOpen}
              aria-controls={detailsId}
              onClick={() => setDetailsOpen((open) => !open)}
            >
              <span>Details</span>
              <Icon class="model-swap-refusal-chevron" name="chevron-down" />
            </button>
          )}
        </div>
        {hasRefusalDetails && (
          <div id={detailsId} class="model-swap-refusal-details" hidden={!detailsOpen}>
            {refusalMessage && <p class="model-swap-refusal-message">{refusalMessage}</p>}
            {refusalCode && (
              <div class="model-swap-refusal-code">
                Code: <code>{refusalCode}</code>
              </div>
            )}
          </div>
        )}
      </div>
      <div class="model-swap-divider-row">{dividerContent}</div>
    </>
  ) : (
    dividerContent
  );
  return transient ? (
    <div class={classes} aria-hidden="true">
      {content}
    </div>
  ) : (
    <article class={classes} data-message-id={swap.id} data-durable-id={swap.durableRowId}>
      {content}
    </article>
  );
}
