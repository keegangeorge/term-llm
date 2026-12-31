import type { ProxyProviderClientConfig, ProxyState } from '../src/api/proxy-client';
import { el } from './dom';
import { providerGroups, type ProviderGroup } from './provider-groups';

export function modelRefusalRules(config: ProxyProviderClientConfig) {
  return (config.models ?? []).flatMap((model) =>
    typeof model !== 'string' && model.on_refusal ? [model.on_refusal] : [],
  );
}

/** Advisory only: model availability and actual discovery grants are checked separately. */
export function refusalWarnings(
  config: ProxyProviderClientConfig,
  source: ProviderGroup,
  state: ProxyState,
): string[] {
  const blocks = [config.on_refusal, ...modelRefusalRules(config)];
  const targets = new Set<string>();
  for (const block of blocks) {
    for (const raw of [block?.cyber, block?.policy, block?.default]) {
      const target = raw?.trim().toLowerCase();
      if (!target || target === 'off') continue;
      const id = target.split(':', 1)[0].trim();
      if (id) targets.add(id);
    }
  }
  if (!targets.size) return [];

  // Use client inference bindings, not group IDs: e.g. a grok-bin grant
  // in the grok group doesn't give the client access to grok itself.
  const inference = providerGroups(state).flatMap((group) =>
    group.family === 'inference' ? group.routes : [],
  );
  const routesFor = (id: string) =>
    inference.filter((route) => route.enabled && route.serves.includes(`providers.${id}.base_url`));
  const sourceRoutes = routesFor(source.id);
  const approved = state.callers.filter(
    (caller) => !caller.revoked && sourceRoutes.some((route) => caller.grants.includes(route.name)),
  );
  const warnings: string[] = [];
  for (const id of targets) {
    const routes = routesFor(id);
    if (!routes.length) {
      warnings.push(`Refusal handover target “${id}” has no enabled inference route.`);
      continue;
    }
    const covered = approved.filter((caller) =>
      routes.some((route) => caller.grants.includes(route.name)),
    ).length;
    if (covered < approved.length) {
      warnings.push(
        `Only ${covered} of ${approved.length} approved clients have access to “${id}”.`,
      );
    }
  }
  return warnings;
}

export function renderRefusalWarnings(box: HTMLElement, warnings: string[]): void {
  box.classList.toggle('warning', warnings.length > 0);
  box.replaceChildren();
  if (warnings.length) {
    box.append(
      el('strong', 'Clients without access keep the original refusal.'),
      ...warnings.map((warning) => el('p', warning)),
    );
  }
}
