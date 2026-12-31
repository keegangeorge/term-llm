import { expect, it } from 'vitest';
import type { ProxyAdminRoute, ProxyCaller, ProxyState } from '../src/api/proxy-client';
import { refusalWarnings } from './client-config-refusal';
import { providerGroups } from './provider-groups';
import { withSingletonProviders } from './test-fixtures';

function route(name: string, provider = name, enabled = true): ProxyAdminRoute {
  return {
    name,
    provider,
    enabled,
    profile: 'openai',
    serves: [`providers.${provider}.base_url`],
    local_prefix: `/${name}/`,
    upstream: 'https://example.test/v1',
    allow_insecure_http: false,
    caller_auth: { header: 'Authorization', prefix: 'Bearer ' },
    set_headers: {},
  };
}

function caller(id: string, grants: string[], revoked = false): ProxyCaller {
  return { id, name: id, grants, revoked, created: 1, created_by: '', external_id: '' };
}

function fixture(routes: ProxyAdminRoute[], callers: ProxyCaller[] = []) {
  const state: ProxyState = withSingletonProviders({
    auth: 'bearer',
    mode: 'ui',
    csrf: '',
    revision: 1,
    defaults: null,
    secrets: [],
    admin_keys: [],
    routes,
    callers,
    providers: [],
  });
  return { state, source: providerGroups(state)[0] };
}

it('warns once per missing or disabled target across provider and model rules, skipping off', () => {
  const { source, state } = fixture([route('source'), route('paused', 'paused', false)]);
  expect(
    refusalWarnings(
      {
        on_refusal: { default: ' Unknown :model:high ', cyber: ' OFF ' },
        models: [
          'plain-model',
          { id: 'custom', on_refusal: { cyber: 'unknown', policy: 'paused' } },
        ],
      },
      source,
      state,
    ),
  ).toEqual([expect.stringContaining('“unknown”'), expect.stringContaining('“paused”')]);
});

it('counts eligible source clients with an enabled target grant, not pending or revoked access', () => {
  const { source, state } = fixture(
    [
      route('source'),
      route('source-disabled', 'source', false),
      route('target'),
      route('target-disabled', 'target', false),
    ],
    [
      caller('both', ['source', 'target']),
      { ...caller('source-only', ['source', 'target-disabled']), pending: ['target'] },
      caller('target-only', ['source-disabled', 'target']),
      caller('revoked', ['source', 'target'], true),
    ],
  );
  state.providers.find(({ id }) => id === 'target')!.config = { allowed_models: ['listed'] };
  const config = { on_refusal: { cyber: 'target:model-not-in-a-local-list' } };
  expect(refusalWarnings(config, source, state)).toEqual([
    expect.stringContaining('1 of 2 approved clients'),
  ]);
  expect(refusalWarnings(config, source, { ...state, callers: [state.callers[0]] })).toEqual([]);
});

it('uses the advertised inference binding, not the group name or a companion grant', () => {
  const { source, state } = fixture(
    [
      route('source'),
      { ...route('cli', 'group'), serves: ['providers.child.base_url'] },
      { ...route('aux', 'group'), serves: ['transcription: group'] },
    ],
    [caller('client', ['source', 'aux'])],
  );
  expect(
    refusalWarnings({ on_refusal: { cyber: 'child', policy: 'group' } }, source, state),
  ).toEqual([
    expect.stringContaining('0 of 1 approved clients'),
    expect.stringContaining('“group” has no enabled inference route'),
  ]);
});
