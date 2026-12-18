import { fireEvent, render, screen } from '@testing-library/preact';
import { describe, expect, it, vi } from 'vitest';
import type { ExtensionInstallEndpoints } from '../api/extension-install';
import type { ExtensionListing } from '../stores/extension-runtime';
import { ExtensionBrowse, repositoryOf } from './ExtensionBrowse';

const listings: ExtensionListing[] = [
  {
    source: 'someone/term-llm-glow',
    url: 'https://github.com/someone/term-llm-glow',
    description: 'Repo text',
    stars: 12,
    license: 'MIT',
    official: false,
    manifest_checked: true,
    manifest: { title: 'Glow', description: 'Soft glow', css: true, js: true },
  },
  {
    source: 'term-llm/dracula',
    url: 'https://github.com/term-llm/dracula',
    stars: 5,
    official: true,
    manifest_checked: true,
    manifest: { title: 'Dracula', css: true },
  },
  {
    source: 'other/monorepo',
    url: 'https://github.com/other/monorepo',
    stars: 1,
    official: false,
    manifest_checked: true,
    manifest_error: 'no extension.yaml at the repository root',
  },
];

function view(
  installedSources: string[] = [],
  browse = vi.fn().mockResolvedValue({ query: '', topic: 't', listings, fetched_at: '' }),
) {
  const onInstall = vi.fn();
  const endpoints = { browse } as unknown as ExtensionInstallEndpoints;
  const result = render(
    <ExtensionBrowse
      endpoints={endpoints}
      installedSources={installedSources}
      disabled={false}
      onInstall={onInstall}
    />,
  );
  const details = result.container.querySelector('details')!;
  return { browse, onInstall, details };
}

function open(details: HTMLDetailsElement) {
  details.open = true;
  fireEvent(details, new Event('toggle'));
}

describe('ExtensionBrowse', () => {
  it('searches only once opened and installs through the preview flow', async () => {
    const { browse, onInstall, details } = view();
    expect(browse).not.toHaveBeenCalled();
    open(details);
    expect(browse).toHaveBeenCalledWith('', false);
    await screen.findByText('Glow');
    expect(screen.getByText(/JavaScript · ★ 12 · MIT/)).toBeInTheDocument();
    expect(screen.getByText(/CSS only · ★ 5/)).toBeInTheDocument();
    expect(screen.getByText('Official')).toBeInTheDocument();
    expect(screen.getAllByText('Community')).toHaveLength(2);
    expect(screen.getByRole('status')).toHaveTextContent('3 extensions found.');
    expect(screen.getByText('no extension.yaml at the repository root')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Install monorepo' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Install Glow' }));
    expect(onInstall).toHaveBeenCalledWith('someone/term-llm-glow');
  });

  it('marks installed repositories and refreshes on request', async () => {
    const { browse, details } = view(['Someone/term-llm-glow@v1']);
    open(details);
    await screen.findByText('Glow');
    expect(screen.getByText('Installed')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Install Glow' })).toBeNull();
    fireEvent.input(screen.getByRole('searchbox', { name: 'Search extensions' }), {
      target: { value: 'dark' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(browse).toHaveBeenLastCalledWith('dark', true);
  });

  it('shows Install when the manifest was not checked', async () => {
    const unchecked: ExtensionListing = {
      source: 'ghe/ext',
      url: 'https://github.com/ghe/ext',
      stars: 0,
      official: false,
      manifest_checked: false,
      manifest_error: 'extension.yaml not checked',
    };
    const { onInstall, details } = view(
      [],
      vi.fn().mockResolvedValue({ query: '', topic: 't', listings: [unchecked], fetched_at: '' }),
    );
    open(details);
    fireEvent.click(await screen.findByRole('button', { name: 'Install ext' }));
    expect(onInstall).toHaveBeenCalledWith('ghe/ext');
  });

  it('clears results when a search fails', async () => {
    const browse = vi
      .fn()
      .mockResolvedValueOnce({ query: '', topic: 't', listings, fetched_at: '' })
      .mockRejectedValueOnce(new Error('GitHub is rate limiting extension searches'));
    const { details } = view([], browse);
    open(details);
    await screen.findByText('Glow');
    fireEvent.click(screen.getByRole('button', { name: 'Search' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('rate limiting');
    expect(screen.queryByText('Glow')).toBeNull();
  });

  it('reduces install sources to their repository', () => {
    expect(repositoryOf('Owner/Repo/themes/dark@v2')).toBe('owner/repo');
  });
});
