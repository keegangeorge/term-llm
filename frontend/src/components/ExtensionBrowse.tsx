import { useState } from 'preact/hooks';
import type { ExtensionInstallEndpoints } from '../api/extension-install';
import type { ExtensionListing } from '../stores/extension-runtime';
import { errorMessage } from '../domain/text';

/** "owner/repo" of an install source such as owner/repo/sub/path@ref. */
export function repositoryOf(source: string) {
  return source.split('@')[0].split('/').slice(0, 2).join('/').toLowerCase();
}

function contents(listing: ExtensionListing) {
  const m = listing.manifest;
  if (!m) return [];
  const kinds = [m.js ? 'JavaScript' : m.css ? 'CSS only' : 'Icons only'];
  if (m.database) kinds.push('Server SQL');
  return kinds;
}

function BrowseCard({
  listing,
  installed,
  disabled,
  onInstall,
}: {
  listing: ExtensionListing;
  installed: boolean;
  disabled: boolean;
  onInstall: (source: string) => void;
}) {
  const title = listing.manifest?.title || listing.source.split('/')[1];
  const description = listing.manifest?.description || listing.description;
  const facts = [...contents(listing), `★ ${listing.stars}`, listing.license].filter(Boolean);
  // Without a manifest read the preview still checks everything.
  const installable = listing.manifest || !listing.manifest_checked;
  return (
    <li class="extension-card extension-listing">
      <span class="extension-listing-text">
        <strong>
          {title}{' '}
          <span class={`extension-origin ${listing.official ? 'is-official' : ''}`}>
            {listing.official ? 'Official' : 'Community'}
          </span>
        </strong>
        <small>
          <a href={listing.url} target="_blank" rel="noreferrer noopener">
            {listing.source}
          </a>{' '}
          · {facts.join(' · ')}
        </small>
        {description && <small>{description}</small>}
        {listing.manifest_error && <small>{listing.manifest_error}</small>}
      </span>
      {installed ? (
        <span class="extension-listing-installed">Installed</span>
      ) : (
        installable && (
          <button
            type="button"
            class="btn"
            disabled={disabled}
            aria-label={`Install ${title}`}
            onClick={() => onInstall(listing.source)}
          >
            Install
          </button>
        )
      )}
    </li>
  );
}

/**
 * Searches GitHub for repositories tagged term-llm-extension. Install opens the
 * same preview and safety checks as Install from GitHub.
 */
export function ExtensionBrowse({
  endpoints,
  installedSources,
  disabled,
  hidden,
  onInstall,
}: {
  endpoints: ExtensionInstallEndpoints;
  installedSources: string[];
  disabled: boolean;
  hidden?: boolean;
  onInstall: (source: string) => void;
}) {
  const [query, setQuery] = useState('');
  const [listings, setListings] = useState<ExtensionListing[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const installed = new Set(installedSources.map(repositoryOf));
  const search = async (refresh = false) => {
    setLoading(true);
    setError('');
    try {
      setListings((await endpoints.browse(query, refresh)).listings);
    } catch (err) {
      setListings([]);
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  };
  return (
    <details
      class="extension-browse"
      hidden={hidden}
      onToggle={(event) => {
        if (event.currentTarget.open && listings === null && !loading) void search();
      }}
    >
      <summary>Browse extensions</summary>
      <form
        class="extension-install-row"
        role="search"
        onSubmit={(event) => {
          event.preventDefault();
          void search();
        }}
      >
        <input
          type="search"
          aria-label="Search extensions"
          placeholder="Search themes and tools"
          maxLength={64}
          value={query}
          readOnly={loading}
          onInput={(event) => setQuery(event.currentTarget.value)}
        />
        <button type="submit" class="btn" disabled={loading}>
          {loading ? 'Searching…' : 'Search'}
        </button>
        {listings && (
          <button
            type="button"
            class="btn"
            disabled={loading}
            title="Search GitHub again instead of using cached results"
            onClick={() => void search(true)}
          >
            Refresh
          </button>
        )}
      </form>
      {error && (
        <p class="extension-error" role="alert">
          {error}
        </p>
      )}
      <p class="extension-caption" role="status" aria-live="polite">
        {loading
          ? 'Searching GitHub…'
          : listings && !error
            ? listings.length
              ? `${listings.length} extension${listings.length === 1 ? '' : 's'} found.`
              : 'No extensions found.'
            : ''}
      </p>
      {listings && listings.length > 0 && (
        <ul
          class="extension-list extension-browse-list"
          aria-label="Extensions on GitHub"
          aria-busy={loading}
        >
          {listings.map((listing) => (
            <BrowseCard
              key={listing.source}
              listing={listing}
              installed={installed.has(listing.source.toLowerCase())}
              disabled={disabled || loading}
              onInstall={onInstall}
            />
          ))}
        </ul>
      )}
      <p class="extension-caption">
        Public GitHub repositories tagged <code>term-llm-extension</code>. Community extensions
        aren’t reviewed by anyone; Install shows a preview and runs the same checks as Install from
        GitHub.
      </p>
    </details>
  );
}
