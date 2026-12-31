package serve

import (
	"context"
	"errors"
	"time"

	"github.com/term-llm/term-llm/internal/app/serve/modelcatalog"
	"github.com/term-llm/term-llm/internal/llm"
	"github.com/term-llm/term-llm/internal/llm/core"
)

func (s *serveServer) listModels(ctx context.Context, queryProvider string, fallback bool) ([]core.ModelInfo, string, error) {
	cfg := s.currentConfig()
	if queryProvider == "" {
		queryProvider = cfg.DefaultProvider
	}
	if catalog, ok := modelcatalog.ResolveGemini(cfg, queryProvider); ok {
		if err := llm.ProviderUnavailableError(cfg, queryProvider); err != nil {
			return nil, "", err
		}
		if cfg.ProviderProxyUnavailable(queryProvider) {
			return nil, "", errors.New("Gemini proxy route unavailable")
		}
		if s.isShuttingDown() {
			return nil, "", context.Canceled
		}
		models := s.listGeminiModels(ctx, queryProvider, catalog)
		if fallback && len(models) == 0 {
			models = llm.LocalDiscoveryModels(cfg, queryProvider)
		}
		return models, queryProvider, nil
	}
	provider, key, err := s.getModelsProvider(ctx, queryProvider)
	if errors.Is(err, llm.ErrSignInRequired) {
		if !fallback {
			return nil, queryProvider, nil
		}
		return llm.LocalDiscoveryModels(cfg, queryProvider), queryProvider, nil
	}
	if err != nil {
		return nil, "", err
	}

	// Catalog rows belong to the selected connection. In particular, the
	// global OpenRouter warm cache cannot stand in for a configured instance,
	// even when that instance uses the public API root.
	listCtx, stop := s.contextWithShutdown(ctx)
	defer stop()
	var saved func() []core.ModelInfo
	if fallback {
		saved = func() []core.ModelInfo { return llm.SavedSlowCatalog(cfg, queryProvider) }
	}
	models, err := s.modelsCache.RefreshBehind(listCtx, key, saved, func(ctx context.Context) ([]core.ModelInfo, bool, error) {
		ctx, stop := s.contextWithShutdown(ctx)
		defer stop()
		ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
		defer cancel()
		listed, current, err := modelcatalog.List(ctx, provider)
		if s.isShuttingDown() || key != s.modelsProviderFlight.Key(queryProvider) {
			return nil, false, context.Canceled
		}
		return listed, current, err
	})
	s.logListingError(queryProvider, err)
	if fallback && len(models) == 0 {
		models = llm.LocalDiscoveryModels(cfg, queryProvider)
	}
	return models, queryProvider, nil
}

// listGeminiModels returns authoritative local rows or the scope's live rows.
func (s *serveServer) listGeminiModels(ctx context.Context, name string, catalog modelcatalog.Gemini) []core.ModelInfo {
	if catalog.Key == "" {
		return catalog.Local
	}
	models, err := s.modelsCache.Refresh(ctx, catalog.RowsKey(), func(ctx context.Context) ([]core.ModelInfo, bool, error) {
		rows, err := catalog.Refresh(ctx)
		if s.isShuttingDown() {
			return nil, false, context.Canceled
		}
		return rows, true, err
	})
	s.logListingError(name, err)
	return models
}

func (s *serveServer) logListingError(name string, err error) {
	if err != nil && !errors.Is(err, llm.ErrListModelsUnsupported) {
		s.verboseLog("ListModels(%q) failed: %v", name, err)
	}
}

func (s *serveServer) isShuttingDown() bool {
	select {
	case <-s.shutdownCh:
		return true
	default:
		return false
	}
}

func (s *serveServer) cachedModelsProvider(name string) (core.Provider, error) {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	if s.isShuttingDown() {
		return nil, context.Canceled
	}
	return s.modelsProviders[name], nil
}

func (s *serveServer) getModelsProvider(ctx context.Context, name string) (core.Provider, string, error) {
	if name == "" {
		name = s.currentConfig().DefaultProvider
	}
	key := s.modelsProviderFlight.Key(name)
	p, err := s.modelsProviderFlight.Get(ctx, key, s.shutdownCh,
		func() (core.Provider, error) { return s.cachedModelsProvider(name) },
		func() (core.Provider, error) {
			return modelcatalog.BuildProvider(s.currentConfig(), name, s.newModelsProvider)
		},
		func(p core.Provider) (core.Provider, bool, error) { return s.keepModelsProvider(name, key, p) },
	)
	if err != nil {
		return nil, "", err
	}
	return p, key, nil
}

func (s *serveServer) keepModelsProvider(name, key string, p core.Provider) (core.Provider, bool, error) {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	if s.isShuttingDown() || key != s.modelsProviderFlight.Key(name) {
		return nil, false, context.Canceled
	}
	if kept := s.modelsProviders[name]; kept != nil {
		return kept, false, nil
	}
	if s.modelsProviders == nil {
		s.modelsProviders = make(map[string]core.Provider)
	}
	s.modelsProviders[name] = p
	return p, true, nil
}

// An edit can race runtime creation or find an active session that cannot
// yet be evicted. Rebuild it on the next idle turn, not mid-response.
func (s *serveServer) providerNeedsRefresh(rt *serveRuntime) bool {
	return rt != nil && s.store != nil && s.modelsProviderFlight.ChangedSince(rt.selection().Key, rt.providerEpoch) && !rt.hasActiveActivity()
}

func (s *serveServer) providerCredentialsChanged(name string) {
	s.providerCreds.Forget(name)
	s.modelsMu.Lock()
	key := s.modelsProviderFlight.Invalidate(name)
	provider := s.modelsProviders[name]
	delete(s.modelsProviders, name)
	s.modelsMu.Unlock()
	modelcatalog.CleanupProvider(provider)
	s.modelsCache.Forget(key)
	if s.sessionMgr != nil && s.store != nil {
		s.sessionMgr.evictIdle(func(rt *serveRuntime) bool { return rt.selection().Key == name })
	}
}

func (s *serveServer) closeModelCatalog(ctx context.Context) error {
	cacheDone, flightDone := s.modelsCache.Close(), s.modelsProviderFlight.Close()
	return s.mentionSearch.CloseAndDrain(ctx, func() {
		<-cacheDone
		<-flightDone
		s.cleanModelProviders()
	})
}

func (s *serveServer) cleanModelProviders() {
	s.modelsMu.Lock()
	providers := s.modelsProviders
	s.modelsProviders = nil
	s.modelsMu.Unlock()
	for _, p := range providers {
		modelcatalog.CleanupProvider(p)
	}
}
