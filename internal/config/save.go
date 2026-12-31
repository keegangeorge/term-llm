package config

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"

	"gopkg.in/yaml.v3"
)

// configBeforeSave reads the settings on disk that a fresh Config, as setup
// builds one, must not erase.
func configBeforeSave() (*Config, map[string]any, error) {
	path, err := FindConfigFile()
	if err != nil {
		return nil, nil, err
	}
	file, err := readFileSettings(path)
	if err != nil {
		return nil, nil, err
	}
	var existing Config
	if err := decodeSettings(file.mergedSettings(), &existing, path); err != nil {
		return nil, nil, err
	}
	applyProviderModelConfigs(&existing, providerModelConfigsFromFile(file))
	providers, _ := file.values["providers"].(map[string]any)
	return &existing, providers, nil
}

func modelsForSave(p, existing ProviderConfig, rawProvider any) any {
	// Models includes generated effort variants. Keep the source list intact
	// for setup and unchanged configs, including mixed entries and their order.
	unset := p.Models == nil && p.ModelConfigs == nil
	unchanged := slices.Equal(p.Models, existing.Models) && reflect.DeepEqual(p.ModelConfigs, existing.ModelConfigs)
	if unset || unchanged {
		raw, _ := rawProvider.(map[string]any)
		return raw["models"]
	}
	if len(p.ModelConfigs) == 0 {
		if len(p.Models) == 0 {
			return nil
		}
		return p.Models
	}
	var models []any
	derived := make(map[string]bool)
	for _, entry := range p.ModelConfigs {
		models = append(models, entry)
		name := entry.DisplayName()
		derived[name] = true
		for _, effort := range entry.ReasoningEfforts {
			derived[name+"-"+effort] = true
		}
	}
	for _, name := range p.Models {
		if !derived[name] {
			models = append(models, name)
		}
	}
	return models
}

// Save writes the config to disk
func Save(cfg *Config) error {
	// Materialized roots and scoped credentials are runtime-only. Saving a
	// loaded delegated configuration would erase its original routing intent.
	if cfg.Proxy.materialized {
		return fmt.Errorf("cannot save a materialized proxy configuration; edit the source configuration instead")
	}
	for _, provider := range cfg.Providers {
		if provider.ProxyBinding != "" {
			return fmt.Errorf("cannot save a materialized proxy configuration; edit the source configuration instead")
		}
	}
	path, err := GetConfigPath()
	if err != nil {
		return err
	}

	// Ensure directory exists
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create config directory: %w", err)
	}

	type saveProvider struct {
		Proxy                     *ProviderProxyConfig `yaml:"proxy,omitempty"`
		Type                      ProviderType         `yaml:"type,omitempty"`
		Model                     string               `yaml:"model,omitempty"`
		Models                    any                  `yaml:"models,omitempty"`
		AllowedModels             []string             `yaml:"allowed_models,omitempty"`
		FastModel                 string               `yaml:"fast_model,omitempty"`
		FastProvider              string               `yaml:"fast_provider,omitempty"`
		ServiceTier               string               `yaml:"service_tier,omitempty"`
		Safe                      *bool                `yaml:"safe,omitempty"`
		UsePreviousResponseID     *bool                `yaml:"use_previous_response_id,omitempty"`
		RequestEncryptedReasoning *bool                `yaml:"request_encrypted_reasoning,omitempty"`
		Responses                 ResponsesConfig      `yaml:"responses,omitempty"`
		FileUpload                *FileUploadConfig    `yaml:"file_upload,omitempty"`
		BaseURL                   string               `yaml:"base_url,omitempty"`
		AppURL                    string               `yaml:"app_url,omitempty"`
		AppTitle                  string               `yaml:"app_title,omitempty"`

		PromptCacheKeepalive *PromptCacheKeepalive  `yaml:"prompt_cache_keepalive,omitempty"`
		OnRefusal            *RefusalHandoverConfig `yaml:"on_refusal,omitempty"`
	}
	type saveExec struct {
		Suggestions int `yaml:"suggestions"`
	}
	type saveImage struct {
		Provider string `yaml:"provider,omitempty"`
	}
	type saveProxy struct {
		URL       string    `yaml:"url,omitempty"`
		Token     string    `yaml:"token,omitempty"`
		Tag       string    `yaml:"tag,omitempty"`
		Direct    []string  `yaml:"direct,omitempty"`
		Providers *[]string `yaml:"providers,omitempty"`
	}
	type saveConfig struct {
		Proxy           *saveProxy              `yaml:"proxy,omitempty"`
		MCP             *MCPConfig              `yaml:"mcp,omitempty"`
		DefaultProvider string                  `yaml:"default_provider,omitempty"`
		CredentialsDir  string                  `yaml:"credentials_dir,omitempty"`
		CacheKeepalive  *PromptCacheKeepalive   `yaml:"prompt_cache_keepalive,omitempty"`
		Exec            saveExec                `yaml:"exec"`
		Image           *saveImage              `yaml:"image,omitempty"`
		Providers       map[string]saveProvider `yaml:"providers,omitempty"`
	}

	saved := saveConfig{
		DefaultProvider: cfg.DefaultProvider,
		CredentialsDir:  cfg.CredentialsDir,
		Exec:            saveExec{Suggestions: cfg.Exec.Suggestions},
		Providers:       make(map[string]saveProvider, len(cfg.Providers)),
	}
	if p := cfg.Proxy; p.URL != "" || p.Token != "" || p.Tag != "" || len(p.Direct) != 0 || p.Providers != nil {
		saved.Proxy = &saveProxy{URL: p.URL, Token: p.Token, Tag: p.Tag, Direct: p.Direct}
		if p.Providers != nil {
			saved.Proxy.Providers = &p.Providers
		}
	}
	if saved.CredentialsDir == "" {
		// Setup creates a fresh Config: preserve the YAML path, never bake in
		// an effective environment override or erase an existing selection.
		saved.CredentialsDir, err = ReadCredentialsDir()
		if err != nil {
			return fmt.Errorf("preserve credentials_dir: %w", err)
		}
	}
	existing, rawProviders, err := configBeforeSave()
	if err != nil {
		return fmt.Errorf("preserve existing settings: %w", err)
	}
	saved.CacheKeepalive = cmp.Or(cfg.PromptCacheKeepalive, existing.PromptCacheKeepalive)
	policy := cfg.MCP
	if len(policy.Servers) == 0 {
		// Setup wizards save a fresh config. Missing policy is not permission
		// to erase the existing guardrail, including when it cannot be read.
		policy, err = LoadMCPPolicy()
		if err != nil {
			return fmt.Errorf("preserve MCP policy: %w", err)
		}
	}
	if len(policy.Servers) != 0 {
		saved.MCP = &policy
	}
	if cfg.Image.Provider != "" {
		saved.Image = &saveImage{Provider: cfg.Image.Provider}
	}
	for name, p := range cfg.Providers {
		saved.Providers[name] = saveProvider{
			Proxy:                     p.Proxy,
			Type:                      p.Type,
			Model:                     p.Model,
			Models:                    modelsForSave(p, existing.Providers[name], rawProviders[name]),
			AllowedModels:             p.AllowedModels,
			FastModel:                 p.FastModel,
			FastProvider:              p.FastProvider,
			ServiceTier:               p.ServiceTier,
			Safe:                      p.Safe,
			UsePreviousResponseID:     p.UsePreviousResponseID,
			RequestEncryptedReasoning: p.RequestEncryptedReasoning,
			Responses:                 p.Responses,
			FileUpload:                p.FileUpload,
			BaseURL:                   p.BaseURL,
			AppURL:                    p.AppURL,
			AppTitle:                  p.AppTitle,
			PromptCacheKeepalive:      cmp.Or(p.PromptCacheKeepalive, existing.Providers[name].PromptCacheKeepalive),
			OnRefusal:                 cmp.Or(p.OnRefusal, existing.Providers[name].OnRefusal),
		}
	}

	allowedModels, err := providerAllowedModelsForSave(cfg, existing)
	if err != nil {
		return fmt.Errorf("preserve provider model policy: %w", err)
	}
	for name, allowed := range allowedModels {
		p := saved.Providers[name]
		p.AllowedModels = allowed
		saved.Providers[name] = p
	}

	data, err := yaml.Marshal(saved)
	if err != nil {
		return fmt.Errorf("failed to marshal config: %w", err)
	}

	return WritePrivateConfigFile(path, data)
}
