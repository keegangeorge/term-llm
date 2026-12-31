package proxyprofile

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/term-llm/term-llm/internal/testutil/must"
)

func TestOnRefusalDiscoveryProjection(t *testing.T) {
	providerBlock := ClientOnRefusal{Cyber: "private:secret-model", Policy: "off", Default: "Backup:vendor:model"}
	modelBlock := ClientOnRefusal{Default: "ungranted:other-model"}
	cfg := &ClientProviderConfig{
		OnRefusal: &providerBlock,
		Models: []ClientModelEntry{
			{ID: "override", OnRefusal: &modelBlock},
			{ID: "inherit"},
		},
	}
	caps := map[string]bool{OnRefusalDiscoveryCapability: true}
	granted := map[string]bool{"backup": true, "private": false}

	legacy, err := json.Marshal(cfg.AdvertisedForGrants(nil, granted))
	must.NoErr(t, err)
	if strings.Contains(string(legacy), `"on_refusal"`) || !strings.Contains(string(legacy), `"models":["override","inherit"]`) {
		t.Fatalf("legacy projection should omit on_refusal and retain scalar models: %s", legacy)
	}

	live := cfg.AdvertisedForGrants(caps, granted)
	if got, want := live.OnRefusal, (ClientOnRefusal{Cyber: "off", Policy: "off", Default: "Backup:vendor:model"}); got == nil || *got != want {
		t.Fatalf("provider projection = %+v, want %+v", got, want)
	}
	if got, want := live.Models[0].OnRefusal, (ClientOnRefusal{Default: "off"}); got == nil || *got != want {
		t.Fatalf("model projection = %+v, want %+v", got, want)
	}
	if live.Models[1].OnRefusal != nil {
		t.Fatal("model without an override should still inherit")
	}

	preview := cfg.AdvertisedFor(caps)
	if got := preview.OnRefusal.Cyber; got != "private:secret-model" {
		t.Fatalf("preview cyber target = %q, want unredacted target", got)
	}
	if got := preview.Models[0].OnRefusal.Default; got != "ungranted:other-model" {
		t.Fatalf("preview model target = %q, want unredacted target", got)
	}
}

func TestOnRefusalDiscoveryWithoutGrants(t *testing.T) {
	cfg := &ClientProviderConfig{OnRefusal: &ClientOnRefusal{Default: "backup"}}
	if got := cfg.AdvertisedFor(nil); got != nil {
		t.Fatalf("legacy projection of refusal-only config = %+v, want nil", got)
	}
	live := cfg.AdvertisedForGrants(map[string]bool{OnRefusalDiscoveryCapability: true}, nil)
	if live == nil || live.OnRefusal == nil || live.OnRefusal.Default != "off" {
		t.Fatalf("grantless projection = %+v, want explicit off", live)
	}
}
