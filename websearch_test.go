package llmcost

import (
	"encoding/json"
	"math/big"
	"testing"
)

// parseKey parses one fixture spec under key, through [Parse] — the path that
// gives a key its provider's web search fee.
func parseKey(t *testing.T, key, spec string) Rates {
	t.Helper()
	snap, err := Parse([]byte(`{"` + key + `": ` + spec + `}`))
	if err != nil {
		t.Fatal(err)
	}
	return snap.models[key][TierStandard]
}

// TestWebSearchFee encodes the provider-hosted web search fee: each search
// the response reports bills the model's flat per-search fee on top of its
// tokens — $0.01 = 1,000 nls on Anthropic's $10 per 1,000 searches — and
// zero searches bill nothing extra. Two searches with opus-4-6's tokens
// (1000×5e-6 + 100×2.5e-5 = 750 nls) are 750 + 2×1,000 = 2,750 nls.
func TestWebSearchFee(t *testing.T) {
	r := parseKey(t, "claude-opus-4-6", opus46Spec)
	for searches, want := range map[int64]Nls{0: 750, 1: 1750, 2: 2750} {
		if got, ok := price(r, ClaudeUsage{InputTokens: 1000, OutputTokens: 100, WebSearchRequests: searches}); !ok || got != want {
			t.Errorf("%d searches = %d, %v; want %d, true", searches, got, ok, want)
		}
	}
	o := parseKey(t, "gpt-5.4", gpt54Spec)
	if got, ok := price(o, OpenAIUsage{InputTokens: 1000, CachedInputTokens: 400, OutputTokens: 100, WebSearchRequests: 2}); !ok || got != 310+2000 {
		t.Errorf("openai 2 searches = %d, %v; want 2310, true", got, ok)
	}
}

// TestWebSearchFeeIsFlat encodes that the per-search fee is never scaled:
// fast mode and pinned geo multiply Anthropic's tokens, data residency and a
// context-window tier OpenAI's, but a search costs the same flat fee under
// every one of them. Each case's tokens are priced without searches and the
// fee must add exactly 2,000 nls for two searches.
func TestWebSearchFeeIsFlat(t *testing.T) {
	claude := parseKey(t, "claude-opus-4-6", opus46Spec)
	openai := parseKey(t, "gpt-5.4", gpt54Spec)
	for name, tc := range map[string]struct {
		r          Rates
		with, sans Usage
	}{
		"fast+us": {claude,
			ClaudeUsage{InputTokens: 1000, OutputTokens: 100, Speed: "fast", InferenceGeo: "us", WebSearchRequests: 2},
			ClaudeUsage{InputTokens: 1000, OutputTokens: 100, Speed: "fast", InferenceGeo: "us"}},
		"eu residency": {openai,
			OpenAIUsage{InputTokens: 1000, OutputTokens: 100, DataResidency: "eu", WebSearchRequests: 2},
			OpenAIUsage{InputTokens: 1000, OutputTokens: 100, DataResidency: "eu"}},
		"above 272k": {openai,
			OpenAIUsage{InputTokens: 300_000, OutputTokens: 100, WebSearchRequests: 2},
			OpenAIUsage{InputTokens: 300_000, OutputTokens: 100}},
		"priority": {table()["gpt-5.5"][TierPriority],
			OpenAIUsage{InputTokens: 1000, OutputTokens: 100, ServiceTier: TierPriority, WebSearchRequests: 2},
			OpenAIUsage{InputTokens: 1000, OutputTokens: 100, ServiceTier: TierPriority}},
	} {
		with, ok1 := price(tc.r, tc.with)
		sans, ok2 := price(tc.r, tc.sans)
		if !ok1 || !ok2 || with-sans != 2000 {
			t.Errorf("%s: %d with searches, %d without (%v, %v); want exactly 2000 apart", name, with, sans, ok1, ok2)
		}
	}
}

// TestWebSearchFeeOwnership pins who sets the search fee: the provider's list
// fee for its standard tool, on every key Anthropic or OpenAI bills — not
// LiteLLM's per-model search_context_cost_per_query, which is absent for
// gpt-5.4 and carries the retired preview tool's $25 per 1,000 for gpt-4o.
// Keys another provider bills (Azure, Vertex AI, Fireworks), the OpenAI
// models whose search content bills as a fixed token block, and time-billed
// GPT-Live keys, which have no token usage to search beside, price no search:
// a fee there would be a search price no usage can ever be charged.
func TestWebSearchFeeOwnership(t *testing.T) {
	fee := big.NewRat(1, 100)
	for _, tc := range []struct {
		model string
		tier  ServiceTier
		want  *big.Rat
	}{
		{"claude-opus-5-5", TierStandard, fee},
		{"claude-opus-4-8", TierStandard, fee},
		{"claude-haiku-4-5", TierStandard, fee},
		{"gpt-5.4", TierStandard, fee},
		{"gpt-5.4", TierPriority, fee},
		{"gpt-5.5", TierFlex, fee},
		{"gpt-6.2-sol", TierStandard, fee},
		{"gpt-4o", TierStandard, fee},
		{"gpt-4o-mini", TierStandard, nil},
		{"gpt-4.1-mini-2025-04-14", TierStandard, nil},
		{"gpt-live-1", TierStandard, nil},
		{"gpt-live-1.1", TierStandard, nil},
		{"azure/gpt-5.4", TierStandard, nil},
		{"vertex_ai/claude-sonnet-4-5", TierStandard, nil},
		{"fireworks_ai/accounts/fireworks/models/deepseek-v4-flash", TierStandard, nil},
	} {
		r, ok := RatesFor(tc.model, tc.tier)
		if !ok {
			t.Errorf("%s at %s no longer resolves", tc.model, tc.tier)
			continue
		}
		if (r.WebSearch == nil) != (tc.want == nil) || (r.WebSearch != nil && r.WebSearch.Cmp(tc.want) != 0) {
			t.Errorf("%s at %s: WebSearch = %v, want %v", tc.model, tc.tier, r.WebSearch, tc.want)
		}
	}
	if got, ok := Cost("gpt-5.4", OpenAIUsage{InputTokens: 1000, OutputTokens: 100, WebSearchRequests: 2}); !ok || got != 400+2000 {
		t.Errorf("Cost(gpt-5.4, 2 searches) = %d, %v; want 2400, true", got, ok)
	}
	if _, ok := Cost("gpt-4o-mini", OpenAIUsage{InputTokens: 1000, WebSearchRequests: 1}); ok {
		t.Error("searches priced on gpt-4o-mini, whose search content bills as a fixed block")
	}
	if _, ok := Cost("gpt-4o-mini", OpenAIUsage{InputTokens: 1000}); !ok {
		t.Error("gpt-4o-mini's search-free usage failed to price")
	}
}

// TestWebSearchPreview encodes the web_search_preview tool's pricing. On a
// model confirmed as a reasoning model, a preview search costs exactly what a
// standard web_search search does — the same $0.01 fee on top of the same
// tokens, unscaled by service tier — as OpenAI lists it. On any other model,
// non-reasoning gpt-4.1 among them, usage reporting preview searches fails to
// price rather than billing the standard fee or the $25 non-reasoning one.
// A call that declared the preview tool but ran no search prices its tokens
// on every model: a declaration alone is never charged.
func TestWebSearchPreview(t *testing.T) {
	for _, model := range []string{"gpt-5.5", "gpt-5.4", "o3", "gpt-5.4-2026-03-05", "gpt-6.1-terra"} {
		for _, tier := range []ServiceTier{TierStandard, TierPriority, TierFlex} {
			if _, ok := RatesFor(model, tier); !ok {
				continue
			}
			u := OpenAIUsage{InputTokens: 1000, CachedInputTokens: 200, OutputTokens: 100, ServiceTier: tier, WebSearchRequests: 2}
			standard, ok1 := Cost(model, u)
			u.WebSearchPreview = true
			preview, ok2 := Cost(model, u)
			if !ok1 || !ok2 || preview != standard {
				t.Errorf("%s at %s: preview = %d, %v; want the standard search's %d, %v", model, tier, preview, ok2, standard, ok1)
			}
			u.WebSearchRequests = 0
			tokens, _ := Cost(model, OpenAIUsage{InputTokens: 1000, CachedInputTokens: 200, OutputTokens: 100, ServiceTier: tier})
			if zero, ok := Cost(model, u); !ok || zero != tokens {
				t.Errorf("%s at %s: a preview declaration with no search = %d, %v; want the tokens' %d", model, tier, zero, ok, tokens)
			}
		}
	}
	for _, model := range []string{"gpt-4.1", "gpt-4o", "gpt-4o-mini", "gpt-5-chat-latest", "azure/gpt-5.4"} {
		if got, ok := Cost(model, OpenAIUsage{InputTokens: 1000, WebSearchRequests: 1, WebSearchPreview: true}); ok {
			t.Errorf("%s: preview search priced %d; want unpriced", model, got)
		}
		if _, ok := RatesFor(model, TierStandard); ok {
			if _, ok := Cost(model, OpenAIUsage{InputTokens: 1000, WebSearchPreview: true}); !ok {
				t.Errorf("%s: a preview declaration that ran no search failed to price", model)
			}
		}
	}
}

// TestPreviewSearchKeys pins the reviewed list against the snapshot: every
// key it names is an OpenAI-direct key the snapshot prices, carries a
// preview fee equal to its standard search fee at every service tier, and is
// a model LiteLLM also marks as reasoning — a cross-check, never the
// criterion. No other key carries a preview fee.
func TestPreviewSearchKeys(t *testing.T) {
	for key := range previewSearchKeys {
		tiers, ok := table()[key]
		if !ok || tiers[TierStandard].litellmProvider != "openai" {
			t.Errorf("%s: not an OpenAI-direct key in the snapshot", key)
			continue
		}
		for tier, r := range tiers {
			if r.WebSearchPreview == nil || r.WebSearch == nil || r.WebSearchPreview.Cmp(r.WebSearch) != 0 {
				t.Errorf("%s at %s: preview fee %v, standard fee %v; want equal and set", key, tier, r.WebSearchPreview, r.WebSearch)
			}
		}
	}
	for key, tiers := range table() {
		if tiers[TierStandard].WebSearchPreview != nil && !previewSearchKeys[key] {
			t.Errorf("%s carries a preview fee but is not in previewSearchKeys", key)
		}
	}
	var spec map[string]struct {
		SupportsReasoning bool `json:"supports_reasoning"`
	}
	if err := json.Unmarshal(litellmJSON, &spec); err != nil {
		t.Fatal(err)
	}
	for key := range previewSearchKeys {
		if !spec[key].SupportsReasoning {
			t.Errorf("%s: LiteLLM does not mark it supports_reasoning; recheck the model page", key)
		}
	}
}

// TestNegativeWebSearchesPanic encodes that a negative search count is an
// impossible response and a caller bug, like a negative token count.
func TestNegativeWebSearchesPanic(t *testing.T) {
	for _, u := range []Usage{ClaudeUsage{WebSearchRequests: -1}, OpenAIUsage{WebSearchRequests: -1}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%+v did not panic", u)
				}
			}()
			Cost("claude-opus-4-8", u)
		}()
	}
}

// TestWebSearchOverride encodes that a consumer override can restate the
// search fee with the rest of a model's rates, that RatesFor returns a copy
// of it, and that New rejects a non-positive fee as it does any other
// garbage rate.
func TestWebSearchOverride(t *testing.T) {
	tbl := New(Config{Overrides: map[string]*Rates{"acme": {
		Base:      TierRates{Input: MustParseRat("1e-6"), Output: MustParseRat("2e-6")},
		WebSearch: MustParseRat("0.025"),
	}}})
	if got, ok := tbl.Cost("acme", OpenAIUsage{WebSearchRequests: 2}); !ok || got != 5000 {
		t.Errorf("override Cost = %d, %v; want 5000, true", got, ok)
	}
	r, _ := tbl.RatesFor("acme", TierStandard)
	r.WebSearch.SetInt64(999)
	if got, _ := tbl.Cost("acme", OpenAIUsage{WebSearchRequests: 2}); got != 5000 {
		t.Errorf("mutating RatesFor's fee changed Cost to %d", got)
	}
	defer func() {
		if recover() == nil {
			t.Error("New accepted a zero web search fee")
		}
	}()
	New(Config{Overrides: map[string]*Rates{"acme": {
		Base:      TierRates{Input: MustParseRat("1e-6"), Output: MustParseRat("2e-6")},
		WebSearch: new(big.Rat),
	}}})
}

// TestWebSearchPreviewOverride: an override restates a key's rates wholesale,
// so it prices preview searches only when it sets WebSearchPreview — a
// consumer restating a key never silently inherits or invents the preview
// fee — and New rejects a non-positive one.
func TestWebSearchPreviewOverride(t *testing.T) {
	base := TierRates{Input: MustParseRat("1e-6"), Output: MustParseRat("2e-6")}
	u := OpenAIUsage{InputTokens: 1_000_000, WebSearchRequests: 2, WebSearchPreview: true}
	if _, ok := New(Config{Overrides: map[string]*Rates{"gpt-5.5": {Base: base, WebSearch: MustParseRat("0.01")}}}).Cost("gpt-5.5", u); ok {
		t.Error("an override without a preview fee priced preview searches")
	}
	tbl := New(Config{Overrides: map[string]*Rates{"gpt-5.5": {Base: base, WebSearch: MustParseRat("0.01"), WebSearchPreview: MustParseRat("0.01")}}})
	if got, ok := tbl.Cost("gpt-5.5", u); !ok || got != 100_000+2_000 {
		t.Errorf("override with a preview fee = %d, %v; want 102000, true", got, ok)
	}
	defer func() {
		if recover() == nil {
			t.Error("New accepted a zero preview fee")
		}
	}()
	New(Config{Overrides: map[string]*Rates{"gpt-5.5": {Base: base, WebSearchPreview: new(big.Rat)}}})
}
