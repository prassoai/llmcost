package listprice

import (
	"math"
	"math/big"
	"regexp"
	"slices"
	"testing"

	"github.com/prassoai/llmcost"
)

// TestMarkup pins the list-price arithmetic: cost plus 5%, rounded up to a
// whole nls, so any non-zero cost carries a non-zero markup and anyone holding
// a recorded cost re-derives exactly the recorded price.
func TestMarkup(t *testing.T) {
	for cost, want := range map[llmcost.Nls]llmcost.Nls{0: 0, 1: 2, 20: 21, 100: 105, 101: 107, 1_000_000: 1_050_000} {
		if got := Markup(cost); got != want {
			t.Errorf("Markup(%d) = %d, want %d", cost, got, want)
		}
	}
}

// TestMarkupIsExactUpToOverflow requires Markup to be the exact ceiling of
// cost×(1+MarkupBasisPoints/10⁴) for every cost whose price fits an int64 —
// including costs where cost×MarkupBasisPoints alone would overflow — and to
// panic rather than wrap for a negative cost or one whose price does not fit.
func TestMarkupIsExactUpToOverflow(t *testing.T) {
	exact := func(cost llmcost.Nls) *big.Int {
		n := new(big.Int).Mul(big.NewInt(int64(cost)), big.NewInt(10_000+MarkupBasisPoints))
		n.Add(n, big.NewInt(9_999))
		return n.Div(n, big.NewInt(10_000))
	}
	// The largest cost whose price fits: floor(MaxInt64×10⁴/(10⁴+bps)).
	limit := new(big.Int).Div(new(big.Int).Mul(big.NewInt(math.MaxInt64), big.NewInt(10_000)), big.NewInt(10_000+MarkupBasisPoints))
	if exact(llmcost.Nls(limit.Int64())).Cmp(big.NewInt(math.MaxInt64)) > 0 {
		limit.Sub(limit, big.NewInt(1))
	}
	top := llmcost.Nls(limit.Int64())
	for _, cost := range []llmcost.Nls{0, 1, 9_999, 10_000, 10_001, 19, 21, math.MaxInt64 / MarkupBasisPoints, math.MaxInt64/MarkupBasisPoints + 1, top - 10_001, top - 1, top} {
		if got, want := big.NewInt(int64(Markup(cost))), exact(cost); got.Cmp(want) != 0 {
			t.Errorf("Markup(%d) = %s, want %s", cost, got, want)
		}
	}
	for _, cost := range []llmcost.Nls{-1, top + 1, math.MaxInt64} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("Markup(%d) did not panic", cost)
				}
			}()
			Markup(cost)
		}()
	}
}

// TestOf requires a call's list price to be its llmcost cost marked up: the
// cost is exactly what llmcost charges for the same usage, so the price book
// adds a markup and nothing else.
func TestOf(t *testing.T) {
	for _, tc := range []struct {
		model string
		usage llmcost.Usage
	}{
		{"claude-opus-5", llmcost.ClaudeUsage{InputTokens: 12_345, CacheReadInputTokens: 50_000, CacheCreationInputTokens: 4_000, CacheCreation1hInputTokens: 1_000, OutputTokens: 2_000, InferenceGeo: "us"}},
		{"claude-opus-5", llmcost.ClaudeUsage{InputTokens: 10, OutputTokens: 10, Speed: "fast"}},
		{"gpt-5.5", llmcost.OpenAIUsage{InputTokens: 300_000, CachedInputTokens: 100_000, OutputTokens: 9_000}},
		{"gpt-5.5", llmcost.OpenAIUsage{InputTokens: 1_000, OutputTokens: 1_000, ServiceTier: llmcost.TierFlex}},
		{"claude-haiku-5-5", llmcost.ClaudeUsage{InputTokens: 1}},
	} {
		want, ok := llmcost.Cost(tc.model, tc.usage)
		if !ok {
			t.Fatalf("llmcost.Cost(%s, %+v) unpriced; the fixture must price", tc.model, tc.usage)
		}
		got, ok := Of(tc.model, tc.usage)
		if !ok || got != (Price{Cost: want, Price: Markup(want), Source: SourceLLMCost}) {
			t.Errorf("Of(%s, %+v) = %+v, %v; want cost %d marked up from llmcost", tc.model, tc.usage, got, ok, want)
		}
	}
}

// TestOfDegradesResponseOnlyDimensions requires a call that already happened
// to be priced, never recorded as free, when its response reports a geo the
// model has no rate for: it prices at the base rate and says so.
func TestOfDegradesResponseOnlyDimensions(t *testing.T) {
	u := llmcost.ClaudeUsage{InputTokens: 1_000, OutputTokens: 1_000, InferenceGeo: "us"}
	if _, ok := llmcost.Cost("claude-sonnet-4-5", u); ok {
		t.Fatal("claude-sonnet-4-5 now prices geo us; pick a model without a geo rate")
	}
	base := u
	base.InferenceGeo = ""
	want, _ := llmcost.Cost("claude-sonnet-4-5", base)
	if got, ok := Of("claude-sonnet-4-5", u); !ok || got != (Price{Cost: want, Price: Markup(want), Source: SourceDegraded}) || got.Price <= 0 {
		t.Errorf("Of = %+v, %v; want the base-rate cost %d, degraded", got, ok, want)
	}
}

// TestOfRefuses requires the modes a request states up front — the model,
// the service tier, fast mode — to fail rather than degrade: those are known
// before the call, so Priceable refuses them and a silent fallback would
// underbill by up to the fast multiplier.
func TestOfRefuses(t *testing.T) {
	for _, tc := range []struct {
		model string
		usage llmcost.Usage
	}{
		{"no-such-model", llmcost.ClaudeUsage{InputTokens: 1}},
		{"claude-opus-4-6", llmcost.ClaudeUsage{InputTokens: 1, Speed: "fast", InferenceGeo: "us"}},
		{"gpt-5.3-codex", llmcost.OpenAIUsage{InputTokens: 1, ServiceTier: llmcost.TierFlex}},
	} {
		if got, ok := Of(tc.model, tc.usage); ok {
			t.Errorf("Of(%s, %+v) = %+v, want unpriced", tc.model, tc.usage, got)
		}
	}
}

// TestPriceable pins the pre-flight answer for each request mode.
func TestPriceable(t *testing.T) {
	for _, tc := range []struct {
		model string
		tier  llmcost.ServiceTier
		speed string
		want  bool
	}{
		{"claude-opus-5", llmcost.TierStandard, "", true},
		{"claude-opus-5", llmcost.TierStandard, "fast", true},
		{"claude-opus-4-6", llmcost.TierStandard, "fast", false},
		// Anthropic removed fast mode for opus-4-8 on 2026-11-30: a caller
		// must learn that before the call, not by an underbill after it.
		{"claude-opus-4-8", llmcost.TierStandard, "fast", false},
		{"claude-opus-4-8", llmcost.TierStandard, "", true},
		{"claude-opus-5", llmcost.TierStandard, "turbo", false},
		{"gpt-5.5", llmcost.TierPriority, "", true},
		{"gpt-5.3-codex", llmcost.TierFlex, "", false},
		{"no-such-model", llmcost.TierStandard, "", false},
	} {
		if got := Priceable(tc.model, tc.tier, tc.speed); got != tc.want {
			t.Errorf("Priceable(%s, %s, %q) = %v, want %v", tc.model, tc.tier, tc.speed, got, tc.want)
		}
	}
}

// TestPublishedPriceable requires every published model whose key its own
// provider bills, or an override restates, to price at the standard tier under
// its published id, so an alias always reaches its key. A key the vendored
// data stopped pricing is a removal, which the daily sync hands to a human
// (cmd/pricediff), so it is not a failure here.
func TestPublishedPriceable(t *testing.T) {
	for _, m := range published {
		if billed(m, overrides) && !Priceable(m.id, llmcost.TierStandard, "") {
			t.Errorf("published model %q does not price from %s key %q", m.id, m.provider, m.key)
		}
	}
}

// TestCurrentVersion pins the identifier format: the module version and the
// first eight hex digits of the vendored LiteLLM commit.
func TestCurrentVersion(t *testing.T) {
	v := CurrentVersion()
	if v.LiteLLMCommit != llmcost.LiteLLMCommit() || v.Module != "(devel)" {
		t.Errorf("CurrentVersion() = %+v, want this module unreleased at the vendored commit", v)
	}
	if !regexp.MustCompile(`^\(devel\)\+litellm\.[0-9a-f]{8}$`).MatchString(v.String()) {
		t.Errorf("String() = %q", v.String())
	}
}

// TestCuration exercises aliases and overrides through a fixture book: an
// alias prices as its key, an override's rates price and are attributed to
// it, and usage the override cannot price exactly degrades.
func TestCuration(t *testing.T) {
	b := newBook(
		[]model{{"acme-1", "acme-key-1", llmcost.ProviderAnthropic}},
		map[string]override{"acme-key-1": {llmcost.ProviderAnthropic, llmcost.Rates{Base: llmcost.TierRates{
			Input: llmcost.MustParseRat("1e-6"), Output: llmcost.MustParseRat("2e-6"), CacheCreation: llmcost.MustParseRat("1.25e-6"),
		}}}},
	)
	if got, ok := b.of("acme-1", llmcost.ClaudeUsage{InputTokens: 1_000_000}); !ok || got != (Price{Cost: 100_000, Price: 105_000, Source: SourceOverride}) {
		t.Errorf("of(alias) = %+v, %v; want the override's $1/MTok, marked up", got, ok)
	}
	if got, ok := b.of("acme-1", llmcost.ClaudeUsage{CacheCreationInputTokens: 1_000_000, CacheCreation1hInputTokens: 1_000_000}); !ok || got != (Price{Cost: 125_000, Price: 131_250, Source: SourceDegraded}) {
		t.Errorf("of(1h writes, no 1h rate) = %+v, %v; want the 5m rate, degraded", got, ok)
	}
	if rows := b.rates(); len(rows) == 0 || rows[0].Model != "acme-1" || !rows[0].Published || rows[0].PricedBy != llmcost.ProviderAnthropic {
		t.Fatalf("first rate = %+v, want the published alias", rows)
	}
	costs := b.costs()
	if len(costs) == 0 || costs[0].Model != "acme-1" || costs[0].Key != "acme-key-1" || costs[0].Source != SourceOverride {
		t.Fatalf("first cost = %+v, want the published alias priced from its override", costs)
	}
	for _, c := range costs {
		if c.Key == "acme-key-1" && c.Model != "acme-1" {
			t.Errorf("override key listed again unpublished: %+v", c)
		}
	}
}

// TestNewBookRejectsDuplicates requires a curation that publishes one id
// twice to fail at init.
func TestNewBookRejectsDuplicates(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("newBook accepted a duplicate id")
		}
	}()
	newBook([]model{{"gpt-5.5", "gpt-5.5", llmcost.ProviderOpenAI}, {"gpt-5.5", "gpt-5.5", llmcost.ProviderOpenAI}}, nil)
}

// TestNewBookRejectsChatSearchCuration requires curating an OpenAI Chat
// Completions search model to fail at init: the book refuses every one, so
// publishing or overriding one would price a model the gateway refuses.
func TestNewBookRejectsChatSearchCuration(t *testing.T) {
	rates := llmcost.Rates{Base: llmcost.TierRates{Input: llmcost.MustParseRat("1e-6"), Output: llmcost.MustParseRat("2e-6")}}
	for name, build := range map[string]func(){
		"published": func() {
			newBook([]model{{"gpt-5-search-api", "gpt-5-search-api", llmcost.ProviderOpenAI}}, nil)
		},
		"aliased": func() {
			newBook([]model{{"acme-search", "gpt-5-search-api", llmcost.ProviderOpenAI}}, nil)
		},
		"overridden": func() {
			newBook(nil, map[string]override{"acme-search-api": {llmcost.ProviderOpenAI, rates}})
		},
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Error("newBook accepted a Chat Completions search model")
				}
			}()
			build()
		})
	}
}

// TestChatSearchExclusionIsOpenAIOnly requires a non-OpenAI key that happens
// to match ChatSearchModel's spelling to stay in the book: only OpenAI's
// search models are refused, so excluding another provider's would hide a
// model Of still prices.
func TestChatSearchExclusionIsOpenAIOnly(t *testing.T) {
	b := newBook(nil, map[string]override{"acme-search-api": {llmcost.ProviderAnthropic, llmcost.Rates{Base: llmcost.TierRates{
		Input: llmcost.MustParseRat("1e-6"), Output: llmcost.MustParseRat("2e-6"),
	}}}})
	if _, ok := b.of("acme-search-api", llmcost.ClaudeUsage{InputTokens: 1_000}); !ok {
		t.Fatal("of(acme-search-api) unpriced")
	}
	if !slices.ContainsFunc(b.rates(), func(r Rate) bool { return r.Model == "acme-search-api" }) {
		t.Error("book leaves out an Anthropic key spelled like a search model")
	}
}

func TestOpus56Withheld(t *testing.T) {
	models := []string{
		"claude-opus-5-6",
		"anthropic.claude-opus-5-6",
		"global.anthropic.claude-opus-5-6",
		"us.anthropic.claude-opus-5-6",
		"bedrock/claude-opus-latest",
	}
	for _, model := range models {
		for _, speed := range []string{"", "fast"} {
			if Priceable(model, llmcost.TierStandard, speed) {
				t.Errorf("%s has a price at speed %q", model, speed)
			}
		}
		if _, ok := Of(model, llmcost.ClaudeUsage{InputTokens: 1}); ok {
			t.Errorf("%s usage was priced", model)
		}
	}
	for _, r := range Book() {
		if slices.Contains(models, r.Model) {
			t.Fatal("Opus 5.6 appears in the price book")
		}
	}
	if !Priceable("claude-sonnet-5-6", llmcost.TierStandard, "") {
		t.Error("Sonnet 5.6 lost its standard price")
	}
}
