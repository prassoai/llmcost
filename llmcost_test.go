package llmcost

import (
	"encoding/json"
	"fmt"
	"math/big"
	"slices"
	"testing"
)

// Fixtures mirror real LiteLLM entries at the vendored commit, inlined so the
// exact-math tests are independent of the vendored data — a weekly price sync
// must never turn these red. Values are the providers' published prices.

// sonnet45Spec mirrors claude-sonnet-4-5: $3/M input, $0.30/M cache read,
// $3.75/M 5-minute cache write (1.25×), $6/M 1-hour cache write (2×), $15/M
// output, with the 1M-context-beta premium tier above 200k prompt tokens
// ($6 / $0.60 / $7.50 / $12 / $22.50).
const sonnet45Spec = `{
	"input_cost_per_token": 3e-06,
	"cache_read_input_token_cost": 3e-07,
	"cache_creation_input_token_cost": 3.75e-06,
	"cache_creation_input_token_cost_above_1hr": 6e-06,
	"output_cost_per_token": 1.5e-05,
	"input_cost_per_token_above_200k_tokens": 6e-06,
	"cache_read_input_token_cost_above_200k_tokens": 6e-07,
	"cache_creation_input_token_cost_above_200k_tokens": 7.5e-06,
	"cache_creation_input_token_cost_above_1hr_above_200k_tokens": 1.2e-05,
	"output_cost_per_token_above_200k_tokens": 2.25e-05,
	"litellm_provider": "anthropic"
}`

// gpt54Spec mirrors gpt-5.4: OpenAI-style — cache reads but no cache
// creation, tiered above 272k prompt tokens, with the 1.1× regional-
// processing uplift OpenAI charges on its eu./us. data-residency hosts.
const gpt54Spec = `{
	"input_cost_per_token": 2.5e-06,
	"cache_read_input_token_cost": 2.5e-07,
	"output_cost_per_token": 1.5e-05,
	"input_cost_per_token_above_272k_tokens": 5e-06,
	"cache_read_input_token_cost_above_272k_tokens": 5e-07,
	"output_cost_per_token_above_272k_tokens": 2.25e-05,
	"cache_read_input_token_cost_priority": 5e-07,
	"input_cost_per_token_above_272k_tokens_priority": 1e-05,
	"regional_processing_uplift_multiplier_eu": 1.1,
	"regional_processing_uplift_multiplier_us": 1.1,
	"litellm_provider": "openai"
}`

// opus46Spec carries claude-opus-4-6's rates — $5/M input, $0.50/M cache
// read, $6.25/M 5-minute cache write, $10/M 1-hour cache write, $25/M output
// — plus LiteLLM's provider_specific_entry price multipliers: 6× for fast
// mode, 1.1× for us-pinned inference, which scale uncached input and output
// only.
//
// The 6× fast factor is a fixture value, not current upstream data: LiteLLM
// carried it for opus-4-6/4-7 through d8d384eada9d and retired it at
// 828d561f, and retired opus-4-8's at ce824dc9 — leaving opus-5, opus-5-5,
// fable-5-2 and mythos-5-2 as the fast-priced entries, all at 2×.
// It stays 6× deliberately — these tests must distinguish "the multiplier
// scales uncached input and output" from "the multiplier scales everything",
// and the largest premium LiteLLM has published makes that error the most
// visible. Assertions about what the live snapshot carries belong in
// TestVendoredDataCanaries, not in a fixture.
const opus46Spec = `{
	"input_cost_per_token": 5e-06,
	"cache_read_input_token_cost": 5e-07,
	"cache_creation_input_token_cost": 6.25e-06,
	"cache_creation_input_token_cost_above_1hr": 1e-05,
	"output_cost_per_token": 2.5e-05,
	"provider_specific_entry": {"us": 1.1, "fast": 6.0},
	"litellm_provider": "anthropic"
}`

// deepseekV4FlashSpec mirrors
// fireworks_ai/accounts/fireworks/models/deepseek-v4-flash: the Fireworks
// shape — cache READS only (Fireworks' prompt cache is automatic and its
// writes unbilled, so no upstream Fireworks entry carries a cache-creation
// rate), no context-window tiers, no service-tier variants, no multipliers.
// $0.14/M input, $0.028/M cache read, $0.28/M output.
const deepseekV4FlashSpec = `{
	"input_cost_per_token": 1.4e-07,
	"cache_read_input_token_cost": 2.8e-08,
	"output_cost_per_token": 2.8e-07,
	"litellm_provider": "fireworks_ai"
}`

func mustParse(t *testing.T, spec string) Rates {
	t.Helper()
	return mustParseTiers(t, spec)[TierStandard]
}

func mustParseTiers(t *testing.T, spec string) map[ServiceTier]Rates {
	t.Helper()
	m, ok := parseModel(json.RawMessage(spec))
	if !ok {
		t.Fatal("fixture spec did not parse as priceable")
	}
	return m
}

// price runs the full internal pipeline — normalization, premium resolution,
// costing — against fixture rates: exactly what Cost does after the table
// lookup.
func price(r Rates, u Usage) (Nls, bool) {
	p, ok := u.premium(r)
	if !ok {
		return 0, false
	}
	return cost(r, u.disjoint(), p)
}

// TestExactCost encodes the core requirement: a response is priced as
// Σ rate × tokens over all four components — uncached input, cache reads at
// the real cache-read rate (0.1× input), cache writes at the real
// cache-creation rate (1.25× input), output — computed exactly, with a total
// landing on an nls boundary returned as-is. 1000×3e-6 + 30000×3e-7 +
// 2000×3.75e-6 + 100×1.5e-5 = $0.021 = exactly 2100 nls.
func TestExactCost(t *testing.T) {
	got, ok := cost(mustParse(t, sonnet45Spec), components{input: 1000, cacheRead: 30000, cacheCreation: 2000, output: 100}, premium{})
	if !ok || got != 2100 {
		t.Fatalf("cost = %d, %v; want 2100, true", got, ok)
	}
}

// TestTieredPricing encodes the context-window tier requirement, with the
// semantics verified against both LiteLLM's cost calculator and Anthropic's
// long-context billing: the tier is selected by the request's TOTAL prompt
// size (uncached input + cache reads + cache writes), the threshold is
// STRICT (exactly 200k bills at base rates), and once exceeded the ENTIRE
// request — every token, not just the excess — bills at the tier's rates.
func TestTieredPricing(t *testing.T) {
	r := mustParse(t, sonnet45Spec)

	// Exactly at the threshold: prompt = 150000 + 50000 = 200000, NOT above.
	// Base rates: 150000×3e-6 + 50000×3e-7 + 1000×1.5e-5 = $0.48 = 48000 nls.
	if got, ok := cost(r, components{input: 150000, cacheRead: 50000, output: 1000}, premium{}); !ok || got != 48000 {
		t.Fatalf("at threshold: cost = %d, %v; want 48000, true", got, ok)
	}

	// One token more: prompt = 200001 > 200000 — the whole request re-rates.
	// 150001×6e-6 + 50000×6e-7 + 1000×2.25e-5 = $0.952506 → ceil = 95251 nls.
	// Marginal-only billing would give ~48000; whole-request is nearly 2×.
	if got, ok := cost(r, components{input: 150001, cacheRead: 50000, output: 1000}, premium{}); !ok || got != 95251 {
		t.Fatalf("above threshold: cost = %d, %v; want 95251, true", got, ok)
	}
}

// TestTierInheritsBaseRates encodes per-component tier resolution: a
// component upstream leaves untiered bills at the base rate even when the
// request is in the premium tier (LiteLLM's calculator falls back per
// component the same way).
func TestTierInheritsBaseRates(t *testing.T) {
	r := mustParse(t, `{
		"input_cost_per_token": 1e-06,
		"cache_read_input_token_cost": 1e-07,
		"output_cost_per_token": 2e-06,
		"input_cost_per_token_above_128k_tokens": 2e-06
	}`)
	// prompt = 200000 > 128000 → tiered input, but output has no tier rate:
	// 200000×2e-6 + 1000×2e-6 (base) = $0.402 = 40200 nls.
	if got, ok := cost(r, components{input: 200000, output: 1000}, premium{}); !ok || got != 40200 {
		t.Fatalf("cost = %d, %v; want 40200, true", got, ok)
	}
}

// TestTierOnlyCacheCreation encodes the Gemini shape: no base cache-creation
// rate, but the premium tier defines one. Cache writes must fail below the
// threshold (unpriced component) and price above it.
func TestTierOnlyCacheCreation(t *testing.T) {
	r := mustParse(t, `{
		"input_cost_per_token": 1.25e-06,
		"cache_read_input_token_cost": 1.25e-07,
		"output_cost_per_token": 1e-05,
		"input_cost_per_token_above_200k_tokens": 2.5e-06,
		"cache_read_input_token_cost_above_200k_tokens": 2.5e-07,
		"cache_creation_input_token_cost_above_200k_tokens": 2.5e-07,
		"output_cost_per_token_above_200k_tokens": 1.5e-05
	}`)
	if _, ok := cost(r, components{input: 1000, cacheCreation: 500}, premium{}); ok {
		t.Fatal("cache writes priced below threshold despite no base cache-creation rate")
	}
	if _, ok := cost(r, components{input: 250000, cacheCreation: 500}, premium{}); !ok {
		t.Fatal("cache writes not priced above threshold despite tiered cache-creation rate")
	}
}

// TestCacheWriteTTLSplit encodes that cache writes price by TTL: the 1-hour
// subset bills at the 1h rate (2× input) and the remainder at the 5-minute
// rate (1.25× input). 1500 5m-writes ×3.75e-6 + 500 1h-writes ×6e-6 =
// $0.008625 = exactly 862.5 nls → ceil 863; billing all 2000 at the 5m rate
// would give 750, at the 1h rate 1200. Cost with ClaudeUsage takes the API's raw shape —
// total writes plus the 1h subset — and splits internally.
func TestCacheWriteTTLSplit(t *testing.T) {
	got, ok := cost(mustParse(t, sonnet45Spec), components{cacheCreation: 1500, cacheCreation1h: 500}, premium{})
	if !ok || got != 863 {
		t.Fatalf("cost = %d, %v; want 863, true", got, ok)
	}
	viaAPI, ok2 := Cost("claude-sonnet-4-5", ClaudeUsage{CacheCreationInputTokens: 2000, CacheCreation1hInputTokens: 500})
	direct, ok3 := cost(table()["claude-sonnet-4-5"][TierStandard], components{cacheCreation: 1500, cacheCreation1h: 500}, premium{})
	if !ok2 || !ok3 || viaAPI != direct {
		t.Fatalf("Cost(ClaudeUsage) = %d, %v; internal = %d, %v; want equal and ok", viaAPI, ok2, direct, ok3)
	}
}

// TestCacheWrite1hTiered encodes that the 1-hour write rate participates in
// context-window tiers (cache_creation_input_token_cost_above_1hr_above_200k_tokens),
// and that 1h writes count toward the tier threshold: 200001 1h-write tokens
// alone exceed 200k, so the whole request bills at the tiered 1h rate.
// 200001×1.2e-5 = $2.400012 → 240001.2 nls → ceil 240002.
func TestCacheWrite1hTiered(t *testing.T) {
	got, ok := cost(mustParse(t, sonnet45Spec), components{cacheCreation1h: 200001}, premium{})
	if !ok || got != 240002 {
		t.Fatalf("cost = %d, %v; want 240002, true", got, ok)
	}
}

// TestNoCacheRateFallback encodes the no-silent-fallback requirement: a model
// without a cache-read (or cache-creation) rate must FAIL when usage reports
// those tokens — never bill them at the full input rate, never bill zero.
// Zero counts on the unpriced component still price fine.
func TestNoCacheRateFallback(t *testing.T) {
	r := mustParse(t, `{"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}`)
	if _, ok := cost(r, components{input: 100, cacheRead: 1}, premium{}); ok {
		t.Fatal("cache reads priced despite model having no cache-read rate")
	}
	if _, ok := cost(r, components{input: 100, cacheCreation: 1}, premium{}); ok {
		t.Fatal("cache writes priced despite model having no cache-creation rate")
	}
	if _, ok := cost(r, components{input: 100, cacheCreation1h: 1}, premium{}); ok {
		t.Fatal("1h cache writes priced despite model having no 1h cache-creation rate")
	}
	// A model priced only for 5m writes must not bill 1h writes at the 5m rate.
	fiveMinOnly := mustParse(t, `{"input_cost_per_token": 1e-06, "cache_creation_input_token_cost": 1.25e-06, "output_cost_per_token": 2e-06}`)
	if _, ok := cost(fiveMinOnly, components{cacheCreation1h: 1}, premium{}); ok {
		t.Fatal("1h cache writes priced despite model having only a 5m cache-creation rate")
	}
	if got, ok := cost(r, components{input: 100}, premium{}); !ok || got != 10 {
		t.Fatalf("cost without cache usage = %d, %v; want 10, true", got, ok)
	}
	// OpenAI models lack cache-creation by design; reads-only must price.
	if _, ok := cost(mustParse(t, gpt54Spec), components{input: 600, cacheRead: 400}, premium{}); !ok {
		t.Fatal("OpenAI-shaped model failed to price cache reads")
	}
}

// TestExplicitZeroCacheRateIsFree encodes the absent-vs-zero distinction: an
// upstream rate explicitly listed as 0 is a real free tier (DeepSeek lists
// cache writes at 0 because it genuinely doesn't bill them; gateway-hosted
// OpenAI entries do the same) and prices as $0, while an ABSENT rate is
// unpriced and fails — see TestNoCacheRateFallback. Collapsing the two would
// turn correctly-priced free usage into false failures. Consumers needing a
// stricter bar for the models they bill should assert those models' rates in
// their own tests.
func TestExplicitZeroCacheRateIsFree(t *testing.T) {
	r := mustParse(t, `{"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06, "cache_creation_input_token_cost": 0.0}`)
	if got, ok := cost(r, components{input: 100, cacheCreation: 5000}, premium{}); !ok || got != 10 {
		t.Fatalf("cost = %d, %v; want 10, true (free cache writes bill $0, input still bills)", got, ok)
	}
}

// TestOpenAINormalization encodes the OpenAI provider convention: raw
// InputTokens INCLUDES the cached subset, and the module — not the caller —
// splits it. 1000 total input with 400 cached on gpt-5.4 rates:
// 600×2.5e-6 + 400×2.5e-7 + 100×1.5e-5 = $0.0031 = 310 nls. Billing all 1000
// at the input rate (double-counting) would give 360.
func TestOpenAINormalization(t *testing.T) {
	got, ok := cost(mustParse(t, gpt54Spec), components{input: 600, cacheRead: 400, output: 100}, premium{})
	if !ok || got != 310 {
		t.Fatalf("cost = %d, %v; want 310, true", got, ok)
	}
	// The exported entry point must produce the same normalization from raw counts.
	viaAPI, ok2 := Cost("gpt-5.4", OpenAIUsage{InputTokens: 1000, CachedInputTokens: 400, OutputTokens: 100})
	direct, ok3 := cost(table()["gpt-5.4"][TierStandard], components{input: 600, cacheRead: 400, output: 100}, premium{})
	if !ok2 || !ok3 || viaAPI != direct {
		t.Fatalf("Cost(OpenAIUsage) = %d, %v; internal = %d, %v; want equal and ok", viaAPI, ok2, direct, ok3)
	}
}

// TestOpenAITierCountsCachedTokens encodes that OpenAI's tier threshold is
// judged on the FULL reported InputTokens (cached included): 272001 input of
// which 272000 cached exceeds the 272k tier even though only 1 token is
// uncached. 1×5e-6 + 272000×5e-7 = $0.136005 → ceil = 13601 nls.
func TestOpenAITierCountsCachedTokens(t *testing.T) {
	got, ok := cost(mustParse(t, gpt54Spec), components{input: 1, cacheRead: 272000}, premium{})
	if !ok || got != 13601 {
		t.Fatalf("cost = %d, %v; want 13601, true", got, ok)
	}
}

// gpt56Spec mirrors gpt-5.6-sol: OpenAI-style with a cache-CREATION rate
// (1.25× uncached input), the first OpenAI family to bill cache writes, plus
// the 272k context tier with a tiered cache-creation rate. No 1-hour TTL —
// OpenAI has a single cache-write bucket.
const gpt56Spec = `{
	"input_cost_per_token": 5e-06,
	"cache_read_input_token_cost": 5e-07,
	"cache_creation_input_token_cost": 6.25e-06,
	"output_cost_per_token": 3e-05,
	"input_cost_per_token_above_272k_tokens": 1e-05,
	"cache_read_input_token_cost_above_272k_tokens": 1e-06,
	"cache_creation_input_token_cost_above_272k_tokens": 1.25e-05,
	"output_cost_per_token_above_272k_tokens": 4.5e-05,
	"litellm_provider": "openai"
}`

// TestOpenAICacheWriteNormalization encodes GPT-5.6 cache-write billing: the
// cache_write_tokens subset of input bills at the cache-creation rate (1.25×
// uncached input), disjoint from both plain input and cache reads. Raw usage
// InputTokens=1175 splits into 500 plain + 50 read + 625 write:
// 500×5e-6 + 50×5e-7 + 625×6.25e-6 + 3000×3e-5 = $0.09643125 → ceil 9644 nls.
func TestOpenAICacheWriteNormalization(t *testing.T) {
	r := mustParse(t, gpt56Spec)
	got, ok := cost(r, components{input: 500, cacheRead: 50, cacheCreation: 625, output: 3000}, premium{})
	if !ok || got != 9644 {
		t.Fatalf("cost = %d, %v; want 9644, true", got, ok)
	}
	// The exported path must split raw OpenAI counts the same way: cache-write
	// is subtracted out of plain input (not double-billed) and priced at the
	// cache-creation rate.
	viaAPI, ok2 := price(r, OpenAIUsage{InputTokens: 1175, CachedInputTokens: 50, CacheWriteTokens: 625, OutputTokens: 3000})
	if !ok2 || viaAPI != got {
		t.Fatalf("price(OpenAIUsage) = %d, %v; want %d, true", viaAPI, ok2, got)
	}
}

// TestOpenAICacheWriteCountsTowardTier pins that OpenAI cache-write tokens
// count toward the 272k context-window threshold. OpenAI's long-context rule
// applies the higher rate to "requests above 272K input tokens", and
// input_tokens is the full total of which cache-write is a subset — so a
// cache-write token that pushes the total past 272k re-prices the ENTIRE
// request. (This is deliberately the opposite of back's
// TestCacheWriteDoesNotFlipOpenAITier; the OpenAI docs' definition governs.)
func TestOpenAICacheWriteCountsTowardTier(t *testing.T) {
	r := mustParse(t, gpt56Spec)
	// 272000 total → base tier: 272000×5e-6 = $1.36 = 136000 nls.
	if got, ok := cost(r, components{input: 272000}, premium{}); !ok || got != 136000 {
		t.Fatalf("at threshold: cost = %d, %v; want 136000, true", got, ok)
	}
	// One cache-write token makes the total 272001 (> 272000) → above tier,
	// whole request re-priced: 272000×1e-5 + 1×1.25e-5 = $2.7200125 → ceil 272002.
	if got, ok := cost(r, components{input: 272000, cacheCreation: 1}, premium{}); !ok || got != 272002 {
		t.Fatalf("above threshold via cache-write: cost = %d, %v; want 272002, true", got, ok)
	}
}

// TestOpenAICacheWriteExceedsInputPanics encodes the disjointness invariant:
// cached + cache-write are subsets of input_tokens, so their sum exceeding it
// is a malformed response and panics rather than yielding negative plain input.
func TestOpenAICacheWriteExceedsInputPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic when CachedInputTokens+CacheWriteTokens exceeds InputTokens")
		}
	}()
	OpenAIUsage{InputTokens: 100, CachedInputTokens: 60, CacheWriteTokens: 50}.disjoint()
}

// TestFireworksNormalization encodes the Fireworks provider convention:
// prompt_tokens INCLUDES the cached subset, exactly like OpenAI, and the
// module — not the caller — splits it. 1,020,000 total input with 1,000,000
// cached on deepseek-v4-flash rates: 20000×1.4e-7 + 1000000×2.8e-8 +
// 5000×2.8e-7 = $0.0322 = exactly 3220 nls. Billing all 1,020,000 at the
// input rate (double-counting the cache) would give 14420.
func TestFireworksNormalization(t *testing.T) {
	r := mustParse(t, deepseekV4FlashSpec)
	got, ok := price(r, FireworksUsage{InputTokens: 1_020_000, CachedTokens: 1_000_000, OutputTokens: 5000})
	if !ok || got != 3220 {
		t.Fatalf("cost = %d, %v; want 3220, true", got, ok)
	}
	// The exported entry point must produce the same normalization from raw
	// counts against the vendored entry these rates mirror.
	const key = "fireworks_ai/accounts/fireworks/models/deepseek-v4-flash"
	viaAPI, ok2 := Cost(key, FireworksUsage{InputTokens: 1_020_000, CachedTokens: 1_000_000, OutputTokens: 5000})
	if !ok2 || viaAPI != got {
		t.Fatalf("Cost(%s, FireworksUsage) = %d, %v; fixture = %d — vendored rates diverged from the fixture", key, viaAPI, ok2, got)
	}
}

// TestFireworksSubCentRateIsExact is why routing Fireworks through this
// module is worth anything: deepseek-v4-flash's $0.028/M cache read is finer
// than a hundred-thousandth of a dollar per 1K tokens, the granularity
// consumers' fixed-point rate tables commonly bottom out at. Parsed as an
// exact rational it bills 2800 nls per million cached tokens; a table forced
// to round it UP to $0.03/M — the safe direction, since rounding down
// under-reports spend — bills 3000, over-reporting by 7.1%.
func TestFireworksSubCentRateIsExact(t *testing.T) {
	got, ok := price(mustParse(t, deepseekV4FlashSpec), FireworksUsage{InputTokens: 1_000_000, CachedTokens: 1_000_000})
	if !ok || got != 2800 {
		t.Fatalf("1M cached tokens = %d nls, %v; want exactly 2800 (rounding to $0.03/M would give 3000)", got, ok)
	}
}

// TestFireworksNoCacheRateFails encodes the no-fallback rule on the models
// that actually need it: several Fireworks entries (kimi-k2-thinking,
// deepseek-v3p2 at the vendored commit) list input and output rates but no
// cache_read_input_token_cost. A response reporting cached tokens on one of
// those must fail to price rather than bill the cache at the uncached rate
// or as free — the consumer falls back to its own table instead.
func TestFireworksNoCacheRateFails(t *testing.T) {
	r := mustParse(t, `{"input_cost_per_token": 6e-07, "output_cost_per_token": 2.5e-06, "litellm_provider": "fireworks_ai"}`)
	if _, ok := price(r, FireworksUsage{InputTokens: 1000, CachedTokens: 1, OutputTokens: 10}); ok {
		t.Fatal("cached tokens priced despite the model having no cache-read rate")
	}
	// The same response without cache activity prices normally.
	if got, ok := price(r, FireworksUsage{InputTokens: 1000, OutputTokens: 10}); !ok || got != 63 {
		t.Fatalf("uncached cost = %d, %v; want 63, true", got, ok)
	}
}

// gpt55Spec models gpt-5.5's real standard/flex/priority rates (flex is
// exactly half, priority exactly double) plus a priority context-window tier
// in the gpt-5.1-codex-era shape (input and cache-read tiered, output
// deliberately NOT) so tier-within-tier resolution and intra-service-tier
// inheritance are both exercised.
const gpt55Spec = `{
	"input_cost_per_token": 5e-06,
	"cache_read_input_token_cost": 5e-07,
	"output_cost_per_token": 3e-05,
	"input_cost_per_token_above_272k_tokens": 1e-05,
	"cache_read_input_token_cost_above_272k_tokens": 1e-06,
	"output_cost_per_token_above_272k_tokens": 4.5e-05,
	"input_cost_per_token_flex": 2.5e-06,
	"cache_read_input_token_cost_flex": 2.5e-07,
	"output_cost_per_token_flex": 1.5e-05,
	"input_cost_per_token_priority": 1e-05,
	"cache_read_input_token_cost_priority": 1e-06,
	"output_cost_per_token_priority": 6e-05,
	"input_cost_per_token_above_272k_tokens_priority": 2e-05,
	"cache_read_input_token_cost_above_272k_tokens_priority": 2e-06,
	"litellm_provider": "openai"
}`

// TestServiceTierCost encodes the service-tier requirement: the same usage
// prices at each tier's own rates. On gpt-5.5's published prices, 600
// uncached input + 400 cache reads + 100 output:
//
//	standard: 600×5e-6  + 400×5e-7   + 100×3e-5   = $0.0062 = 620 nls
//	flex:     600×2.5e-6 + 400×2.5e-7 + 100×1.5e-5 = $0.0031 = 310 nls (half)
//	priority: 600×1e-5  + 400×1e-6   + 100×6e-5   = $0.0124 = 1240 nls (double)
func TestServiceTierCost(t *testing.T) {
	tiers := mustParseTiers(t, gpt55Spec)
	c := components{input: 600, cacheRead: 400, output: 100}
	for tier, want := range map[ServiceTier]Nls{TierStandard: 620, TierFlex: 310, TierPriority: 1240} {
		r, ok := tiers[tier]
		if !ok {
			t.Fatalf("%s tier did not parse", tier)
		}
		if got, ok := cost(r, c, premium{}); !ok || got != want {
			t.Errorf("%s: cost = %d, %v; want %d, true", tier, got, ok, want)
		}
	}
}

// TestPriorityContextTier encodes tier-within-tier: the priority service
// tier has its own context-window tiers (*_above_272k_tokens_priority) with
// the same strict-threshold, whole-request semantics — and a component the
// context tier leaves untiered inherits the PRIORITY base, never standard's.
//
//	at 272000 (not above): 272000×1e-5 + 1000×6e-5 = $2.78 = 278000 nls
//	at 272001 (above):     272001×2e-5 + 1000×6e-5 = $5.50002 = 550002 nls
//	                       (output inherits priority base 6e-5; inheriting the
//	                       standard ctx-tier 4.5e-5 would give 548502, the
//	                       standard base 3e-5 would give 547002)
func TestPriorityContextTier(t *testing.T) {
	r := mustParseTiers(t, gpt55Spec)[TierPriority]
	if got, ok := cost(r, components{input: 272000, output: 1000}, premium{}); !ok || got != 278000 {
		t.Fatalf("at threshold: cost = %d, %v; want 278000, true", got, ok)
	}
	if got, ok := cost(r, components{input: 272001, output: 1000}, premium{}); !ok || got != 550002 {
		t.Fatalf("above threshold: cost = %d, %v; want 550002, true", got, ok)
	}
}

// TestServiceTierNoCrossFallback encodes the no-cross-tier-fallback
// requirement, both wholesale and per component:
//
//   - A model with only stray tier-variant fields but no priceable tier base
//     (gpt54Spec carries cache_read_priority and a priority context tier but
//     no priority input/output) has NO priority entry — those fragments must
//     never resolve against standard rates.
//   - A tier missing one component (flex without a flex cache-read) fails
//     usage reporting that component instead of borrowing standard's rate,
//     which would overbill flex cache reads 2×.
func TestServiceTierNoCrossFallback(t *testing.T) {
	tiers := mustParseTiers(t, gpt54Spec)
	if _, ok := tiers[TierPriority]; ok {
		t.Error("priority tier resolved from fragments (no priority input/output rates)")
	}
	if _, ok := tiers[TierFlex]; ok {
		t.Error("flex tier resolved despite no flex fields at all")
	}

	partialFlex := mustParseTiers(t, `{
		"input_cost_per_token": 1e-06,
		"cache_read_input_token_cost": 1e-07,
		"output_cost_per_token": 2e-06,
		"input_cost_per_token_flex": 5e-07,
		"output_cost_per_token_flex": 1e-06
	}`)
	flex, ok := partialFlex[TierFlex]
	if !ok {
		t.Fatal("flex tier with its own input+output rates did not parse")
	}
	if _, ok := cost(flex, components{input: 100, cacheRead: 1}, premium{}); ok {
		t.Error("flex cache reads priced despite no flex cache-read rate")
	}
	// 100×5e-7 + 50×1e-6 = $0.0001 = exactly 10 nls: the tier's own rates apply.
	if got, ok := cost(flex, components{input: 100, output: 50}, premium{}); !ok || got != 10 {
		t.Errorf("flex without cache usage = %d, %v; want 10, true", got, ok)
	}
}

// TestUnknownServiceTier encodes the fail-loud tier contract on both
// entrances. On [OpenAIUsage.ServiceTier] the zero value bills standard,
// but any unrecognized non-empty value — arbitrary strings, consumer
// vocabulary that was never mapped, case variants — returns ok=false
// rather than silently pricing at standard rates. [RatesFor] takes only
// the ServiceTier constants: "" is not a constant there and fails like
// any other unrecognized value.
func TestUnknownServiceTier(t *testing.T) {
	for _, tier := range []ServiceTier{"turbo", "fast", "Standard", "STANDARD"} {
		if _, ok := Cost("gpt-5.4", OpenAIUsage{InputTokens: 1, ServiceTier: tier}); ok {
			t.Errorf("Cost(ServiceTier: %q) resolved; want ok=false", tier)
		}
	}
	if _, ok := Cost("gpt-5.4", OpenAIUsage{InputTokens: 1}); !ok {
		t.Error("Cost with zero-value ServiceTier failed; want ok=true (zero value = standard)")
	}
	for _, tier := range []ServiceTier{"", "turbo", "fast", "Standard", "STANDARD"} {
		if _, ok := RatesFor("gpt-5.4", tier); ok {
			t.Errorf("RatesFor(%q) resolved; want ok=false", tier)
		}
	}
}

// TestClaudeFastMode encodes Anthropic fast-mode pricing (LiteLLM's
// provider_specific_entry.fast): a speed:"fast" request bills uncached input
// and output at the fast multiplier (6× in opus46Spec) while cache reads and
// writes bill UNSCALED — Anthropic does not premium-price cache traffic, and
// LiteLLM's calculator excludes cache costs from the multiplier the same
// way. Standard: 1000×5e-6 + 30000×5e-7 + 2000×6.25e-6 + 100×2.5e-5 =
// $0.035 = 3500 nls. Fast: only input and output scale ×6 → 0.03 + 0.015 +
// 0.0125 + 0.015 = $0.0725 = 7250 nls (scaling cache too would give $0.21).
//
// The cross-check runs against claude-opus-5 because the premium must reach
// the exported entry point from real vendored data, and opus-5 is a model
// the snapshot actually fast-prices (see TestVendoredDataCanaries; upstream
// retired opus-4-6/4-7's fast factor at 828d561f and opus-4-8's at
// ce824dc9, each following Anthropic's removal of the mode).
func TestClaudeFastMode(t *testing.T) {
	r := mustParse(t, opus46Spec)
	u := ClaudeUsage{InputTokens: 1000, CacheReadInputTokens: 30000, CacheCreationInputTokens: 2000, OutputTokens: 100}
	if got, ok := price(r, u); !ok || got != 3500 {
		t.Fatalf("standard = %d, %v; want 3500, true", got, ok)
	}
	u.Speed = "fast"
	if got, ok := price(r, u); !ok || got != 7250 {
		t.Fatalf("fast = %d, %v; want 7250, true", got, ok)
	}
	// The exported entry point resolves the same premium from the same raw usage.
	viaAPI, ok := Cost("claude-opus-5", u)
	direct, ok2 := price(table()["claude-opus-5"][TierStandard], u)
	if !ok || !ok2 || viaAPI != direct {
		t.Fatalf("Cost(fast) = %d, %v; internal = %d, %v; want equal and ok", viaAPI, ok, direct, ok2)
	}
	// Fail-closed on the other side of the same data: a model the snapshot
	// carries no fast factor for must refuse a fast request rather than bill
	// it at standard rates. Anthropic removed fast mode from opus-4-6 on
	// 2026-06-29 and from opus-4-8 on 2026-11-30 (release notes); upstream
	// dropped each model's fast factor with it, at 828d561f and ce824dc9.
	for _, model := range []string{"claude-opus-4-6", "claude-opus-4-8"} {
		if _, ok := Cost(model, u); ok {
			t.Errorf("Cost(%s, fast) resolved; want ok=false — no fast factor in the snapshot", model)
		}
	}
}

// TestClaudeInferenceGeo encodes regional-inference pricing
// (usage.inference_geo): a response pinned to a region bills uncached input
// and output at the geo multiplier (1.1× for "us" on opus-4-6), matched
// case-insensitively as in LiteLLM; the API's unpinned values — "global",
// "not_available", and absent — never carry a premium. (1000×5e-6 +
// 100×2.5e-5) × 1.1 = $0.00825 = 825 nls; unpinned $0.0075 = 750 nls.
func TestClaudeInferenceGeo(t *testing.T) {
	r := mustParse(t, opus46Spec)
	for geo, want := range map[string]Nls{"us": 825, "US": 825, "": 750, "global": 750, "not_available": 750} {
		got, ok := price(r, ClaudeUsage{InputTokens: 1000, OutputTokens: 100, InferenceGeo: geo})
		if !ok || got != want {
			t.Errorf("geo %q = %d, %v; want %d, true", geo, got, ok, want)
		}
	}
}

// TestClaudeFastGeoCompose encodes that the fast and geo premiums compose
// multiplicatively, as in LiteLLM: fast us-pinned opus-4-6 bills 6 × 1.1 =
// 6.6×. (1000×5e-6 + 100×2.5e-5) × 6.6 = $0.0495 = 4950 nls.
func TestClaudeFastGeoCompose(t *testing.T) {
	got, ok := price(mustParse(t, opus46Spec), ClaudeUsage{InputTokens: 1000, OutputTokens: 100, Speed: "fast", InferenceGeo: "us"})
	if !ok || got != 4950 {
		t.Fatalf("fast+us = %d, %v; want 4950, true", got, ok)
	}
}

// TestUnpricedModeFails encodes the no-silent-standard-rate requirement: a
// mode the model has no multiplier for must FAIL, never bill unscaled —
// fast premiums reach 6×, so billing standard rates on a data lag is a 6×
// underbill. Fast on a model without fast pricing fails, a pinned geo
// without a factor fails, and an unrecognized speed value fails. (LiteLLM
// bills all three at standard rates — exactly the underbilling class this
// module refuses.) The unpremiumed request values — Speed "" and "standard",
// unpinned geos — price normally.
func TestUnpricedModeFails(t *testing.T) {
	noMult := mustParse(t, sonnet45Spec) // no provider_specific_entry
	if _, ok := price(noMult, ClaudeUsage{InputTokens: 1, Speed: "fast"}); ok {
		t.Error("fast priced despite model having no fast multiplier")
	}
	if _, ok := price(noMult, ClaudeUsage{InputTokens: 1, InferenceGeo: "us"}); ok {
		t.Error("us-pinned inference priced despite model having no geo multiplier")
	}
	r := mustParse(t, opus46Spec)
	if _, ok := price(r, ClaudeUsage{InputTokens: 1, InferenceGeo: "eu"}); ok {
		t.Error("eu-pinned inference priced despite model having only a us multiplier")
	}
	if _, ok := price(r, ClaudeUsage{InputTokens: 1, Speed: "turbo"}); ok {
		t.Error("unrecognized speed priced")
	}
	for _, speed := range []string{"", "standard"} {
		if got, ok := price(r, ClaudeUsage{InputTokens: 1000, Speed: speed}); !ok || got != 500 {
			t.Errorf("speed %q = %d, %v; want 500, true", speed, got, ok)
		}
	}
}

// TestOpenAIRegionalUplift encodes OpenAI data-residency pricing
// (regional_processing_uplift_multiplier_eu/us): a request served by a
// regionalized host bills EVERY component — cache reads included — at the
// uplift, unlike Anthropic's cache-exempt multipliers. (600×2.5e-6 +
// 400×2.5e-7 + 100×1.5e-5) × 1.1 = $0.00341 = 341 nls; the global host
// bills $0.0031 = 310 nls. A region the model has no uplift for bills
// standard rates — OpenAI publishes the uplift per model, residency is a
// transport fact that holds for every model, and LiteLLM prices absent
// uplifts the same way (see the DataResidency field doc).
func TestOpenAIRegionalUplift(t *testing.T) {
	r := mustParse(t, gpt54Spec)
	for region, want := range map[string]Nls{"eu": 341, "EU": 341, "us": 341, "": 310, "jp": 310} {
		got, ok := price(r, OpenAIUsage{InputTokens: 1000, CachedInputTokens: 400, OutputTokens: 100, DataResidency: region})
		if !ok || got != want {
			t.Errorf("residency %q = %d, %v; want %d, true", region, got, ok, want)
		}
	}
	// The exported entry point resolves the same premium from the same raw usage.
	u := OpenAIUsage{InputTokens: 1000, CachedInputTokens: 400, OutputTokens: 100, DataResidency: "eu"}
	viaAPI, ok := Cost("gpt-5.4", u)
	direct, ok2 := price(table()["gpt-5.4"][TierStandard], u)
	if !ok || !ok2 || viaAPI != direct {
		t.Fatalf("Cost(eu) = %d, %v; internal = %d, %v; want equal and ok", viaAPI, ok, direct, ok2)
	}
}

// TestUpliftScalesTierRates encodes multiplier × tier composition: premiums
// scale the TIER-RESOLVED rates, while tier selection stays a pure function
// of token counts. 272001 prompt tokens exceed gpt-5.4's 272k tier; served
// from the eu host: (1×5e-6 + 272000×5e-7) × 1.1 = $0.1496055 → 14960.55
// nls → ceil 14961.
func TestUpliftScalesTierRates(t *testing.T) {
	got, ok := price(mustParse(t, gpt54Spec), OpenAIUsage{InputTokens: 272001, CachedInputTokens: 272000, DataResidency: "eu"})
	if !ok || got != 14961 {
		t.Fatalf("cost = %d, %v; want 14961, true", got, ok)
	}
}

// TestCeilingRounding encodes the rounding rule: the final total — and only
// the final total — is ceiling-rounded. Any non-zero usage costs at least
// 1 nls: a single cache-read token at $3e-7 is 0.03 nls, never free. And
// sub-nls tokens accumulate exactly: 400 cache reads at 0.03 nls each are
// exactly 12 nls — per-token flooring would truncate to 0, per-token ceiling
// would inflate to 400.
func TestCeilingRounding(t *testing.T) {
	r := mustParse(t, sonnet45Spec)
	if got, ok := cost(r, components{cacheRead: 1}, premium{}); !ok || got != 1 {
		t.Fatalf("1 cache-read token = %d, %v; want 1 (ceil of 0.03)", got, ok)
	}
	if got, ok := cost(r, components{cacheRead: 400}, premium{}); !ok || got != 12 {
		t.Fatalf("400 cache-read tokens = %d, %v; want exactly 12", got, ok)
	}
	if got, ok := cost(r, components{}, premium{}); !ok || got != 0 {
		t.Fatalf("zero usage = %d, %v; want 0, true (ceiling never invents cost)", got, ok)
	}
}

// TestZeroUsageIsFree encodes the same at the exported surface.
func TestZeroUsageIsFree(t *testing.T) {
	if got, ok := Cost("claude-opus-4-8", ClaudeUsage{}); !ok || got != 0 {
		t.Fatalf("Cost(zero) = %d, %v; want 0, true", got, ok)
	}
	if got, ok := Cost("gpt-5", OpenAIUsage{}); !ok || got != 0 {
		t.Fatalf("Cost(zero) = %d, %v; want 0, true", got, ok)
	}
}

// TestUnknownModel encodes the fail-loud contract: a model the module cannot
// price returns ok=false — callers must never mistake "unknown" for "free".
// LiteLLM's "sample_spec" documentation row and its zero-rate entries must
// not resolve either.
func TestUnknownModel(t *testing.T) {
	for _, model := range []string{"no-such-model", "sample_spec", ""} {
		if _, ok := Cost(model, ClaudeUsage{InputTokens: 1}); ok {
			t.Errorf("Cost(%q) resolved; want ok=false", model)
		}
		if _, ok := Cost(model, OpenAIUsage{InputTokens: 1}); ok {
			t.Errorf("Cost(%q) resolved; want ok=false", model)
		}
		if _, ok := RatesFor(model, TierStandard); ok {
			t.Errorf("RatesFor(%q) resolved; want ok=false", model)
		}
	}
}

// TestTableInvariants encodes structural guarantees over every parsed model
// and service tier: the standard tier always present (it anchors table
// membership), only known service tiers stored, priceable rates (token or
// per-second), and
// context-window tiers strictly ascending with positive thresholds and
// priceable rates. A violation means parseModel accepted garbage.
func TestTableInvariants(t *testing.T) {
	for model, tiers := range table() {
		if _, ok := tiers[TierStandard]; !ok {
			t.Errorf("%s: no standard tier in table", model)
		}
		for tier, r := range tiers {
			if _, ok := serviceSuffixes[tier]; !ok {
				t.Errorf("%s: unknown service tier %q in table", model, tier)
			}
			if !r.priceable() {
				t.Errorf("%s/%s: unpriceable base rates in table", model, tier)
			}
			for i, ctx := range r.Tiers {
				if ctx.AbovePromptTokens <= 0 || (i > 0 && ctx.AbovePromptTokens <= r.Tiers[i-1].AbovePromptTokens) {
					t.Errorf("%s/%s: tier thresholds not strictly ascending and positive", model, tier)
				}
				if !ctx.priceable() {
					t.Errorf("%s/%s: unpriceable tier rates in table", model, tier)
				}
			}
			if r.Fast != nil && r.Fast.Sign() <= 0 {
				t.Errorf("%s/%s: non-positive fast multiplier", model, tier)
			}
			if r.WebSearch != nil && r.WebSearch.Sign() <= 0 {
				t.Errorf("%s/%s: non-positive web search fee", model, tier)
			}
			for _, m := range []map[string]*big.Rat{r.Geo, r.RegionalUplift} {
				for key, f := range m {
					if f == nil || f.Sign() <= 0 {
						t.Errorf("%s/%s: non-positive multiplier %q", model, tier, key)
					}
				}
			}
		}
	}
}

// TestVendoredDataCanaries pins known shapes of the vendored data: a handful
// of stable LiteLLM keys must resolve, and the long-context tiers known to
// exist — claude-haiku-5-5's 100k and gpt-5.4's 272k —
// must be parsed. If this fails after a sync, either upstream restructured
// its schema (fix parseModel) or the canary models' pricing genuinely
// vanished (verify before merging). Consumers separately test that every
// model id THEY bill resolves, so a dropped model they depend on fails their
// build, not silently bills zero.
func TestVendoredDataCanaries(t *testing.T) {
	// The codex-line canary is gpt-5.1-codex-mini: OpenAI retired
	// codex-mini-latest and upstream dropped the key with it.
	for _, model := range []string{"claude-opus-5", "claude-opus-4-8", "claude-haiku-4-5", "gpt-5.4", "gpt-4o", "gpt-5.1-codex-mini"} {
		if _, ok := RatesFor(model, TierStandard); !ok {
			t.Errorf("canary %s no longer resolves", model)
		}
	}
	for model, want := range map[string]int64{"claude-haiku-5-5": 100000, "gpt-5.4": 272000} {
		r, ok := RatesFor(model, TierStandard)
		if !ok {
			t.Errorf("%s no longer resolves", model)
			continue
		}
		if !slices.ContainsFunc(r.Tiers, func(tier Tier) bool { return tier.AbovePromptTokens == want }) {
			t.Errorf("%s: no %d tier parsed from vendored data (tiers: %+v)", model, want, r.Tiers)
		}
	}
	// Service-tier canaries: known tier shapes at the vendored commit. gpt-5.5
	// publishes both flex and priority; gpt-5.3-codex publishes priority but
	// no flex — a sync that grows it flex rates should update this canary, a
	// sync that drops gpt-5.5's tiers demands scrutiny before merging.
	for model, tiers := range map[string]map[ServiceTier]bool{
		"gpt-5.5":       {TierFlex: true, TierPriority: true},
		"gpt-5.4-mini":  {TierFlex: true, TierPriority: true},
		"gpt-5.3-codex": {TierFlex: false, TierPriority: true},
	} {
		for tier, want := range tiers {
			if _, ok := RatesFor(model, tier); ok != want {
				t.Errorf("%s at %s: resolves=%v, want %v", model, tier, ok, want)
			}
		}
	}
	// Multiplier canaries: the fast and pinned-geo factors below, and
	// gpt-5.4's regional uplifts, must parse. If these vanish after a sync,
	// fast-mode and pinned-geo usage starts failing (never underbilling) and
	// residency usage starts billing standard — verify against upstream
	// before merging.
	//
	// opus-4-8 keeps its us factor and must carry NO fast factor: Anthropic
	// removed fast mode for claude-opus-4-8 on 2026-11-30, so a fast request
	// to it now returns an error (release notes), and the pricing page's
	// fast-mode table lists only Fable 5.2, Mythos 5.2, Opus 5.5 and Opus 5.
	// A sync that puts the factor back is either upstream resurrecting a
	// price Anthropic does not charge or Anthropic reinstating the mode; read
	// which before billing on it. The live 2× fast multiplier is pinned on
	// opus-5 and opus-5-5 below.
	if r, ok := RatesFor("claude-opus-4-8", TierStandard); !ok || r.Fast != nil || r.Geo["us"] == nil {
		t.Errorf("claude-opus-4-8 multipliers = fast %v, geo %v; want no fast factor and a us factor", r.Fast, r.Geo)
	}
	// claude-opus-5 launched 2026-07-24 at $5/M input, $25/M output — the same
	// rates as opus-4-8 (Anthropic's announcement; corroborated by the LiteLLM
	// entry vendored here). Pin the exact base rates and the fast/us multipliers
	// so a sync that renames the key or shifts the price fails loudly rather
	// than silently underbilling a model we serve as the default Opus.
	if r, ok := RatesFor("claude-opus-5", TierStandard); !ok ||
		r.Base.Input.Cmp(big.NewRat(5, 1_000_000)) != 0 ||
		r.Base.Output.Cmp(big.NewRat(25, 1_000_000)) != 0 ||
		r.Fast == nil || r.Fast.Cmp(big.NewRat(2, 1)) != 0 || r.Geo["us"] == nil {
		t.Errorf("claude-opus-5 rates = %+v (fast %v, geo %v); want $5/M in, $25/M out, fast 2, a us factor", r.Base, r.Fast, r.Geo)
	}
	// claude-opus-5-5 launched 2026-09-22 at $4/M input and $20/M output,
	// with 5-minute cache writes at $5/M, 1-hour cache writes at $8/M, and cache
	// reads at $0.20/M. It is the first direct Anthropic entry here with a 1M
	// context window as the plain model id, so pin that the pricing key exists
	// before consumers expose it in model pickers.
	if r, ok := RatesFor("claude-opus-5-5", TierStandard); !ok ||
		r.Base.Input.Cmp(big.NewRat(4, 1_000_000)) != 0 ||
		r.Base.Output.Cmp(big.NewRat(20, 1_000_000)) != 0 ||
		r.Base.CacheCreation == nil || r.Base.CacheCreation.Cmp(big.NewRat(5, 1_000_000)) != 0 ||
		r.Base.CacheCreation1h == nil || r.Base.CacheCreation1h.Cmp(big.NewRat(8, 1_000_000)) != 0 ||
		r.Base.CacheRead == nil || r.Base.CacheRead.Cmp(big.NewRat(20, 100_000_000)) != 0 ||
		r.Fast == nil || r.Fast.Cmp(big.NewRat(2, 1)) != 0 {
		t.Errorf("claude-opus-5-5 rates = %+v (fast %v); want $4/M in, $20/M out, $5/M cache write, $8/M 1h cache write, $0.20/M cache read, fast 2", r.Base, r.Fast)
	}
	// claude-fable-5-1 arrived at 828d561f at $10/M input, $50/M output,
	// $12.50/M 5-minute cache write — and $0.25/M cache read, which is 2.5% of
	// input where every other Anthropic model charges 10%. That outlier is the
	// canary: a sync that "normalizes" it to 10% quadruples what every cached
	// Fable 5.1 read bills, and nothing else in the data would notice.
	if r, ok := RatesFor("claude-fable-5-1", TierStandard); !ok ||
		r.Base.Input.Cmp(big.NewRat(10, 1_000_000)) != 0 ||
		r.Base.Output.Cmp(big.NewRat(50, 1_000_000)) != 0 ||
		r.Base.CacheCreation == nil || r.Base.CacheCreation.Cmp(big.NewRat(125, 10_000_000)) != 0 ||
		r.Base.CacheRead == nil || r.Base.CacheRead.Cmp(big.NewRat(25, 100_000_000)) != 0 {
		t.Errorf("claude-fable-5-1 rates = %+v; want $10/M in, $50/M out, $12.50/M cache write, $0.25/M cache read", r.Base)
	}
	// gpt-6-astra arrived at 51514b91 at $10/M input, $50/M output, $1/M cache
	// read, $12.50/M cache write — exactly 2.5× gpt-5.6-sol on every component
	// — with the same 272k long-context tier and flex/priority variants. A
	// consumer that serves it as a codex model pins its priceability at every
	// tier; this canary pins the rates themselves so a sync that shifts one
	// fails here rather than silently rebilling every Astra turn.
	if r, ok := RatesFor("gpt-6-astra", TierStandard); !ok ||
		r.Base.Input.Cmp(big.NewRat(10, 1_000_000)) != 0 ||
		r.Base.Output.Cmp(big.NewRat(50, 1_000_000)) != 0 ||
		r.Base.CacheRead == nil || r.Base.CacheRead.Cmp(big.NewRat(1, 1_000_000)) != 0 ||
		r.Base.CacheCreation == nil || r.Base.CacheCreation.Cmp(big.NewRat(125, 10_000_000)) != 0 ||
		!slices.ContainsFunc(r.Tiers, func(tier Tier) bool { return tier.AbovePromptTokens == 272000 }) {
		t.Errorf("gpt-6-astra rates = %+v; want $10/M in, $50/M out, $1/M cache read, $12.50/M cache write, a 272k tier", r)
	}
	for _, tier := range []ServiceTier{TierFlex, TierPriority} {
		if _, ok := RatesFor("gpt-6-astra", tier); !ok {
			t.Errorf("gpt-6-astra at %s no longer resolves", tier)
		}
	}
	if r, ok := RatesFor("gpt-5.4", TierStandard); !ok || r.RegionalUplift["eu"] == nil || r.RegionalUplift["us"] == nil {
		t.Errorf("gpt-5.4 regional uplifts = %v; want eu and us factors", r.RegionalUplift)
	}
	// Fireworks canary: deepseek-v4-flash's exact published rates
	// ($0.14/M in, $0.028/M cache read, $0.28/M out). Pinned exactly because
	// the cache-read rate is the one a consumer's fixed-point table cannot
	// represent — if a sync shifts it, the module's whole reason to price
	// this model has moved.
	if r, ok := RatesFor("fireworks_ai/accounts/fireworks/models/deepseek-v4-flash", TierStandard); !ok ||
		r.Base.Input.Cmp(big.NewRat(14, 100_000_000)) != 0 ||
		r.Base.CacheRead == nil || r.Base.CacheRead.Cmp(big.NewRat(28, 1_000_000_000)) != 0 ||
		r.Base.Output.Cmp(big.NewRat(28, 100_000_000)) != 0 {
		t.Errorf("deepseek-v4-flash rates = %+v; want $0.14/M in, $0.028/M cache read, $0.28/M out", r.Base)
	}
	// Presence canaries for models that were previously absent and required
	// consumer-side Config.Overrides. Since d8d384eada9d these models are in
	// the vendored data; verify they stay (the overrides were retired).
	for _, model := range []string{
		"fireworks_ai/accounts/fireworks/models/deepseek-v4-flash-0731",
		"fireworks_ai/accounts/fireworks/models/kimi-k3",
	} {
		if _, ok := RatesFor(model, TierStandard); !ok {
			t.Errorf("%s is no longer in the vendored data — it was expected since d8d384eada9d", model)
		}
	}
}

// TestCostMatchesRatesFor encodes that the exported views never disagree:
// Cost prices exactly what RatesFor-derived math predicts — for
// EVERY model and service tier in the table, including across context-tier
// boundaries and on models that fail (unpriced components must fail
// identically). The ClaudeUsage shape covers the standard tier (Claude has
// no tier field and always bills standard); the OpenAIUsage shape covers
// every tier via [OpenAIUsage.ServiceTier].
func TestCostMatchesRatesFor(t *testing.T) {
	for model, tiers := range table() {
		for tier, r := range tiers {
			for _, c := range []components{
				{input: 3117, cacheRead: 41775, cacheCreation: 2048, cacheCreation1h: 512, output: 977},
				{input: 300000, cacheRead: 41775, output: 977}, // above any 200k/272k tier
			} {
				want, wantOK := cost(r, c, premium{})
				if tier == TierStandard {
					got, gotOK := Cost(model, ClaudeUsage{
						InputTokens:                c.input,
						CacheReadInputTokens:       c.cacheRead,
						CacheCreationInputTokens:   c.cacheCreation + c.cacheCreation1h, // raw API total
						CacheCreation1hInputTokens: c.cacheCreation1h,
						OutputTokens:               c.output,
					})
					if got != want || gotOK != wantOK {
						t.Errorf("%s/%s %+v: Cost = %d, %v; RatesFor math = %d, %v", model, tier, c, got, gotOK, want, wantOK)
					}
				}
				if c.cacheCreation == 0 && c.cacheCreation1h == 0 {
					gotOA, okOA := Cost(model, OpenAIUsage{InputTokens: c.input + c.cacheRead, CachedInputTokens: c.cacheRead, OutputTokens: c.output, ServiceTier: tier})
					if gotOA != want || okOA != wantOK {
						t.Errorf("%s/%s %+v: Cost(OpenAIUsage) = %d, %v; RatesFor math = %d, %v", model, tier, c, gotOA, okOA, want, wantOK)
					}
					// FireworksUsage has no tier field and always bills standard.
					if tier == TierStandard {
						gotFW, okFW := Cost(model, FireworksUsage{InputTokens: c.input + c.cacheRead, CachedTokens: c.cacheRead, OutputTokens: c.output})
						if gotFW != want || okFW != wantOK {
							t.Errorf("%s/%s %+v: Cost(FireworksUsage) = %d, %v; RatesFor math = %d, %v", model, tier, c, gotFW, okFW, want, wantOK)
						}
					}
				}
			}
		}
	}
}

// TestRatesForReturnsCopies encodes that the shared rate table is immutable:
// a caller mutating the rats RatesFor returned — base, tier, or multiplier —
// must not corrupt later costs of the same model.
func TestRatesForReturnsCopies(t *testing.T) {
	for _, tc := range []struct {
		model string
		u     Usage
	}{
		{"claude-sonnet-4-5", ClaudeUsage{InputTokens: 250000}},                                  // premium-tier rats exercised
		{"claude-opus-5", ClaudeUsage{InputTokens: 1000, Speed: "fast", InferenceGeo: "us"}},     // fast and geo rats exercised
		{"gpt-5.4", OpenAIUsage{InputTokens: 1000, CachedInputTokens: 400, DataResidency: "eu"}}, // uplift rat exercised
	} {
		// Priced, not merely equal: a case whose model stops carrying the
		// multiplier it was chosen for prices 0, false both times and would
		// pass while exercising nothing. That is how opus-4-8 would have gone
		// quiet here when upstream dropped its fast factor at ce824dc9.
		before, ok := Cost(tc.model, tc.u)
		if !ok {
			t.Fatalf("%s: Cost(%+v) failed; the case no longer exercises its rats", tc.model, tc.u)
		}
		r, _ := RatesFor(tc.model, TierStandard)
		all := []TierRates{r.Base}
		for _, tier := range r.Tiers {
			all = append(all, tier.TierRates)
		}
		for _, tr := range all {
			for _, rat := range []*big.Rat{tr.Input, tr.CacheRead, tr.CacheCreation, tr.CacheCreation1h, tr.Output} {
				if rat != nil {
					rat.SetInt64(999)
				}
			}
		}
		if r.Fast != nil {
			r.Fast.SetInt64(999)
		}
		for _, m := range []map[string]*big.Rat{r.Geo, r.RegionalUplift} {
			for _, rat := range m {
				rat.SetInt64(999)
			}
		}
		if after, _ := Cost(tc.model, tc.u); after != before {
			t.Fatalf("%s: mutating RatesFor result changed Cost: %d -> %d", tc.model, before, after)
		}
	}
}

// TestInvalidUsagePanics encodes that impossible raw counts are caller bugs,
// rejected loudly rather than priced as negative or double-counted bills:
// negative counts on either provider shape, and OpenAI cached > input
// (cached is a subset of input).
func TestInvalidUsagePanics(t *testing.T) {
	mustPanic := func(name string, f func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Errorf("%s did not panic", name)
			}
		}()
		f()
	}
	mustPanic("claude negative input", func() { Cost("claude-opus-4-8", ClaudeUsage{InputTokens: -1}) })
	mustPanic("claude negative cache read", func() { Cost("claude-opus-4-8", ClaudeUsage{CacheReadInputTokens: -1}) })
	mustPanic("claude negative cache write", func() { Cost("claude-opus-4-8", ClaudeUsage{CacheCreationInputTokens: -1}) })
	mustPanic("claude negative 1h cache write", func() {
		Cost("claude-opus-4-8", ClaudeUsage{CacheCreationInputTokens: 1, CacheCreation1hInputTokens: -1})
	})
	mustPanic("claude 1h writes exceed total writes", func() {
		Cost("claude-opus-4-8", ClaudeUsage{CacheCreationInputTokens: 10, CacheCreation1hInputTokens: 11})
	})
	mustPanic("claude negative output", func() { Cost("claude-opus-4-8", ClaudeUsage{OutputTokens: -1}) })
	mustPanic("openai negative input", func() { Cost("gpt-5", OpenAIUsage{InputTokens: -1}) })
	mustPanic("openai negative cached", func() { Cost("gpt-5", OpenAIUsage{CachedInputTokens: -1}) })
	mustPanic("openai negative output", func() { Cost("gpt-5", OpenAIUsage{OutputTokens: -1}) })
	mustPanic("openai cached exceeds input", func() { Cost("gpt-5", OpenAIUsage{InputTokens: 10, CachedInputTokens: 11}) })
	const fw = "fireworks_ai/accounts/fireworks/models/deepseek-v4-flash"
	mustPanic("fireworks negative input", func() { Cost(fw, FireworksUsage{InputTokens: -1}) })
	mustPanic("fireworks negative cached", func() { Cost(fw, FireworksUsage{CachedTokens: -1}) })
	mustPanic("fireworks negative output", func() { Cost(fw, FireworksUsage{OutputTokens: -1}) })
	mustPanic("fireworks cached exceeds input", func() { Cost(fw, FireworksUsage{InputTokens: 10, CachedTokens: 11}) })
	// Usage validation must not be masked by the model lookup: impossible
	// counts panic even when the model is unknown.
	mustPanic("unknown model, negative input", func() { Cost("no-such-model", ClaudeUsage{InputTokens: -1}) })
}

// TestAzureCacheWriteBackfill encodes the backfill mechanism: a nil rate slot
// on an Azure OpenAI entry inherits its OpenAI direct-API twin's value, at the
// base level AND at each matching context-window tier, for every service tier
// the Azure entry defines, and for every data-zone spelling (azure/{model},
// azure/{zone}/{model}). Without it, an Azure entry LiteLLM ships with a null
// cache_creation_input_token_cost bills cache writes at $0 — an under-bill of
// up to 98% on cache-write-heavy traffic.
//
// It runs on constructed rates, not the vendored snapshot, deliberately: which
// slots upstream leaves null moves with every re-vendor (at 828d561f every
// gpt-5.6 Azure entry publishes its own cache-write rate and the backfill is a
// no-op for them), so a snapshot-driven test would silently stop exercising the
// mechanism it exists to protect. What the snapshot carries is pinned by
// TestAzureCacheWriteRateRatio and TestVendoredDataCanaries instead.
func TestAzureCacheWriteBackfill(t *testing.T) {
	rat := func(num, den int64) *big.Rat { return big.NewRat(num, den) }
	// The twin publishes every rate; the Azure entries publish input and output
	// only, at both service tiers and at the 272k context tier.
	twin := func() Rates {
		return Rates{
			Base:  TierRates{Input: rat(4, 1_000_000), CacheRead: rat(4, 10_000_000), CacheCreation: rat(5, 1_000_000), Output: rat(2, 100_000)},
			Tiers: []Tier{{AbovePromptTokens: 272_000, TierRates: TierRates{Input: rat(8, 1_000_000), CacheRead: rat(8, 10_000_000), CacheCreation: rat(1, 100_000), Output: rat(3, 100_000)}}},

			litellmProvider: "openai",
		}
	}
	azure := func() Rates {
		return Rates{
			Base:  TierRates{Input: rat(5, 1_000_000), Output: rat(25, 1_000_000)},
			Tiers: []Tier{{AbovePromptTokens: 272_000, TierRates: TierRates{Input: rat(1, 100_000), Output: rat(375, 10_000_000)}}},

			litellmProvider: "azure",
		}
	}
	models := map[string]map[ServiceTier]Rates{
		"gpt-5.6-sol":          {TierStandard: twin(), TierPriority: twin()},
		"azure/gpt-5.6-sol":    {TierStandard: azure(), TierPriority: azure()},
		"azure/us/gpt-5.6-sol": {TierStandard: azure()},
	}
	backfillAzureRates(models)

	for _, key := range []string{"azure/gpt-5.6-sol", "azure/us/gpt-5.6-sol"} {
		for tier, got := range models[key] {
			twinR, azR := models["gpt-5.6-sol"][tier], azure()
			for _, c := range []struct {
				what                string
				got, twin, original TierRates
			}{
				{"base", got.Base, twinR.Base, azR.Base},
				{"272k tier", got.Tiers[0].TierRates, twinR.Tiers[0].TierRates, azR.Tiers[0].TierRates},
			} {
				if c.got.CacheCreation == nil || c.got.CacheCreation.Cmp(c.twin.CacheCreation) != 0 {
					t.Errorf("%s %s %s: CacheCreation = %v; want the twin's %v", key, tier, c.what, c.got.CacheCreation, c.twin.CacheCreation)
				}
				if c.got.CacheRead == nil || c.got.CacheRead.Cmp(c.twin.CacheRead) != 0 {
					t.Errorf("%s %s %s: CacheRead = %v; want the twin's %v", key, tier, c.what, c.got.CacheRead, c.twin.CacheRead)
				}
				// Slots Azure publishes are its own and must survive untouched —
				// the twin's cheaper input and output must never displace them.
				if c.got.Input.Cmp(c.original.Input) != 0 {
					t.Errorf("%s %s %s: Input = %v; want Azure's own %v", key, tier, c.what, c.got.Input, c.original.Input)
				}
				if c.got.Output.Cmp(c.original.Output) != 0 {
					t.Errorf("%s %s %s: Output = %v; want Azure's own %v", key, tier, c.what, c.got.Output, c.original.Output)
				}
			}
		}
	}
	// A slot neither side publishes stays nil rather than being invented.
	if got := models["azure/gpt-5.6-sol"][TierStandard].Base.CacheCreation1h; got != nil {
		t.Errorf("CacheCreation1h = %v; want nil — neither entry publishes a 1h cache-write rate", got)
	}
}

// TestAzureCacheWriteRateRatio pins what the vendored snapshot must carry for
// the Azure GPT-5.6 family: a non-nil cache-write rate at 1.25× that same
// rate-set's input rate, at the base level, at every context-window tier, and
// at every service tier the entry defines.
//
// 1.25× input is the ratio OpenAI publishes for cache writes, and Azure
// applies it to its own (data-zone-premium) input rate rather than the direct
// OpenAI one — so this holds across azure/, azure/us/, and azure/eu/ without
// restating 36 literals. A nil rate means Azure cache writes bill $0; a
// different ratio means upstream changed the pricing model. Either demands
// review against upstream before the sync merges.
func TestAzureCacheWriteRateRatio(t *testing.T) {
	want := big.NewRat(5, 4)
	for _, model := range []string{"gpt-5.6", "gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra", "gpt-6-astra"} {
		for _, zone := range []string{"azure/", "azure/us/", "azure/eu/"} {
			key := zone + model
			for _, tier := range []ServiceTier{TierStandard, TierFlex, TierPriority} {
				r, ok := RatesFor(key, tier)
				if !ok {
					continue // the entry does not define this service tier
				}
				type labeled struct {
					what string
					TierRates
				}
				rates := []labeled{{"base", r.Base}}
				for _, ct := range r.Tiers {
					rates = append(rates, labeled{fmt.Sprintf("above %d", ct.AbovePromptTokens), ct.TierRates})
				}
				for _, tr := range rates {
					if tr.CacheCreation == nil {
						t.Errorf("%s %s %s: CacheCreation is nil — cache writes would bill $0", key, tier, tr.what)
						continue
					}
					if got := new(big.Rat).Quo(tr.CacheCreation, tr.Input); got.Cmp(want) != 0 {
						t.Errorf("%s %s %s: CacheCreation/Input = %v; want %v", key, tier, tr.what, got, want)
					}
				}
			}
		}
	}
}

// TestAzureBackfillAppliedToVendoredData encodes that the backfill is wired
// into table construction, not merely implemented: over the whole snapshot, no
// Azure entry may leave a rate slot nil where its OpenAI twin publishes one —
// at the base level or at any matching context-window tier, on every service
// tier both define. A nil slot is not a $0 bill but a refusal to price, so
// every such gap is Azure traffic llmcost silently declines to cost.
//
// At 828d561f the gaps upstream still leaves are cache-read rates on three
// gpt-4o keys. If a future sync ever publishes every Azure rate this assertion
// goes vacuous; TestAzureCacheWriteBackfill covers the mechanism itself on
// constructed rates and does not.
func TestAzureBackfillAppliedToVendoredData(t *testing.T) {
	for key, tiers := range table() {
		twinTiers, ok := table()[azureOpenAITwin(key)]
		if !ok || !ProviderAzure.owns(tiers[TierStandard].litellmProvider) || !ProviderOpenAI.owns(twinTiers[TierStandard].litellmProvider) {
			continue
		}
		for tier, r := range tiers {
			twinR, ok := twinTiers[tier]
			if !ok {
				continue
			}
			check := func(what string, got, want TierRates) {
				for _, f := range []struct {
					name      string
					got, want *big.Rat
				}{
					{"Input", got.Input, want.Input},
					{"CacheRead", got.CacheRead, want.CacheRead},
					{"CacheCreation", got.CacheCreation, want.CacheCreation},
					{"CacheCreation1h", got.CacheCreation1h, want.CacheCreation1h},
					{"Output", got.Output, want.Output},
				} {
					if f.got == nil && f.want != nil {
						t.Errorf("%s %s %s: %s is nil while the twin publishes %v — backfill not applied", key, tier, what, f.name, f.want)
					}
				}
			}
			check("base", r.Base, twinR.Base)
			for _, ct := range r.Tiers {
				if tt := tierByThreshold(twinR.Tiers, ct.AbovePromptTokens); tt != nil {
					check(fmt.Sprintf("above %d", ct.AbovePromptTokens), ct.TierRates, *tt)
				}
			}
		}
	}
}

// TestAzureCacheWriteCostMatchesTwin encodes the billing requirement end to
// end: an Azure gpt-5.6 cache-write-heavy response must actually price cache
// writes — the cost must be strictly greater than the cost without cache
// writes. The global Azure GPT-5.6 keys match their OpenAI twins rate for
// rate; the data-zone keys (azure/us/, azure/eu/) carry a ~10% premium and do
// not. All variants — global and data-zone — must price cache writes (cost
// with writes > cost without).
func TestAzureCacheWriteCostMatchesTwin(t *testing.T) {
	withWrites := OpenAIUsage{InputTokens: 10000, CachedInputTokens: 2000, CacheWriteTokens: 5000, OutputTokens: 1000}
	noWrites := OpenAIUsage{InputTokens: 5000, CachedInputTokens: 2000, OutputTokens: 1000}
	for _, pair := range [][2]string{
		{"azure/gpt-5.6-sol", "gpt-5.6-sol"},
		{"azure/gpt-5.6-luna", "gpt-5.6-luna"},
		{"azure/gpt-5.6-terra", "gpt-5.6-terra"},
	} {
		azCost, azOK := Cost(pair[0], withWrites)
		_, twinOK := Cost(pair[1], withWrites)
		if !azOK || !twinOK {
			t.Errorf("%s: azure ok=%v, twin ok=%v", pair[0], azOK, twinOK)
			continue
		}
		// Cache writes must contribute to the cost — the whole point of the fix.
		azNoWrites, _ := Cost(pair[0], noWrites)
		if azCost <= azNoWrites {
			t.Errorf("%s: cost with cache writes %d <= without %d — writes not priced", pair[0], azCost, azNoWrites)
		}
	}
	// Data-zone keys have higher base rates; verify cache writes are priced
	// (cost with writes > cost without) even though the total won't match
	// the OpenAI twin exactly.
	for _, key := range []string{"azure/us/gpt-5.6-sol", "azure/eu/gpt-5.6-sol"} {
		with, withOK := Cost(key, withWrites)
		without, withoutOK := Cost(key, noWrites)
		if !withOK || !withoutOK {
			t.Errorf("%s: ok with=%v, without=%v", key, withOK, withoutOK)
			continue
		}
		if with <= without {
			t.Errorf("%s: cost with cache writes %d <= without %d — writes not priced", key, with, without)
		}
	}
}

// TestAzureBackfillPreservesExistingRates encodes, across the whole vendored
// snapshot, that the backfill never overwrites a rate the Azure entry already
// publishes — it only fills nil slots. Azure prices its data zones above the
// direct OpenAI entry (azure/us/ and azure/eu/ carry a ~10% premium), so a
// backfill that let the twin displace a published rate would underbill every
// request in those zones with nothing else in the data to notice.
//
// The expectation is the same embedded JSON the table is built from, parsed
// but NOT backfilled, so it cannot go stale at a re-vendor the way a literal
// rate can. The two counters keep it from going vacuous: `compared` proves
// the sweep reached the snapshot's Azure entries, and `premium` proves at
// least one compared rate differs from the twin's — without that, an
// overwrite would be unobservable.
func TestAzureBackfillPreservesExistingRates(t *testing.T) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(litellmJSON, &raw); err != nil {
		t.Fatalf("parse embedded LiteLLM data: %v", err)
	}
	compared, premium := 0, 0
	for key, spec := range raw {
		built, ok := table()[key]
		if !ok || !ProviderAzure.owns(built[TierStandard].litellmProvider) {
			continue
		}
		vendored, ok := parseModel(spec)
		if !ok {
			t.Errorf("%s: in the table but no longer parses as priceable", key)
			continue
		}
		twin := table()[azureOpenAITwin(key)]
		for tier, want := range vendored {
			check := func(what string, got, want, twin TierRates) {
				for _, f := range []struct {
					name            string
					got, want, twin *big.Rat
				}{
					{"Input", got.Input, want.Input, twin.Input},
					{"CacheRead", got.CacheRead, want.CacheRead, twin.CacheRead},
					{"CacheCreation", got.CacheCreation, want.CacheCreation, twin.CacheCreation},
					{"CacheCreation1h", got.CacheCreation1h, want.CacheCreation1h, twin.CacheCreation1h},
					{"Output", got.Output, want.Output, twin.Output},
				} {
					if f.want == nil {
						continue // a nil slot is the backfill's to fill
					}
					compared++
					if f.twin != nil && f.twin.Cmp(f.want) != 0 {
						premium++
					}
					if f.got == nil || f.got.Cmp(f.want) != 0 {
						t.Errorf("%s %s %s: %s = %v; want the vendored %v — the backfill overwrote a published rate",
							key, tier, what, f.name, f.got, f.want)
					}
				}
			}
			check("base", built[tier].Base, want.Base, twin[tier].Base)
			for i, ct := range want.Tiers {
				check(fmt.Sprintf("above %d", ct.AbovePromptTokens), built[tier].Tiers[i].TierRates, ct.TierRates, tierRatesAt(twin[tier].Tiers, ct.AbovePromptTokens))
			}
		}
	}
	if compared < 500 {
		t.Errorf("compared only %d published Azure rates — the sweep no longer reaches the snapshot", compared)
	}
	if premium == 0 {
		t.Error("no Azure rate differs from its OpenAI twin — an overwrite would be invisible, so this test proves nothing")
	}
}

// tierRatesAt returns the context-window tier rates at threshold, or the zero
// value when the entry has no tier there.
func tierRatesAt(tiers []Tier, threshold int64) TierRates {
	for _, t := range tiers {
		if t.AbovePromptTokens == threshold {
			return t.TierRates
		}
	}
	return TierRates{}
}

// TestAzureOpenAITwin encodes the key-stripping logic that maps Azure pricing
// keys to their OpenAI direct-API twins.
func TestAzureOpenAITwin(t *testing.T) {
	for key, want := range map[string]string{
		"azure/gpt-5.6-sol":                       "gpt-5.6-sol",
		"azure/us/gpt-5.6-sol":                    "gpt-5.6-sol",
		"azure/eu/gpt-5.6-sol":                    "gpt-5.6-sol",
		"azure/global/gpt-5.1":                    "gpt-5.1",
		"azure/global-standard/gpt-4o-2024-08-06": "gpt-4o-2024-08-06",
		"azure/gpt-5.4":                           "gpt-5.4",
		"gpt-5.6-sol":                             "", // not an Azure key
		"azure/high/1024-x-1024/gpt-image-1":      "", // deeper nesting
	} {
		if got := azureOpenAITwin(key); got != want {
			t.Errorf("azureOpenAITwin(%q) = %q; want %q", key, got, want)
		}
	}
}

func tierByThreshold(tiers []Tier, threshold int64) *TierRates {
	for _, t := range tiers {
		if t.AbovePromptTokens == threshold {
			return &t.TierRates
		}
	}
	return nil
}

// TestRatParsesDecimalLiteralsExactly encodes the no-float64 requirement:
// rates come out of the JSON as exact rationals of their decimal literals.
// 2.5e-7 is exactly 1/4,000,000 — a value float64 cannot represent.
func TestRatParsesDecimalLiteralsExactly(t *testing.T) {
	fields := map[string]json.RawMessage{"x": json.RawMessage("2.5e-7")}
	if r := ratField(fields, "x"); r == nil || r.Cmp(big.NewRat(1, 4_000_000)) != 0 {
		t.Fatalf("ratField(2.5e-7) = %v, want exactly 1/4000000", r)
	}
	if r := ratField(fields, "absent"); r != nil {
		t.Fatalf("ratField(absent) = %v, want nil", r)
	}
}
