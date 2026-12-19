package llmcost

import (
	"cmp"
	_ "embed"
	"encoding/json"
	"fmt"
	"math/big"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// litellmJSON is LiteLLM's pricing map, vendored byte-identical from
// BerriAI/litellm at the commit pinned in VENDORED_FROM. It is embedded whole
// (rather than trimmed to the providers we use) so the weekly sync workflow is
// a pure fetch-and-compare with no trim logic to drift.
//
//go:embed model_prices_and_context_window.json
var litellmJSON []byte

// Nls is the billing unit: 1 nls = 1/100,000 USD — the unit also known as a
// centimill.
type Nls = int64

const nlsPerUSD = 100_000

// ServiceTier selects which of a model's per-request rate variants price a
// response. OpenAI bills the same request differently by processing tier:
// flex (cheaper, slower) and priority (pricier, faster) each publish their
// own per-token rates, carried in LiteLLM's data as *_flex and *_priority
// field variants. The tier is an OpenAI request parameter, so like every
// provider-specific pricing input it lives on the provider's usage type —
// [OpenAIUsage.ServiceTier] — while Anthropic and Fireworks usage always
// bill the standard tier; the sealed [Usage] interface makes a flex Claude
// request inexpressible. On the field, the zero value means standard
// (matching the other usage mode fields); any other value must be one of
// the constants below — an unrecognized tier is unpriced (ok=false), never
// a silent standard fallback — and there is no cross-tier fallback: a model
// without rates at the requested tier fails rather than billing another
// tier's rates (a ~2× error in either direction). LiteLLM's *_batches
// variants (Batch API) are not service tiers and are not modeled.
type ServiceTier string

const (
	TierStandard ServiceTier = "standard"
	TierFlex     ServiceTier = "flex"     // LiteLLM's *_flex fields
	TierPriority ServiceTier = "priority" // LiteLLM's *_priority fields
)

// ClaudeUsage holds the RAW token counts of one Anthropic API response, named
// after the API's usage fields. Anthropic reports input/cache-read/output as
// DISJOINT counts:
//
//	InputTokens                = usage.input_tokens                — uncached input ONLY, excludes both cache fields
//	CacheReadInputTokens       = usage.cache_read_input_tokens     — cache hits, billed at the model's published cache-read rate
//	CacheCreationInputTokens   = usage.cache_creation_input_tokens — TOTAL cache writes across both TTLs
//	CacheCreation1hInputTokens = usage.cache_creation.ephemeral_1h_input_tokens — the 1-hour-TTL SUBSET of the total
//	OutputTokens               = usage.output_tokens
//
// Copy the fields straight from the response; no arithmetic is needed or
// wanted. Cache writes are priced by TTL: the 1h subset bills at the model's
// 1-hour cache-write rate (2× input) and the remainder — the API's
// ephemeral_5m_input_tokens, computed internally as total minus 1h — at the
// default 5-minute rate (1.25× input). A response without the cache_creation
// breakdown leaves CacheCreation1hInputTokens zero and all writes bill at the
// 5-minute rate. CacheCreation1hInputTokens > CacheCreationInputTokens is
// impossible in a real response and panics. The request's total prompt size —
// which decides context-window pricing tiers — is InputTokens +
// CacheReadInputTokens + CacheCreationInputTokens, computed internally.
//
// Two non-count fields carry the request's price-multiplying modes:
//
//	Speed        = the REQUEST's speed parameter — "" (default) or "fast"
//	InferenceGeo = usage.inference_geo — the region the request was pinned to,
//	               or "global"/"not_available" when unpinned
//
// Fast mode and pinned-region inference multiply the uncached-input and
// output rates (fast is 2×–6× depending on the model, "us" is 1.1×); cache
// reads and writes bill unscaled, matching Anthropic's fast/geo pricing and
// LiteLLM's calculator. A mode the model has no multiplier for — fast on a
// model without fast pricing, a pinned geo without a geo factor, or an
// unrecognized Speed value — fails to price rather than billing standard
// rates: those premiums reach 6×, and silently dropping one is exactly the
// kind of underbilling this module exists to prevent.
//
// WebSearchRequests is usage.server_tool_use.web_search_requests: the
// searches Anthropic's hosted web search tool ran for the response, every
// tool version. Each bills Anthropic's per-search fee ([Rates.WebSearch], $10
// per 1,000) on top of the tokens — the search results already count as input
// tokens. Anthropic does not bill a search that failed with an error, and
// does not count it here. The fee is never scaled by fast mode or pinned geo.
type ClaudeUsage struct {
	InputTokens                int64
	CacheReadInputTokens       int64
	CacheCreationInputTokens   int64
	CacheCreation1hInputTokens int64
	OutputTokens               int64
	Speed                      string
	InferenceGeo               string
	WebSearchRequests          int64
}

// OpenAIUsage holds the RAW token counts of one OpenAI API response, named
// after the API's usage fields. OpenAI reports OVERLAPPING counts:
//
//	InputTokens       = usage.input_tokens (a.k.a. prompt_tokens) — TOTAL input, INCLUDES both the cached and cache-write portions
//	CachedInputTokens = input_tokens_details.cached_tokens        — the cache-READ subset of InputTokens, billed at the cache-read rate
//	CacheWriteTokens  = input_tokens_details.cache_write_tokens   — the cache-WRITE subset of InputTokens, billed at the cache-creation rate
//	OutputTokens      = usage.output_tokens                       — total output; reasoning tokens are a subset, already included
//
// Copy the fields straight from the response; the uncached remainder
// (InputTokens - CachedInputTokens - CacheWriteTokens) is computed
// internally. Do NOT pre-subtract — that is this module's job, and doing it
// twice under-bills. CachedInputTokens and CacheWriteTokens are DISJOINT
// subsets of InputTokens; their sum exceeding InputTokens is impossible in a
// real response and panics.
//
// Cache writes: GPT-5.6 and later bill CacheWriteTokens at the model's
// cache-creation rate (1.25× uncached input); earlier models report no writes
// and carry no cache-creation rate, so a nonzero count on one fails to price
// rather than billing zero. OpenAI has a single cache-write TTL — there is no
// 1-hour split as with Anthropic. The request's total prompt size — which
// decides context-window pricing tiers — is the full InputTokens (cached and
// cache-write included), matching OpenAI's "requests above 272K input tokens"
// long-context rule, since both are subsets of that total.
//
// DataResidency is the data-residency region of the host that served the
// request: "eu" for eu.api.openai.com, "us" for us.api.openai.com, "" for
// the global api.openai.com. Regionalized requests bill EVERY token —
// cache reads included — at the model's regional-processing uplift (1.1× on
// the models OpenAI regionally prices). A model without an uplift for the
// region bills at standard rates: unlike Anthropic's response-asserted
// fast/geo modes, residency is a transport fact that holds for every model,
// and OpenAI publishes the uplift only for the models it regionally prices —
// LiteLLM's calculator prices absent uplifts the same way.
//
// ServiceTier is the REQUEST's service_tier parameter: "" or [TierStandard]
// for ordinary requests, [TierFlex], or [TierPriority]. Flex and priority
// bill the model's *_flex / *_priority rate variants for every component; a
// model without rates at the tier, or an unrecognized tier value, fails to
// price rather than billing standard rates (~2× off in either direction —
// see [ServiceTier]).
//
// WebSearchRequests is the response's tool_usage.web_search.num_requests: the
// billable searches the hosted web_search tool ran, which excludes discounted
// searches and page opens. Each bills OpenAI's per-search fee for the tool
// ([Rates.WebSearch], $10 per 1,000 on every model) on top of the tokens;
// search content tokens are the ordinary input they are already counted in.
// The fee is never scaled by service tier, data residency or context-window
// tier.
//
// WebSearchPreview marks searches run by the web_search_preview tool instead.
// Its fee depends on the model: on reasoning models OpenAI lists it at the
// standard tool's $10 per 1,000 with search content billed at model rates,
// and on other models at $25 per 1,000 with free content tokens. Preview
// searches price at [Rates.WebSearchPreview], set only on the OpenAI models
// confirmed as reasoning models (previewSearchKeys); on every other model
// usage reporting preview searches fails to price rather than billing either
// fee. Searches on gpt-4o-mini and gpt-4.1-mini fail too, whose search content
// OpenAI bills as a fixed 8,000-token block per call that the reported input
// does not promise to contain.
type OpenAIUsage struct {
	InputTokens       int64
	CachedInputTokens int64
	CacheWriteTokens  int64
	OutputTokens      int64
	ServiceTier       ServiceTier
	DataResidency     string
	WebSearchRequests int64
	WebSearchPreview  bool
}

// FireworksUsage holds the RAW token counts of one Fireworks AI response.
// Fireworks serves an OpenAI-compatible API and reports OVERLAPPING counts,
// like OpenAI:
//
//	InputTokens  = usage.prompt_tokens                    — TOTAL input, INCLUDES the cached portion
//	CachedTokens = prompt_tokens_details.cached_tokens    — the cache-READ subset of InputTokens
//	OutputTokens = usage.completion_tokens                — total output; reasoning tokens are a subset, already included
//
// Copy the fields straight from the response; the uncached remainder
// (InputTokens - CachedTokens) is computed internally. Do NOT pre-subtract.
// CachedTokens exceeding InputTokens is impossible in a real response and
// panics.
//
// The fields Fireworks does NOT have are deliberately absent rather than
// merely unpriceable, so a caller cannot express them:
//
//   - No cache-write field. Fireworks' prompt cache is automatic and
//     unbilled, and no upstream Fireworks entry carries a
//     cache_creation_input_token_cost.
//   - No service tier. Fireworks publishes no *_flex / *_priority rate
//     variants; every response bills [TierStandard].
//   - No data residency or geo. Fireworks publishes no
//     regional_processing_uplift_* fields and no provider_specific_entry
//     multipliers, so no Fireworks response carries a price premium.
//
// A model whose upstream entry has no cache-read rate — several Fireworks
// models list none — fails to price usage reporting cached tokens rather
// than billing them as uncached or free, the same no-fallback rule the
// other providers follow.
type FireworksUsage struct {
	InputTokens  int64
	CachedTokens int64
	OutputTokens int64
}

// LiveUsage is one OpenAI GPT-Live voice session's usage: its billed seconds,
// split by the rate they bill at. GPT-Live bills voice by time, not tokens:
// ActiveSeconds at the active rate ([Rates.PerSecond]) and StandbySeconds —
// time a WebRTC session spends in standby — at the lower standby rate
// ([Rates.PerStandbySecond]). The type has no token counts and no modes. A
// positive count on a rate the model does not publish fails to price, never
// bills at the other rate. Counts are the session's cumulative totals — pass
// the last ones, never a sum of events.
type LiveUsage struct {
	ActiveSeconds  int64
	StandbySeconds int64
}

// TierRates are exact USD-per-token prices for the five billable components.
// CacheCreation is the default 5-minute-TTL cache-write rate
// (cache_creation_input_token_cost); CacheCreation1h is the 1-hour-TTL rate
// (cache_creation_input_token_cost_above_1hr). A nil rate means the provider
// does not price that component (e.g. pre-GPT-5.6 OpenAI models have no
// cache-write rate, and OpenAI has no 1-hour TTL rate at all); costing usage
// with a positive count on a nil component fails rather than billing zero.
type TierRates struct {
	Input, CacheRead, CacheCreation, CacheCreation1h, Output *big.Rat
}

// Tier is a context-window pricing tier: when a request's total prompt tokens
// STRICTLY exceed AbovePromptTokens, the ENTIRE request — every input, cache,
// and output token, not just the excess — bills at these rates. That is how
// the providers bill long context (e.g. Anthropic's 1M-context beta bills the
// whole request at the >200k rates) and how LiteLLM's own cost calculator
// interprets its *_above_Xk_tokens fields. Rates are fully resolved at parse
// time: a component upstream leaves untiered inherits the base rate.
type Tier struct {
	AbovePromptTokens int64
	TierRates
}

// Rates are a model's exact USD-per-token prices, parsed from LiteLLM's
// decimal literals (never through float64).
//
// Fast and Geo are Anthropic price multipliers from LiteLLM's
// provider_specific_entry: Fast scales uncached input and output when the
// request ran with speed "fast" (2×–6× depending on the model), Geo maps a
// pinned inference region (lowercased, e.g. "us") to its multiplier (1.1×).
// Geo also scales cache reads and writes. RegionalUplift maps an
// OpenAI data-residency region ("eu", "us") to the model's
// regional_processing_uplift_multiplier_<region>, a flat uplift on ALL token
// costs — cache included — for requests served by a regionalized host. Nil
// or missing entries mean the model does not price that mode.
//
// WebSearch is the exact USD fee per hosted web search. It is the provider's
// list fee for its standard search tool, owned here rather than read from
// LiteLLM — whose per-model search_context_cost_per_query is missing for
// models the tool serves (gpt-5.4) and carries the retired preview tool's fee
// for others — and it is set on every key whose litellm_provider is
// "anthropic" or "openai" (see webSearchFees) that bills tokens, at every
// service tier. Nil means the key does not price web search — another serving
// provider, an OpenAI model whose search content bills differently, or a
// time-billed GPT-Live key, which has no token usage to search beside — and
// usage reporting searches on it fails to price. The fee is flat: no context
// tier, multiplier or service tier scales it.
type Rates struct {
	Base           TierRates
	Tiers          []Tier // ascending by AbovePromptTokens; empty when untiered
	Fast           *big.Rat
	Geo            map[string]*big.Rat
	RegionalUplift map[string]*big.Rat
	WebSearch      *big.Rat
	// WebSearchPreview is the exact USD fee per search of OpenAI's
	// web_search_preview tool, priced through [OpenAIUsage.WebSearchPreview].
	// It is set only on the OpenAI keys confirmed as reasoning models
	// (previewSearchKeys), at the standard tool's fee, at every service tier;
	// nil elsewhere, where usage reporting preview searches fails to price.
	WebSearchPreview *big.Rat
	// PerSecond is the exact USD price of one active second of an OpenAI
	// GPT-Live voice session (LiteLLM's input_cost_per_second on a key served
	// on /v1/live/sessions), priced through [LiveUsage.ActiveSeconds]. Nil
	// means the key does not bill by time. A key with a per-second rate and
	// no token rates prices only [LiveUsage].
	PerSecond *big.Rat
	// PerStandbySecond is the exact USD price of one standby second, priced
	// through [LiveUsage.StandbySeconds]. LiteLLM publishes no standby rate,
	// so the snapshot never sets it; a consumer restates it in an override.
	// It requires PerSecond.
	PerStandbySecond *big.Rat

	// litellmProvider is the entry's upstream litellm_provider value —
	// which service bills this key. [ModelSelector.Key] checks it so a
	// selector can never resolve another provider's entry; absent upstream
	// means unowned and no selector matches (fail closed).
	litellmProvider string
}

// Usage is one response's raw usage. It is implemented only by
// [ClaudeUsage], [OpenAIUsage], [FireworksUsage], and [LiveUsage] — the interface is
// sealed, so the only way to supply usage is to hand a provider type its RAW
// reported counts. Each provider type normalizes its own reporting
// convention (Anthropic's disjoint counts, OpenAI's and Fireworks'
// overlapping ones) into the module's disjoint billable components; callers
// never do that arithmetic. Each type also carries exactly the pricing modes
// its provider actually has, so a mode a provider does not offer is
// inexpressible rather than merely unpriceable.
type Usage interface {
	// disjoint validates the raw counts and normalizes them into disjoint
	// billable components. Counts impossible in a real response — negative,
	// or a subset exceeding its total — are caller bugs and panic.
	disjoint() components
	// premium resolves the usage's price-multiplying modes (fast, pinned
	// geo, data residency) against the model's rates. ok is false when the
	// usage reports a mode the model has no multiplier for — such usage must
	// fail, never bill at standard rates.
	premium(r Rates) (p premium, ok bool)
	// tier selects which service tier's rates price the response. ok is
	// false for a value that is not a [ServiceTier] constant — an
	// unrecognized tier must fail, never bill standard rates.
	tier() (ServiceTier, bool)
}

// premium is a response's resolved price multipliers: tokens scales uncached
// input and output, cache scales cache reads and writes. Nil means unscaled
// (1×). Anthropic's fast/geo premiums leave cache nil; OpenAI's regional
// uplift sets both to the same factor.
type premium struct {
	tokens, cache *big.Rat
}

// Cost prices one response in nls. model is the LiteLLM pricing key. Cost
// normalizes the provider's raw usage into disjoint components, resolves
// the service tier from the usage ([OpenAIUsage.ServiceTier]; Anthropic and
// Fireworks usage always bill standard) and the context-window tier from
// the total prompt size within it, computes rate × tokens exactly per
// component (scaled by any fast/geo/residency multiplier the usage
// triggers), sums in USD, and ceiling-rounds only the final total, so
// sub-nls token costs accumulate instead of truncating to zero and any
// non-zero usage costs at least 1 nls. ok is false if the model is unknown,
// has no priceable rates at the usage's service tier (e.g. a model LiteLLM
// lists no *_flex fields for), the tier value is unrecognized, or the tier
// lacks a rate for a component — or a multiplier for a mode — the usage
// reports. There is deliberately no fallback to another tier's rates.
func Cost(model string, u Usage) (Nls, bool) {
	c := u.disjoint() // before the lookup: impossible counts panic even for unknown models and tiers
	tier, ok := u.tier()
	if !ok {
		return 0, false
	}
	r, ok := table()[model][tier]
	if !ok {
		return 0, false
	}
	p, ok := u.premium(r)
	if !ok {
		return 0, false
	}
	return cost(r, c, p)
}

func (u ClaudeUsage) disjoint() components {
	if u.InputTokens < 0 || u.CacheReadInputTokens < 0 || u.CacheCreationInputTokens < 0 || u.CacheCreation1hInputTokens < 0 || u.OutputTokens < 0 || u.WebSearchRequests < 0 {
		panic(fmt.Sprintf("llmcost: negative token counts: %+v", u))
	}
	if u.CacheCreation1hInputTokens > u.CacheCreationInputTokens {
		panic(fmt.Sprintf("llmcost: CacheCreation1hInputTokens exceeds CacheCreationInputTokens (the 1h count is a subset of the total): %+v", u))
	}
	return components{
		input:           u.InputTokens, // already disjoint: Anthropic's input_tokens excludes cache activity
		cacheRead:       u.CacheReadInputTokens,
		cacheCreation:   u.CacheCreationInputTokens - u.CacheCreation1hInputTokens,
		cacheCreation1h: u.CacheCreation1hInputTokens,
		output:          u.OutputTokens,
		webSearch:       u.WebSearchRequests,
	}
}

// premium composes the fast-mode and pinned-geo multipliers, which scale
// uncached input and output. Pinned geography also scales cache costs.
// "global" and "not_available"
// are the API's unpinned geos and never carry a premium; any other geo, and
// speed "fast", require a factor in the model's rates and fail without one.
func (u ClaudeUsage) premium(r Rates) (premium, bool) {
	m := big.NewRat(1, 1)
	var cache *big.Rat
	switch u.Speed {
	case "", "standard":
	case "fast":
		if r.Fast == nil {
			return premium{}, false
		}
		m.Mul(m, r.Fast)
	default:
		return premium{}, false // a speed this module cannot price must never bill standard rates
	}
	switch geo := strings.ToLower(u.InferenceGeo); geo {
	case "", "global", "not_available":
	default:
		f, ok := r.Geo[geo]
		if !ok {
			return premium{}, false
		}
		m.Mul(m, f)
		cache = f
	}
	return premium{tokens: m, cache: cache}, true
}

// tier is always standard: Anthropic has no service tiers — its per-request
// pricing modes are Speed and InferenceGeo, priced as multipliers.
func (u ClaudeUsage) tier() (ServiceTier, bool) { return TierStandard, true }

func (u OpenAIUsage) disjoint() components {
	if u.InputTokens < 0 || u.CachedInputTokens < 0 || u.CacheWriteTokens < 0 || u.OutputTokens < 0 || u.WebSearchRequests < 0 {
		panic(fmt.Sprintf("llmcost: negative token counts: %+v", u))
	}
	if u.CachedInputTokens+u.CacheWriteTokens > u.InputTokens {
		panic(fmt.Sprintf("llmcost: CachedInputTokens+CacheWriteTokens exceeds InputTokens (both are disjoint subsets of input in OpenAI usage): %+v", u))
	}
	return components{
		input:         u.InputTokens - u.CachedInputTokens - u.CacheWriteTokens, // OpenAI's input_tokens includes both subsets
		cacheRead:     u.CachedInputTokens,
		cacheCreation: u.CacheWriteTokens, // OpenAI has a single cache-write TTL; no 1h split
		output:        u.OutputTokens,
		// The preview tool bills at its own, model-dependent fee.
		webSearch:        u.WebSearchRequests * btoi(!u.WebSearchPreview),
		webSearchPreview: u.WebSearchRequests * btoi(u.WebSearchPreview),
	}
}

// btoi is 1 for true and 0 for false.
func btoi(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

// premium applies the model's regional-processing uplift to every component
// — OpenAI's uplift is a flat multiplier on all token costs, cache reads and
// writes included. A region the model has no uplift for bills at standard rates
// (see the DataResidency field doc for why absent ≠ unpriced here).
func (u OpenAIUsage) premium(r Rates) (premium, bool) {
	if f, ok := r.RegionalUplift[strings.ToLower(u.DataResidency)]; ok {
		return premium{tokens: f, cache: f}, true
	}
	return premium{}, true
}

// tier resolves the request's service_tier field: the zero value is the
// standard tier (matching the other usage mode fields), the constants pass
// through, and anything else fails — an unrecognized tier must never bill
// standard rates.
func (u OpenAIUsage) tier() (ServiceTier, bool) {
	switch u.ServiceTier {
	case "", TierStandard:
		return TierStandard, true
	case TierFlex, TierPriority:
		return u.ServiceTier, true
	}
	return "", false
}

func (u FireworksUsage) disjoint() components {
	if u.InputTokens < 0 || u.CachedTokens < 0 || u.OutputTokens < 0 {
		panic(fmt.Sprintf("llmcost: negative token counts: %+v", u))
	}
	if u.CachedTokens > u.InputTokens {
		panic(fmt.Sprintf("llmcost: CachedTokens exceeds InputTokens (cached is a subset of input in Fireworks usage): %+v", u))
	}
	return components{
		input:     u.InputTokens - u.CachedTokens, // Fireworks' prompt_tokens includes the cached subset
		cacheRead: u.CachedTokens,
		output:    u.OutputTokens,
	}
}

// premium is always unscaled: Fireworks publishes no regional uplifts and no
// provider_specific_entry multipliers, so no Fireworks response carries a
// price premium. The type has no mode fields to resolve.
func (u FireworksUsage) premium(Rates) (premium, bool) { return premium{}, true }

// tier is always standard: Fireworks publishes no *_flex / *_priority rate
// variants, and the type has no tier field.
func (u FireworksUsage) tier() (ServiceTier, bool) { return TierStandard, true }

func (u LiveUsage) disjoint() components {
	if u.ActiveSeconds < 0 || u.StandbySeconds < 0 {
		panic(fmt.Sprintf("llmcost: negative seconds: %+v", u))
	}
	return components{seconds: u.ActiveSeconds, standbySeconds: u.StandbySeconds}
}

// premium is always unscaled: GPT-Live publishes one per-second rate.
func (u LiveUsage) premium(Rates) (premium, bool) { return premium{}, true }

// tier is always standard: GPT-Live has no service tiers.
func (u LiveUsage) tier() (ServiceTier, bool) { return TierStandard, true }

// RatesFor returns the raw per-token rates for model (a LiteLLM pricing
// key) at a service tier, for callers that want them. ok is false if the
// model is unknown, has no priceable rates at that tier, or the tier is not
// one of the [ServiceTier] constants. The returned rats are copies;
// mutating them cannot corrupt the shared table.
func RatesFor(model string, tier ServiceTier) (Rates, bool) {
	r, ok := table()[model][tier]
	if !ok {
		return Rates{}, false
	}
	return r.clone(), true
}

// components are one response's token counts normalized to disjoint billable
// parts: input is UNCACHED input only, cacheCreation is 5-minute-TTL writes
// only (the 1h subset already split out into cacheCreation1h). webSearch
// counts hosted web searches, billed per search rather than per token, and
// webSearchPreview the searches of OpenAI's web_search_preview tool, billed at
// that tool's own fee;
// seconds and standbySeconds count a time-billed session's active and standby
// seconds.
type components struct {
	input, cacheRead, cacheCreation, cacheCreation1h, output, webSearch, webSearchPreview, seconds, standbySeconds int64
}

// promptTokens is the request's total prompt size — the context-window tier
// discriminator. Both providers gate long-context pricing on total input
// including cached tokens, whatever their TTL.
func (c components) promptTokens() int64 {
	return c.input + c.cacheRead + c.cacheCreation + c.cacheCreation1h
}

// cost is the pure core: resolve the tier from total prompt size, then
// Σ rate × tokens × multiplier exactly in USD and ceiling-round the total to
// nls. Multipliers scale the tier-resolved rates — tier selection itself is
// by token counts alone. A positive count on a component the tier has no
// rate for fails — a model that cannot price reported usage must never bill
// it as zero.
func cost(r Rates, c components, p premium) (Nls, bool) {
	t := r.tier(c.promptTokens())
	total := new(big.Rat)
	for _, part := range []struct {
		rate   *big.Rat
		tokens int64
		mult   *big.Rat // nil = unscaled
	}{
		{t.Input, c.input, p.tokens},
		{t.CacheRead, c.cacheRead, p.cache},
		{t.CacheCreation, c.cacheCreation, p.cache},
		{t.CacheCreation1h, c.cacheCreation1h, p.cache},
		{t.Output, c.output, p.tokens},
		{r.WebSearch, c.webSearch, nil},               // a flat per-search fee: never tiered or scaled
		{r.WebSearchPreview, c.webSearchPreview, nil}, // the preview tool's per-search fee, likewise flat
		{r.PerSecond, c.seconds, nil},                 // time, not tokens: never tiered or scaled
		{r.PerStandbySecond, c.standbySeconds, nil},   // standby time, at its own rate
	} {
		if part.tokens == 0 {
			continue
		}
		if part.rate == nil {
			return 0, false
		}
		usd := new(big.Rat).Mul(part.rate, new(big.Rat).SetInt64(part.tokens))
		if part.mult != nil {
			usd.Mul(usd, part.mult)
		}
		total.Add(total, usd)
	}
	return ceilNls(total), true
}

// tier returns the rates the ENTIRE request bills at: the highest tier whose
// threshold the total prompt size strictly exceeds, else the base rates.
func (r Rates) tier(promptTokens int64) TierRates {
	for _, t := range slices.Backward(r.Tiers) {
		if promptTokens > t.AbovePromptTokens {
			return t.TierRates
		}
	}
	return r.Base
}

func (t TierRates) clone() TierRates {
	return TierRates{Input: cpRat(t.Input), CacheRead: cpRat(t.CacheRead), CacheCreation: cpRat(t.CacheCreation), CacheCreation1h: cpRat(t.CacheCreation1h), Output: cpRat(t.Output)}
}

func cpRat(r *big.Rat) *big.Rat {
	if r == nil {
		return nil
	}
	return new(big.Rat).Set(r)
}

func cloneRatMap(m map[string]*big.Rat) map[string]*big.Rat {
	if m == nil {
		return nil
	}
	out := make(map[string]*big.Rat, len(m))
	for k, v := range m {
		out[k] = cpRat(v)
	}
	return out
}

// priceable reports whether a component set can bill: positive input and
// output rates, and no negative cache rates. Nil and zero cache rates are
// deliberately distinct: ABSENT upstream means the component is unpriced and
// using it fails, while an EXPLICIT 0 is upstream asserting the component is
// free and is honored — real free tiers exist (DeepSeek and OpenAI-via-
// gateway entries list cache writes at 0 because those providers genuinely
// don't bill them), and LiteLLM's own calculator prices explicit zeros as
// free. Consumers that need stronger guarantees for the specific models they
// bill should assert those models' rates via [RatesFor] in their own tests.
func (t TierRates) priceable() bool {
	pos := func(r *big.Rat) bool { return r != nil && r.Sign() > 0 }
	nonneg := func(r *big.Rat) bool { return r == nil || r.Sign() >= 0 }
	return pos(t.Input) && pos(t.Output) && nonneg(t.CacheRead) && nonneg(t.CacheCreation) && nonneg(t.CacheCreation1h)
}

// priceable reports whether r can bill anything: priceable token rates, or a
// positive per-second rate on a key that supplies no token rate at all. A
// per-second rate never admits malformed token rates, and a non-positive one
// is never priceable; a standby rate must be positive and needs an active
// rate.
func (r Rates) priceable() bool {
	if r.PerStandbySecond != nil && (r.PerSecond == nil || r.PerStandbySecond.Sign() <= 0) {
		return false
	}
	if r.PerSecond == nil {
		return r.Base.priceable()
	}
	return r.PerSecond.Sign() > 0 && (r.Base == TierRates{} || r.Base.priceable())
}

// ceilNls converts a non-negative exact USD amount to nls, rounding up.
func ceilNls(usd *big.Rat) Nls {
	nls := usd.Mul(usd, new(big.Rat).SetInt64(nlsPerUSD)) // usd is freshly built by cost(); mutating it here is fine
	q, rem := new(big.Int).QuoRem(nls.Num(), nls.Denom(), new(big.Int))
	if rem.Sign() > 0 {
		q.Add(q, big.NewInt(1))
	}
	if !q.IsInt64() {
		panic(fmt.Sprintf("llmcost: cost %s nls overflows int64", q))
	}
	return q.Int64()
}

// Snapshot is one parsed LiteLLM pricing map: per-model, per-service-tier
// rates with the Azure backfill applied. Build one with [Parse] and price
// with it through [NewFrom]. The zero value is not a usable Snapshot. A
// Snapshot is immutable and safe for concurrent use.
type Snapshot struct {
	models map[string]map[ServiceTier]Rates
}

// Parse parses LiteLLM's model_prices_and_context_window.json from data —
// typically bytes fetched from a pinned BerriAI/litellm commit — into the
// same Snapshot the embedded data produces, so [NewFrom] of the embedded
// bytes prices exactly like [New]. Entries that cannot bill at the standard
// tier are skipped, as for the embedded data. Malformed JSON, and a map with
// no priceable model at all — an upstream schema change, never a real price
// list — are errors.
func Parse(data []byte) (*Snapshot, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("llmcost: decode LiteLLM pricing JSON: %w", err)
	}
	models := make(map[string]map[ServiceTier]Rates, len(raw))
	for model, spec := range raw {
		if m, ok := parseModel(spec); ok {
			for tier, r := range m {
				if r.Base != (TierRates{}) { // a search bills beside tokens: a time-only key prices none
					r.WebSearch = webSearchFee(r.litellmProvider, model)
					r.WebSearchPreview = previewSearchFee(r.litellmProvider, model)
				}
				m[tier] = r
			}
			models[model] = m
		}
	}
	if len(models) == 0 {
		return nil, fmt.Errorf("llmcost: LiteLLM pricing JSON has no priceable models (%d entries)", len(raw))
	}
	backfillAzureRates(models)
	return &Snapshot{models: models}, nil
}

// table lazily parses the embedded LiteLLM JSON. A malformed embed is
// impossible past CI and panics.
var table = sync.OnceValue(func() map[string]map[ServiceTier]Rates {
	s, err := Parse(litellmJSON)
	if err != nil {
		panic(fmt.Errorf("llmcost: parse embedded LiteLLM data: %w", err))
	}
	return s.models
})

// backfillAzureRates fills nil per-token rate fields in Azure OpenAI entries
// from their direct-API OpenAI twins. LiteLLM's vendored data leaves cache-rate
// fields null on some Azure entries while the OpenAI twin has them populated,
// and a nil rate makes Cost REFUSE any response reporting that component — so
// each gap is Azure traffic the module would otherwise decline to price.
//
// The fallback strips the "azure/" prefix and any data-zone segment ("us/",
// "eu/") to find the bare OpenAI key and inherits nil rate fields from it —
// base rates AND context-window tier rates, at every service tier the Azure
// entry defines. This lives in code so the fix survives re-vendoring without
// hand-editing the JSON.
//
// The twin's rate is a floor, not parity: Azure prices its own entries off its
// own input rate (data zones carry a ~10% premium) at the same 1.25×
// cache-write ratio, so an inherited rate under-states a premium zone by that
// margin. Rates the Azure entry publishes are therefore never overwritten.
func backfillAzureRates(models map[string]map[ServiceTier]Rates) {
	for key, tiers := range models {
		if !ProviderAzure.owns(tiers[TierStandard].litellmProvider) {
			continue
		}
		twin := azureOpenAITwin(key)
		if twin == "" {
			continue
		}
		twinTiers, ok := models[twin]
		if !ok || !ProviderOpenAI.owns(twinTiers[TierStandard].litellmProvider) {
			continue
		}
		for tier, r := range tiers {
			twinR, ok := twinTiers[tier]
			if !ok {
				continue
			}
			r.Base = backfillTierRates(r.Base, twinR.Base)
			for i, ct := range r.Tiers {
				for _, tt := range twinR.Tiers {
					if tt.AbovePromptTokens == ct.AbovePromptTokens {
						r.Tiers[i].TierRates = backfillTierRates(ct.TierRates, tt.TierRates)
						break
					}
				}
			}
			tiers[tier] = r
		}
	}
}

// azureOpenAITwin returns the bare OpenAI pricing key for an Azure key by
// stripping the "azure/" prefix and any single data-zone segment ("us/",
// "eu/", "global/", …). Returns "" for non-Azure keys and deeper-nested keys
// (image-quality variants) that have no chat-model twin.
func azureOpenAITwin(key string) string {
	rest, ok := strings.CutPrefix(key, "azure/")
	if !ok {
		return ""
	}
	// azure/{model} → model; azure/{zone}/{model} → model.
	if seg, model, ok := strings.Cut(rest, "/"); ok {
		if strings.Contains(model, "/") {
			return "" // deeper nesting (image-quality keys), not a chat model
		}
		_ = seg
		return model
	}
	return rest
}

// backfillTierRates copies non-nil rate fields from src into nil slots of dst.
func backfillTierRates(dst, src TierRates) TierRates {
	if dst.Input == nil {
		dst.Input = cpRat(src.Input)
	}
	if dst.CacheRead == nil {
		dst.CacheRead = cpRat(src.CacheRead)
	}
	if dst.CacheCreation == nil {
		dst.CacheCreation = cpRat(src.CacheCreation)
	}
	if dst.CacheCreation1h == nil {
		dst.CacheCreation1h = cpRat(src.CacheCreation1h)
	}
	if dst.Output == nil {
		dst.Output = cpRat(src.Output)
	}
	return dst
}

// serviceSuffixes maps each ServiceTier to the key suffix LiteLLM appends to
// that tier's rate variants (input_cost_per_token_flex,
// cache_read_input_token_cost_priority, …). The standard tier is the bare
// key.
var serviceSuffixes = map[ServiceTier]string{TierStandard: "", TierFlex: "_flex", TierPriority: "_priority"}

// tierKey matches LiteLLM's context-window-tier-defining keys
// (input_cost_per_token_above_200k_tokens, ..._above_128k_tokens,
// ..._above_272k_tokens), with an optional service-tier suffix
// (..._above_272k_tokens_priority) captured so each service tier's parse
// accepts only its own keys. Anchoring to the end still excludes every
// other variant family (e.g. *_batches, which prices the Batch API — not a
// per-request service tier), exactly as LiteLLM's own calculator excludes
// them from threshold detection.
var tierKey = regexp.MustCompile(`^input_cost_per_token_above_(\d+)(k?)_tokens(_flex|_priority)?$`)

// parseModel builds per-service-tier Rates from one LiteLLM model spec. ok
// is false for entries that cannot bill at the STANDARD tier — no pricing,
// zero/negative rates, or rows like "sample_spec" — which therefore must not
// resolve at all: standard rates anchor table membership (LiteLLM has no
// tier-only models; such an entry is upstream garbage). Flex and priority
// parse independently from their *_flex / *_priority field variants and are
// present only when priceable in their own right — a tier never inherits
// another tier's rates, so a model without flex rates simply has no flex
// entry and fails to price flex usage.
func parseModel(spec json.RawMessage) (map[ServiceTier]Rates, bool) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(spec, &fields) != nil {
		return nil, false
	}
	std, ok := parseTier(fields, "")
	if !ok {
		return nil, false
	}
	m := map[ServiceTier]Rates{TierStandard: std}
	for tier, svc := range serviceSuffixes {
		if tier == TierStandard {
			continue
		}
		if r, ok := parseTier(fields, svc); ok {
			m[tier] = r
		}
	}
	return m, true
}

// parseTier builds one service tier's Rates from a model's fields, reading
// only keys carrying that tier's suffix (svc, per serviceSuffixes). Key
// names compose as <component><ctx-suffix><svc-suffix> — e.g.
// "input_cost_per_token" + "_above_272k_tokens" + "_priority". Cost fields
// decode as json.Number and convert to big.Rat from their decimal literals,
// so rates are exact. Context-window tiers come from the tierKey family
// whose service suffix matches svc; each tier's components resolve to the
// tiered rate when upstream defines one and inherit THIS service tier's
// base rate otherwise — never another service tier's.
func parseTier(fields map[string]json.RawMessage, svc string) (Rates, bool) {
	rates := func(ctx string, base TierRates) TierRates {
		or := func(r, fallback *big.Rat) *big.Rat {
			if r != nil {
				return r
			}
			return fallback
		}
		return TierRates{
			Input:         or(ratField(fields, "input_cost_per_token"+ctx+svc), base.Input),
			CacheRead:     or(ratField(fields, "cache_read_input_token_cost"+ctx+svc), base.CacheRead),
			CacheCreation: or(ratField(fields, "cache_creation_input_token_cost"+ctx+svc), base.CacheCreation),
			// The 1h write rate tiers too: cache_creation_input_token_cost_above_1hr_above_200k_tokens.
			CacheCreation1h: or(ratField(fields, "cache_creation_input_token_cost_above_1hr"+ctx+svc), base.CacheCreation1h),
			Output:          or(ratField(fields, "output_cost_per_token"+ctx+svc), base.Output),
		}
	}
	r := Rates{Base: rates("", TierRates{})}
	if svc == "" && liveSession(fields) {
		r.PerSecond = ratField(fields, "input_cost_per_second")
	}
	if !r.priceable() {
		return Rates{}, false
	}
	if raw, ok := fields["litellm_provider"]; ok {
		_ = json.Unmarshal(raw, &r.litellmProvider) // non-string stays "": unowned, no selector matches
	}
	r.Fast, r.Geo = parseProviderMultipliers(fields)
	for key := range fields {
		if region, ok := strings.CutPrefix(key, "regional_processing_uplift_multiplier_"); ok {
			if f := ratField(fields, key); f != nil && f.Sign() > 0 {
				if r.RegionalUplift == nil {
					r.RegionalUplift = map[string]*big.Rat{}
				}
				r.RegionalUplift[strings.ToLower(region)] = f
			}
			continue
		}
		m := tierKey.FindStringSubmatch(key)
		if m == nil || m[3] != svc {
			continue
		}
		threshold, err := strconv.ParseInt(m[1], 10, 64)
		if err != nil || threshold <= 0 {
			continue
		}
		if m[2] == "k" {
			threshold *= 1000
		}
		tier := Tier{AbovePromptTokens: threshold, TierRates: rates("_above_"+m[1]+m[2]+"_tokens", r.Base)}
		if !tier.priceable() {
			continue // garbage tier rates upstream — never bill from them
		}
		r.Tiers = append(r.Tiers, tier)
	}
	slices.SortFunc(r.Tiers, func(a, b Tier) int { return cmp.Compare(a.AbovePromptTokens, b.AbovePromptTokens) })
	return r, true
}

// liveSessionEndpoint is the endpoint of OpenAI's GPT-Live voice sessions,
// the one time-billed API this module prices ([LiveUsage]).
const liveSessionEndpoint = "/v1/live/sessions"

// liveSession reports whether an entry is served on [liveSessionEndpoint].
// Per-second rates are read for these entries alone: LiteLLM lists
// input_cost_per_second on transcription, provisioned-throughput and other
// time-billed products whose usage this module does not model.
func liveSession(fields map[string]json.RawMessage) bool {
	var endpoints []string
	return json.Unmarshal(fields["supported_endpoints"], &endpoints) == nil && slices.Contains(endpoints, liveSessionEndpoint)
}

// parseProviderMultipliers reads LiteLLM's provider_specific_entry object:
// numeric fields are price multipliers — "fast" for fast mode, any other for
// a regional-inference geo (e.g. "us": 1.1). Non-numeric fields (e.g.
// bedrock_invocation_schema) are not multipliers and are skipped. A
// non-positive factor is garbage and dropped, so the mode fails to price
// rather than billing scaled-toward-zero.
func parseProviderMultipliers(fields map[string]json.RawMessage) (fast *big.Rat, geo map[string]*big.Rat) {
	raw, ok := fields["provider_specific_entry"]
	if !ok {
		return nil, nil
	}
	var entries map[string]json.RawMessage
	if json.Unmarshal(raw, &entries) != nil {
		return nil, nil
	}
	for key := range entries {
		f := ratField(entries, key)
		if f == nil || f.Sign() <= 0 {
			continue
		}
		if key == "fast" {
			fast = f
			continue
		}
		if geo == nil {
			geo = map[string]*big.Rat{}
		}
		geo[strings.ToLower(key)] = f
	}
	return fast, geo
}

// webSearchFees are the providers' list fees per search of their standard
// hosted web search tool, in USD, by the litellm_provider that bills a key:
// Anthropic's web search tool and OpenAI's web_search tool are each $10 per
// 1,000 searches on every model.
var webSearchFees = map[string]*big.Rat{"anthropic": big.NewRat(1, 100), "openai": big.NewRat(1, 100)}

var fixedBlockSearch = regexp.MustCompile(`^(gpt-4o-mini|gpt-4\.1-mini)(-\d{4}-\d{2}-\d{2})?$`)

// FixedBlockSearch reports whether key is one of the OpenAI models whose
// web_search content OpenAI bills as a fixed 8,000-input-token block per call
// rather than as the content's own tokens. Their searches are not priced: the
// key's [Rates.WebSearch] is nil.
func FixedBlockSearch(key string) bool { return fixedBlockSearch.MatchString(key) }

// previewSearchKeys are the OpenAI keys confirmed as reasoning models, on
// which OpenAI's pricing lists the web_search_preview tool at the standard
// web_search tool's fee ("Web search preview (reasoning models)": $10.00 / 1k
// calls, search content tokens billed at model rates;
// developers.openai.com/api/docs/pricing). Each is confirmed on its OpenAI
// model page (developers.openai.com/api/docs/models/<model>), which marks
// "Reasoning token support" and lists web_search among its tools, with the
// live snapshots that page lists. The list is reviewed by hand, not derived
// from LiteLLM's supports_reasoning flag, which also marks non-reasoning keys
// such as gpt-5-chat-latest; a key added here must be confirmed the same way.
// Every other model prices no preview search: OpenAI bills preview searches
// on non-reasoning models at $25 per 1,000 with free content tokens, which
// this module does not price.
var previewSearchKeys = map[string]bool{
	"gpt-6.3-astra": true, "gpt-6.2-astra": true, "gpt-6.2-sol": true, "gpt-6.1-sol": true, "gpt-6.1-terra": true,
	"gpt-6-astra": true, "gpt-6-sol": true, "gpt-6-luna": true,
	"gpt-5.6-sol": true, "gpt-5.6-terra": true, "gpt-5.6-luna": true,
	"gpt-5.5": true, "gpt-5.5-2026-04-23": true,
	"gpt-5.4": true, "gpt-5.4-2026-03-05": true, "gpt-5.4-mini": true, "gpt-5.4-mini-2026-03-17": true,
	"gpt-5.3-codex": true, "gpt-5.2": true, "gpt-5.2-2025-12-11": true,
	"gpt-5.1": true, "gpt-5.1-2025-11-13": true, "gpt-5": true, "gpt-5-mini": true, "o3": true,
}

// previewSearchFee is a fresh copy of the web_search_preview fee for a key
// OpenAI bills directly and that previewSearchKeys confirms, or nil.
func previewSearchFee(provider, model string) *big.Rat {
	if provider != "openai" || !previewSearchKeys[model] {
		return nil
	}
	return cpRat(webSearchFees[provider])
}

// webSearchFee is a fresh copy of the search fee for a key that provider
// bills, or nil when it prices no search.
func webSearchFee(provider, model string) *big.Rat {
	if provider == "openai" && FixedBlockSearch(model) {
		return nil
	}
	return cpRat(webSearchFees[provider])
}

// ratField converts one JSON number field to an exact rational; nil if
// absent, non-numeric, or unparseable.
func ratField(fields map[string]json.RawMessage, key string) *big.Rat {
	raw, ok := fields[key]
	if !ok {
		return nil
	}
	var n json.Number
	if json.Unmarshal(raw, &n) != nil {
		return nil
	}
	if r, ok := new(big.Rat).SetString(string(n)); ok {
		return r
	}
	return nil
}
