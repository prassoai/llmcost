// Package llmcost prices LLM inference from vendored LiteLLM data: data plus
// a lookup and an exact multiply, nothing clever.
//
// # Unit
//
// Costs are [Nls] (int64), where 1 nls = 1/100,000 USD — the unit also known
// as a centimill.
//
// # Provider-explicit usage — the part callers must not get wrong
//
// The providers report token counts DIFFERENTLY, so [Cost] takes a sealed
// [Usage] interface implemented only by [ClaudeUsage], [OpenAIUsage], and
// [FireworksUsage] — plus [LiveUsage] for OpenAI's time-billed GPT-Live voice
// sessions. Each provider type takes that provider's RAW reported
// counts and normalizes them into disjoint billable components internally,
// and carries exactly the pricing modes that provider actually has — so a
// mode a provider does not offer is inexpressible, not merely unpriceable.
// Never wrap one provider's counts in another's type, and never
// pre-subtract.
//
// Anthropic reports disjoint counts — input_tokens EXCLUDES cache activity:
//
//	llmcost.Cost("claude-opus-4-8", llmcost.ClaudeUsage{
//		InputTokens:                u.InputTokens,          // uncached input only
//		CacheReadInputTokens:       u.CacheReadInputTokens, // billed at the cache-read rate
//		CacheCreationInputTokens:   u.CacheCreationInputTokens, // TOTAL cache writes, both TTLs
//		CacheCreation1hInputTokens: u.CacheCreation.Ephemeral1hInputTokens, // the 1h-TTL subset
//		OutputTokens:               u.OutputTokens,
//		Speed:                      speed,          // the REQUEST's speed param: "" or "fast"
//		InferenceGeo:               u.InferenceGeo, // usage.inference_geo when present
//	})
//
// OpenAI reports overlapping counts — input_tokens INCLUDES both the cached
// and cache-write subsets:
//
//	llmcost.Cost("gpt-5.6-sol", llmcost.OpenAIUsage{
//		InputTokens:       u.InputTokens,       // total input, cached and cache-write included
//		CachedInputTokens: u.CachedInputTokens, // the cache-read subset of InputTokens
//		CacheWriteTokens:  u.CacheWriteTokens,  // the cache-write subset (GPT-5.6+; 1.25× input)
//		OutputTokens:      u.OutputTokens,      // reasoning tokens already included
//		DataResidency:     residency,           // "eu"/"us" when the host was eu./us.api.openai.com
//		ServiceTier:       tier,                // "" = standard; TierFlex / TierPriority bill the tier's own rates
//	})
//
// Fireworks serves an OpenAI-compatible API and likewise reports overlapping
// counts, but has no cache writes, no service tiers, and no regional
// pricing — so the type has three fields and nothing else:
//
//	llmcost.Cost("fireworks_ai/accounts/fireworks/models/deepseek-v4-flash", llmcost.FireworksUsage{
//		InputTokens:  u.PromptTokens,                     // total input, cached included
//		CachedTokens: u.PromptTokensDetails.CachedTokens, // the cache-read subset of InputTokens
//		OutputTokens: u.CompletionTokens,
//	})
//
// Cost returns (Nls, bool): ok=false whenever the response cannot be priced —
// unknown model, unpriced model, usage on a component the model has no rate
// for, or a mode (fast, pinned geo) the model has no multiplier for. Nothing
// ever silently bills zero or falls back to another component's rate.
// [RatesFor] exposes the raw per-token rates (base, tiers, and multipliers)
// for callers that want them, and [Models] lists every key a first-party
// provider prices.
//
// # Time-billed voice sessions
//
// OpenAI's GPT-Live models bill voice sessions per second, not per token, at
// an active rate and a lower standby rate. [LiveUsage] carries the session's
// active and standby seconds, priced at the key's [Rates.PerSecond] (LiteLLM's
// input_cost_per_second) and [Rates.PerStandbySecond]. LiteLLM publishes no
// standby rate, so the snapshot refuses standby seconds; a consumer that
// knows the rate restates both in an override (listprice does). Per-second
// rates are read only for keys served on /v1/live/sessions; LiteLLM's other
// time-billed entries stay out of the table:
//
//	llmcost.Cost("gpt-live-1", llmcost.LiveUsage{ActiveSeconds: active, StandbySeconds: standby})
//
// # Service tiers
//
// OpenAI bills the same request differently by processing tier: flex
// (cheaper, slower) and priority (pricier, faster) publish their own
// per-token rates, carried in LiteLLM's data as *_flex and *_priority field
// variants. The tier rides on [OpenAIUsage.ServiceTier] — zero value
// standard — so every provider-specific pricing input lives on its
// provider's usage type and a flex Claude or Fireworks request is
// inexpressible (neither provider publishes tiered rates);
// [RatesFor] takes the [ServiceTier] explicitly (a raw lookup with no
// usage in hand).
//
//	llmcost.Cost("gpt-5.5", llmcost.OpenAIUsage{..., ServiceTier: llmcost.TierFlex})
//
// The no-fallback rule extends across tiers: a model without priceable rates
// at the requested tier (e.g. gpt-5.3-codex has no flex rates), a tier
// missing a rate for a component the usage reports, or an unrecognized
// non-empty [OpenAIUsage.ServiceTier] value — all return ok=false. Flex or
// priority usage is never billed at standard rates; that would be a ~2×
// error in either direction. Context-window tiers exist within a service
// tier (*_above_Xk_tokens_priority) and resolve there with the same
// semantics, inheriting that service tier's base rates. Standard rates
// anchor table membership: a model without them does not resolve at any
// tier. LiteLLM's *_batches variants price the Batch API, not a per-request
// service tier, and are not modeled.
//
// # Cache pricing
//
// Cache reads bill at the model's cache_read_input_token_cost. Cache writes
// bill by TTL: the 1-hour subset of ClaudeUsage.CacheCreationInputTokens at
// cache_creation_input_token_cost_above_1hr (2× input) and the 5-minute
// remainder at cache_creation_input_token_cost (1.25× input). OpenAI has a
// single cache-write TTL: GPT-5.6+ bill OpenAIUsage.CacheWriteTokens at
// cache_creation_input_token_cost (1.25× input) with no 1-hour split, and
// pre-5.6 models bill reads only. Fireworks bills reads only in every case —
// its prompt cache is automatic and its writes unbilled, so
// [FireworksUsage] has no cache-write field at all; several Fireworks models
// carry no cache-read rate either, and a response reporting cached tokens on
// one of those fails to price. These are the providers' real rates, and
// there is deliberately
// NO fallback in any direction: a model without a rate for a component —
// including a 5m-only model handed 1h writes — fails to price usage that
// reports those tokens.
//
// # Context-window tiers
//
// Some models price by context size (LiteLLM's *_above_Xk_tokens fields —
// e.g. Anthropic's 1M-context beta above 200k, GPT-5.4/5.5 above 272k,
// Gemini above 200k). The semantics, verified against both LiteLLM's cost
// calculator and the providers' billing: the tier is selected by the
// request's TOTAL prompt size (uncached input + cache reads + cache writes;
// for OpenAI that is exactly the reported InputTokens), the threshold is
// strict (>, not >=), and once exceeded the ENTIRE request — every input,
// cache, and output token — bills at the tier's rates, not just the excess.
// A component upstream leaves untiered inherits its base rate — the base of
// the service tier being priced, never another service tier's.
//
// # Price multipliers — fast mode, pinned geo, data residency
//
// Three request modes multiply the per-token rates; each is priced exactly
// using the published provider multipliers.
//
// Anthropic's fast mode (request speed:"fast") bills uncached input and
// output at the model's fast multiplier — 2× on claude-opus-5,
// claude-opus-5-5, claude-fable-5-2 and claude-mythos-5-2, the models the
// vendored snapshot fast-prices; Anthropic has since removed the mode from
// opus-4-6, opus-4-7 and opus-4-8, and LiteLLM dropped their factors (6× on
// the first two) with it — and Anthropic's pinned-region
// inference (usage.inference_geo, e.g. "us") at the model's geo multiplier
// (1.1×). The two compose multiplicatively; the geo multiplier also
// applies to cache reads and writes. A fast response on a model without fast pricing, a
// pinned geo without a factor, or an unrecognized Speed value fails to price:
// these premiums have reached 6×, so billing standard rates on a pricing-data
// lag is exactly the silent underbill this module exists to prevent. The
// unpinned geos "global" and "not_available" carry no premium.
//
// OpenAI's data residency (OpenAIUsage.DataResidency — "eu"/"us" when the
// request was served by eu./us.api.openai.com) bills EVERY component, cache
// reads included, at the model's regional-processing uplift (1.1× on the
// gpt-5.4/5.5 family). Unlike the response-asserted Anthropic modes,
// residency is a caller-stated transport fact that holds for every model
// while OpenAI publishes the uplift only for the models it regionally
// prices — so a model without an uplift for the region bills at standard
// rates rather than failing, matching LiteLLM.
//
// Fireworks has neither mode: it publishes no provider_specific_entry
// multipliers and no regional uplifts, so [FireworksUsage] carries no mode
// fields and every Fireworks response bills the model's listed rates.
//
// Multipliers scale the tier-resolved rates; tier selection itself is a
// pure function of token counts.
//
// # Hosted web search
//
// Provider-hosted web search bills a flat fee per search on top of the
// tokens: [ClaudeUsage.WebSearchRequests] takes Anthropic's
// usage.server_tool_use.web_search_requests, and
// [OpenAIUsage.WebSearchRequests] OpenAI's tool_usage.web_search.num_requests.
// Each prices at [Rates.WebSearch], and no fast, geo, residency, service or
// context tier scales it. Search results and search content already count as
// the response's input tokens.
//
// The fee is the provider's list price for its standard search tool, which
// this module owns rather than reading LiteLLM's per-model
// search_context_cost_per_query (absent for models the tool serves, and the
// retired preview tool's fee for others): $10 per 1,000 searches on every key
// whose litellm_provider is anthropic or openai. Every variant priced
// differently is explicit and fails to price usage reporting searches:
// gpt-4o-mini and gpt-4.1-mini, whose search content bills as a fixed
// 8,000-token block ([FixedBlockSearch]); keys other providers bill; and
// OpenAI's web_search_preview tool ([OpenAIUsage.WebSearchPreview]) on any
// model but the reviewed reasoning models OpenAI lists it on at the standard
// fee, where it prices at [Rates.WebSearchPreview]. A count of zero prices
// nothing, so a declared tool that ran no search is never charged.
//
// # Precision and rounding
//
// LiteLLM rates are tiny USD-per-token decimals, so a single token costs a
// fraction of an nls. Rates are parsed from their decimal literals into
// [math/big.Rat] (never through float64), multiplied by token counts, and
// summed in USD. Only the final total is converted to nls, ceiling-rounded.
// Ceiling at the total means many cheap tokens accumulate correctly instead
// of truncating to zero, and any non-zero usage costs at least 1 nls — never
// silently free.
//
// # Model names and providers
//
// Model ids are LiteLLM pricing keys, looked up directly (e.g.
// "claude-opus-4-8", "gpt-5.4", "codex-mini-latest"). Provider differences
// live in the KEY, not in code: the same vendor model bills differently per
// serving provider — "gpt-5.4" (OpenAI direct), "azure/gpt-5.4",
// "azure/us/gpt-5.4" (Azure US data zone, ~10% premium baked into the
// rates), "vertex_ai/claude-sonnet-4-5", or the AWS model id verbatim on
// Bedrock — and each is its own table entry.
//
// [ModelSelector] owns the key GRAMMAR for Anthropic and OpenAI models
// across direct, Bedrock, Vertex, Azure OpenAI, and Azure AI Foundry, plus
// Fireworks AI — which serves other vendors' open-weight models entirely
// (DeepSeek, Moonshot, MiniMax, Zhipu, Qwen).
// Key() resolves the provider's NATIVE id verbatim, or the VENDOR's
// canonical model name through the cloud's bespoke renaming scheme —
// Bedrock's vendor prefixes, artifact versions (-v1:0), geo profiles and
// aws-region key forms; Vertex's @date and @default; Azure's gpt-35
// spelling — so {Bedrock, "claude-sonnet-4-5-20250929"} selects
// "anthropic.claude-sonnet-4-5-20250929-v1:0" and
// {Bedrock, "claude-sonnet-4-5", "us"} the us. inference profile.
// Resolution is deterministic and verified: never guessing (an undated name
// ambiguous across several dated variants fails), never falling back (a
// missing Azure region key fails rather than billing the cheaper global
// key), and never crossing providers (the resolved entry's own
// litellm_provider must match). Canonical names exist only for providers
// that RENAME what they serve; Fireworks does not, so its keys carry the
// caller's own model path verbatim and resolve by native id alone.
// TestSelectorCanonicalCoverage gates every data sync on the whole scheme:
// each cloud-served Anthropic/OpenAI key must remain selectable by its
// vendor name, and every Fireworks key by its model path. This module still owns no
// fuzzy alias layer: WHICH selectors a consumer bills is the consumer's
// policy, and the consumer should test that each of its selectors resolves
// — that test is the guarantee that a data sync can't silently drop a model
// it depends on. A model prices only if LiteLLM lists positive input and
// output rates for it — entries without pricing (or with zero rates) return
// ok=false.
//
// # Consumer customization layer
//
// [Table] extends the embedded snapshot with consumer-declared overrides:
// model aliases and per-model rate overrides (overwrite or remove).
// Construct a [Table] with [New] and a [Config] that declares the
// overrides; the zero-value Table behaves identically to the package-level
// functions (no overrides). [Table.Cost] and [Table.RatesFor] mirror
// [Cost] and [RatesFor] with alias and override resolution.
// [NewFrom] applies the same [Config] to a [Snapshot] that [Parse] built
// from LiteLLM pricing bytes the caller fetched — for example the file at a
// newer BerriAI/litellm commit than [LiteLLMCommit] — and prices from those
// bytes alone; NewFrom of the vendored bytes is identical to New.
// [MustParseRat] is a convenience for declaring exact rates in [Config]
// literals. See the [Config] type doc for the override mechanisms and
// [New] for the construction-time validation contract.
//
// The two override primitives:
//
//   - Overwrite: Overrides[key] = &rates replaces the model's rates
//     wholesale. The caller controls the tier structure directly — omit
//     [Rates].Tiers for flat pricing, include them for context-window
//     tiers. The override applies at the standard service tier only.
//   - Remove: Overrides[key] = nil suppresses the model — [Table.Cost]
//     and [Table.RatesFor] return ok=false for it.
//
// # Vendored data
//
// model_prices_and_context_window.json is embedded byte-identical from
// BerriAI/litellm (MIT; see THIRD_PARTY_LICENSES) at the commit pinned in
// VENDORED_FROM ([LiteLLMCommit]). A daily GitHub Actions workflow re-vendors it
// and opens a PR; the validation gate (go test: schema parse, table
// invariants, data canaries) fails that PR if upstream restructures the
// pricing schema or drops the canary models, and cmd/pricediff holds any
// change to a published list price for human approval. Merges to main are auto-tagged with the next
// patch version so consumers get a real Go module tag — and consumers'
// resolution tests catch dropped models when they bump.
//
// # Azure rate backfill
//
// LiteLLM's vendored data leaves cache-rate fields null on some Azure OpenAI
// entries while their OpenAI direct-API twins have them populated. A null is
// not a $0 bill but a refusal to price, so every gap is Azure traffic that
// would otherwise fail to cost. At table-construction time, the module
// backfills nil rate fields in Azure entries (litellm_provider "azure") from
// the corresponding OpenAI twin — the key found by stripping the "azure/"
// prefix and any data-zone segment ("us/", "eu/"). The backfill covers base
// rates and context-window tiers at every service tier the Azure entry
// defines, and it never overwrites a rate the Azure entry already has.
//
// The twin's rate is a floor, not parity: where Azure publishes its own it
// charges its own input rate — data-zone entries carry a ~10% premium — and
// the same 1.25× cache-write ratio on top of it, so an inherited rate
// under-states a premium zone by that margin. Prices Azure publishes always
// win; the backfill only fills what upstream left null. It lives in code so
// it survives re-vendoring automatically.
package llmcost
