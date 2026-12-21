package listprice

import (
	"math/big"

	"github.com/prassoai/llmcost"
)

// published is the curated set of models sold by name, in the order the
// price page lists them. An entry whose key the vendored data no longer
// prices drops out of the book: it has no list price, so [Priceable] refuses
// it. The daily sync classifies that as published-removed and waits for a
// human to approve it (cmd/pricediff).
var published = []model{
	{"claude-opus-5-6", "claude-opus-5-6", llmcost.ProviderAnthropic},
	{"claude-sonnet-5-6", "claude-sonnet-5-6", llmcost.ProviderAnthropic},
	{"claude-opus-5-5", "claude-opus-5-5", llmcost.ProviderAnthropic},
	{"claude-sonnet-5-5", "claude-sonnet-5-5", llmcost.ProviderAnthropic},
	{"claude-haiku-5-5", "claude-haiku-5-5", llmcost.ProviderAnthropic},
	{"claude-fable-5-1", "claude-fable-5-1", llmcost.ProviderAnthropic},
	{"claude-fable-5", "claude-fable-5", llmcost.ProviderAnthropic},
	{"claude-opus-5", "claude-opus-5", llmcost.ProviderAnthropic},
	{"claude-opus-4-8", "claude-opus-4-8", llmcost.ProviderAnthropic},
	{"claude-opus-4-6", "claude-opus-4-6", llmcost.ProviderAnthropic},
	{"claude-sonnet-4-6", "claude-sonnet-4-6", llmcost.ProviderAnthropic},
	{"claude-sonnet-4-5", "claude-sonnet-4-5", llmcost.ProviderAnthropic},
	{"gpt-6.3-astra", "gpt-6.3-astra", llmcost.ProviderOpenAI},
	{"gpt-6.2-astra", "gpt-6.2-astra", llmcost.ProviderOpenAI},
	{"gpt-6.2-astra-law", "gpt-6.2-astra-law", llmcost.ProviderOpenAI},
	{"gpt-6.2-sol", "gpt-6.2-sol", llmcost.ProviderOpenAI},
	{"gpt-6.1-sol", "gpt-6.1-sol", llmcost.ProviderOpenAI},
	{"gpt-6-astra", "gpt-6-astra", llmcost.ProviderOpenAI},
	{"gpt-6-sol", "gpt-6-sol", llmcost.ProviderOpenAI},
	{"gpt-6-luna", "gpt-6-luna", llmcost.ProviderOpenAI},
	{"gpt-5.6-sol", "gpt-5.6-sol", llmcost.ProviderOpenAI},
	{"gpt-5.6-terra", "gpt-5.6-terra", llmcost.ProviderOpenAI},
	{"gpt-5.6-luna", "gpt-5.6-luna", llmcost.ProviderOpenAI},
	{"gpt-5.5", "gpt-5.5", llmcost.ProviderOpenAI},
	{"gpt-5.4", "gpt-5.4", llmcost.ProviderOpenAI},
	{"gpt-5.4-mini", "gpt-5.4-mini", llmcost.ProviderOpenAI},
	{"gpt-5.3-codex", "gpt-5.3-codex", llmcost.ProviderOpenAI},
	{"gpt-5.2", "gpt-5.2", llmcost.ProviderOpenAI},
	{"gpt-live-1.1", "gpt-live-1.1", llmcost.ProviderOpenAI},
	{"gpt-live-1", "gpt-live-1", llmcost.ProviderOpenAI},
}

// overrides restate rates, keyed by llmcost key. Every entry makes a price
// that no data sync can correct, so each must say why the snapshot is wrong
// and carry a test that fails once it no longer is.
//
// GPT-Live: OpenAI bills a voice session per second at $0.05 a minute active
// and $0.02 a minute in standby (https://developers.openai.com/api/docs/pricing).
// LiteLLM lists only the active rate, and only as a rounded decimal
// (0.000833333333333), so both rates are restated exactly.
// TestGPTLiveOverrideStillNeeded fails once LiteLLM publishes a standby rate.
var overrides = map[string]override{
	"gpt-live-1":   gptLive,
	"gpt-live-1.1": gptLive,
}

var gptLive = override{provider: llmcost.ProviderOpenAI, rates: llmcost.Rates{
	PerSecond:        big.NewRat(5, 100*60), // $0.05 / minute
	PerStandbySecond: big.NewRat(2, 100*60), // $0.02 / minute
}}

var std = newBook(published, overrides)
