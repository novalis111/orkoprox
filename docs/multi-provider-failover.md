# Multi-provider failover (OVH to a configurable secondary provider)

If the primary provider has an outage, every tier that only lists that provider in
its fallback chain fails with it. orkoprox can fail over to a second provider and
model per tier, and accounts cost and tokens for the provider actually used.

## Building blocks

| Block | Where |
|---|---|
| Provider abstraction (OpenAI compatible, extensible) | `app/providers/openai_compatible.py`, `CUSTOM_PROVIDERS` |
| Fallback chain per route | `router._fallback_chain_for_route`, `config.fallback_provider_list_for_route` |
| Circuit breaker / cooldown (per scope and error type) | `router._start_cooldown`, `_is_cooling_down`, `_cooldown_seconds_for` |
| Retry with capped exponential backoff | `router._run_with_retry`, `provider_retry_backoff_*` |
| Capability matching (vision/tools/stream) | `router._provider_missing_capabilities`, `_model_missing_capabilities` |
| Provider-specific pricing and token weighting | `app/providers/ovh_pricing.py`, `app/providers/mistral_lp_pricing.py` |
| Billing for the provider and model actually used | `token_metering.record_usage` |

The router returns the provider and model **actually used** (after failover) to
`main.py`, which passes exactly these to `metering_service.record_usage()`. Cost
and token accounting therefore stays provider-correct during a failover, as long
as the fallback model is known to a pricing map (for example
`mistral-large-latest` or `mistral-small-latest`).

## 1. Enable cross-provider fallback

The default chains list only the primary provider (`ovh`), so there is no real
cross-provider failover until you add a second target per tier:

```
FALLBACK_PROVIDERS_CHAT=ovh,mistral_lp
FALLBACK_PROVIDERS_REASON=ovh,mistral_lp
```

## 2. Map tiers to fallback models (`MODEL_ALIAS_FALLBACK_<TIER>`)

Without a mapping the secondary provider serves its default model
(`MISTRAL_LP_DEFAULT_MODEL`), so a `reason` request would drop to a small model.
Set an explicit `provider/model` target per tier or task alias:

```
MODEL_ALIAS_FALLBACK_CHAT=mistral_lp/mistral-small-latest
MODEL_ALIAS_FALLBACK_REASON=mistral_lp/mistral-large-latest
MODEL_ALIAS_FALLBACK_XHIGH=mistral_lp/mistral-large-latest
```

`_model_for_candidate` resolves the cross-provider case in this order:

1. `MODEL_ALIAS_FALLBACK_<route_key>`, if set and its provider prefix matches the
   candidate provider.
2. Otherwise the default model of the provider.

The mapping follows the `model_alias_*` convention, so it can be hot reloaded via
the policy file (`[aliases] fallback_reason = "..."`).

## 3. Cooldown tuning

The default `PROVIDER_COOLDOWN_SECONDS=5` is tuned for a single provider. With a
real secondary, a longer primary cooldown keeps a flapping primary from being
pulled back while traffic runs cleanly on the secondary.

## Recovery

The cooldown is time based. Once it has passed, the primary (index 0 of the chain)
is the first candidate of every request again. There is no sticky "we are on the
secondary" state.

## Quickstart

```bash
# 1. Key of the secondary provider
MISTRAL_LP_API_KEY=...

# 2. Cross-provider fallback per tier
FALLBACK_PROVIDERS_CHAT=ovh,mistral_lp
FALLBACK_PROVIDERS_REASON=ovh,mistral_lp
FALLBACK_PROVIDERS_XHIGH=ovh,mistral_lp
FALLBACK_PROVIDERS_LONG_CONTEXT=ovh,mistral_lp

# 3. Fallback models per tier (otherwise the provider default)
MODEL_ALIAS_FALLBACK_CHAT=mistral_lp/mistral-small-latest
MODEL_ALIAS_FALLBACK_REASON=mistral_lp/mistral-large-latest
MODEL_ALIAS_FALLBACK_XHIGH=mistral_lp/mistral-large-latest
MODEL_ALIAS_FALLBACK_LONG_CONTEXT=mistral_lp/mistral-large-latest

# 4. Optional, recommended for failover: longer primary cooldown
PROVIDER_COOLDOWN_SECONDS=30
```

Any provider works, not only Mistral: every OpenAI-compatible backend registered
through `CUSTOM_PROVIDERS` can be a `FALLBACK_PROVIDERS_*` target and a
`MODEL_ALIAS_FALLBACK_*` prefix. For correct billing the target model must be in a
pricing map; otherwise the call is tracked with zero cost (tokens are still
counted).
