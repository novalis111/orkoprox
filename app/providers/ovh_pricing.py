"""OVH AI Endpoints — static pricing map + cost calculation.

Data from `GET /v1/models` (readable anonymously) plus audio pricing
(`audio_seconds` axis) from OVH invoices.

Internal prices are in **USD per unit** (token or audio second). OVH bills in
EUR; header output converts with the static USD_TO_EUR value.

IMPORTANT — OVH API inconsistency for audio:
`/v1/models` shows `prompt=0, completion=0` for Whisper, but invoices list a
separate axis `whisper-large-v3-turbo-seconds` at ~0.0000199 EUR/s. Audio prices
therefore cannot be derived from the models API; they are maintained here by
hand and corrected against invoices.

`scripts/ovh_modell_drift.py` compares names and token prices with `/v1/models`
(`--fix-vorschlag` prints the diff). Audio prices must be maintained separately
in `OVH_AUDIO_PRICING_USD` from the monthly invoice.

Pricing schema:
- prompt:              USD/token (input)
- completion:          USD/token (output)
- image:               USD/image
- request:             USD/request
- audio_seconds:       USD/audio second (Whisper ONLY, not in /v1/models)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from threading import Lock
from typing import Final

from app.providers.ovh_catalog import find_deprecated_model

logger = logging.getLogger(__name__)
_unpriced_warning_lock = Lock()
_warned_unpriced_models: set[str] = set()

# Prices: USD per single token (or per image for `image` cost models), i.e.
# $/1e6 "per 1M tokens". Example: prompt=0.00000014 USD/token = $0.14/M tokens.
OVH_MODEL_PRICING_USD: Final[dict[str, dict[str, float]]] = {
    # Added to the OVH catalog 2026-12-14
    "Olala-v1.0-mini-7A1B": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "Olala-v1.0-summarise": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "Olala-v1.0-translate": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "clef-flash": {
        "prompt": 0.00000004, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "gemma-4-26b-a4b": {
        "prompt": 0.0000001, "completion": 0.00000041,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "laguna-xs-2.1": {
        "prompt": 0.00000006, "completion": 0.00000012,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "nemotron3-nano-30b": {
        "prompt": 0.00000006, "completion": 0.00000023,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "nemotron3-omni-30b": {
        "prompt": 0.00000019, "completion": 0.00000057,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "qwen3.6-35b-a3b": {
        "prompt": 0.0000002, "completion": 0.00000133,
        "image": 0.0, "request": 0.0,
    },
    # Added to the OVH catalog 2026-12-14
    "solaria-3": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "Mistral-Small-3.2-24B-Instruct-2506": {
        "prompt": 0.0000001, "completion": 0.00000031,
        "image": 0.0, "request": 0.0,
    },
    "Meta-Llama-3_3-70B-Instruct": {
        "prompt": 0.00000074, "completion": 0.00000074,
        "image": 0.0, "request": 0.0,
    },
    "Qwen3.5-9B": {
        "prompt": 0.00000012, "completion": 0.00000018,
        "image": 0.0, "request": 0.0,
    },
    # Qwen3.5-397B-A17B: $0.71/M prompt + $4.25/M completion.
    "Qwen3.5-397B-A17B": {
        "prompt": 0.00000071, "completion": 0.00000425,
        "image": 0.0, "request": 0.0,
    },
    # 2026-07-19 nachgepflegt. Qwen3.6-27B: $0.47/M prompt + $3.19/M completion.
    "Qwen3.6-27B": {
        "prompt": 0.00000047, "completion": 0.00000319,
        "image": 0.0, "request": 0.0,
    },
    # Qwen3.8-27B is the equally priced successor of Qwen3.6-27B: $0.47/M prompt +
    # $3.19/M completion at 262k context. Listed even without an alias, because an
    # unknown model has no price and its calls could not be costed.
    "Qwen3.8-27B": {
        "prompt": 0.00000047, "completion": 0.00000319,
        "image": 0.0, "request": 0.0,
    },
    "Qwen2.5-VL-72B-Instruct": {
        "prompt": 0.00000101, "completion": 0.00000101,
        "image": 0.0, "request": 0.0,
    },
    # 2026-11-27 (OVH EOL migration, live catalog GET /v1/models): new alias targets.
    # qwen3-vl-30b-a3b = vision_x (Nachfolger Qwen2.5-VL-72B), 32k ctx.
    "qwen3-vl-30b-a3b": {
        "prompt": 0.00000015, "completion": 0.00000058,
        "image": 0.0, "request": 0.0,
    },
    # DeepSeek-V4.1-Flash-1017 = xhigh + report (Nachfolger Llama-3.3-70B), 1M ctx.
    "DeepSeek-V4.1-Flash-1017": {
        "prompt": 0.00000031, "completion": 0.00000125,
        "image": 0.0, "request": 0.0,
    },
    "gpt-oss-20b": {
        "prompt": 0.00000005, "completion": 0.00000018,
        "image": 0.0, "request": 0.0,
    },
    "gpt-oss-120b": {
        "prompt": 0.00000009, "completion": 0.00000047,
        "image": 0.0, "request": 0.0,
    },
    # Embeddings
    "bge-m3": {
        "prompt": 0.00000001, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "bge-multilingual-gemma2": {
        "prompt": 0.00000001, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "Qwen3-Embedding-8B": {
        "prompt": 0.00000012, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Guard models: free at OVH until 2026-12-09, billed from 2026-12-10. The new
    # price is NOT here but dated in OVH_ANNOUNCED_PRICES (below), so today's zero
    # stays true and flips on the date without a deploy. A number entered here would
    # bill the guards before the date.
    "Qwen3Guard-Gen-8B": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "Qwen3Guard-Gen-0.6B": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Whisper: audio pricing lives in OVH_AUDIO_PRICING_USD (separate axis, not in
    # /v1/models). Token fields are 0 because Whisper bills no tokens. Callers MUST
    # use audio_cost_usd().
    "whisper-large-v3-turbo": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "whisper-large-v3": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Text-to-speech (NVIDIA Riva): live price 0. No alias, not a chat model.
    "nvr-tts-de-de": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "nvr-tts-en-us": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "nvr-tts-es-es": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "nvr-tts-it-it": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Image generation: currently free (SDXL).
    "stable-diffusion-xl-base-v10": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "stabilityai/stable-diffusion-xl-base-1.0": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "ppl": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
}


@dataclass(frozen=True)
class AnnouncedPrice:
    """A price change announced by OVH with an effective date.

    Prices in USD per 1M tokens — the unit of the live catalog, so the drift check
    compares without currency conversion. Applies from ``effective_from``
    (inclusive); before that the entry in ``OVH_MODEL_PRICING_USD`` applies.
    """

    effective_from: date
    prompt_usd_per_m: float
    completion_usd_per_m: float
    source: str


# Announced price changes. ``effective_pricing()`` overlays the static table with
# them: a call BEFORE the date uses the old (true) price, one after it the new
# one; no deploy needed on the date.
#
# Qwen3Guard (GET /v1/models, currency_unit USD): 0.6B prompt 0.01, 8B prompt 0.12
# USD per 1M tokens, completion 0 for both.
_GUARD_PRICE_SOURCE: Final[str] = (
    "OVH GET /v1/models, gemessen 2026-12-27; Stichtag laut OVH-Mail 2026-11-10"
)
OVH_ANNOUNCED_PRICES: Final[dict[str, AnnouncedPrice]] = {
    "Qwen3Guard-Gen-0.6B": AnnouncedPrice(date(2026, 12, 10), 0.01, 0.0, _GUARD_PRICE_SOURCE),
    "Qwen3Guard-Gen-8B": AnnouncedPrice(date(2026, 12, 10), 0.12, 0.0, _GUARD_PRICE_SOURCE),
}


def _today_utc() -> date:
    return datetime.now(UTC).date()


def effective_pricing(model: str, *, on: date | None = None) -> dict[str, float] | None:
    """Price row of the model on day ``on`` (default: today, UTC), None if unknown.

    Overlays ``OVH_MODEL_PRICING_USD`` with ``OVH_ANNOUNCED_PRICES`` once the date
    is reached.
    """
    pricing_model = resolve_pricing_model(model)
    base = OVH_MODEL_PRICING_USD.get(pricing_model)
    if base is None:
        return None
    announced = OVH_ANNOUNCED_PRICES.get(pricing_model)
    if announced is None or (on or _today_utc()) < announced.effective_from:
        return base
    return {
        **base,
        "prompt": announced.prompt_usd_per_m / 1_000_000,
        "completion": announced.completion_usd_per_m / 1_000_000,
    }


def effective_pricing_table(*, on: date | None = None) -> dict[str, dict[str, float]]:
    """The complete price table on day ``on`` (for the drift check)."""
    table: dict[str, dict[str, float]] = {}
    for name in OVH_MODEL_PRICING_USD:
        row = effective_pricing(name, on=on)
        if row is not None:
            table[name] = dict(row)
    return table


# Audio pricing (USD per audio second), derived from an OVH invoice:
#   whisper-large-v3-turbo: 503 s → 0.01 EUR
#                         ⇒ 0.0000199 EUR/s
#                         ⇒ ~0.0000216 USD/s (at 1 EUR = 1.087 USD)
# The sample for whisper-large-v3 was only 4 s (rounded 0.00 EUR); as a
# conservative estimate 4x turbo, since v3 benchmarks 3-5x slower than v3-turbo.
# Check against every invoice.
OVH_AUDIO_PRICING_USD: Final[dict[str, float]] = {
    "whisper-large-v3-turbo": 0.0000216,  # ~0.078 USD/h
    "whisper-large-v3": 0.0000864,        # ~0.311 USD/h (Schaetzwert 4x turbo)
}


# Pricing must not depend on whether the caller already went through the router:
# otherwise alias calls count tokens while `cost_micro_usd` stays 0.
OVH_PRICING_MODEL_ALIASES: Final[dict[str, str]] = {
    "xhigh": "DeepSeek-V4.1-Flash-1017",
    "high": "Mistral-Small-3.2-24B-Instruct-2506",
    "medium": "Mistral-Small-3.2-24B-Instruct-2506",
    "low": "Mistral-Small-3.2-24B-Instruct-2506",
    "classify": "Mistral-Small-3.2-24B-Instruct-2506",
    "extract": "Mistral-Small-3.2-24B-Instruct-2506",
    "compose": "Mistral-Small-3.2-24B-Instruct-2506",
    "chat": "Mistral-Small-3.2-24B-Instruct-2506",
    "reason": "gpt-oss-120b",
    "report": "DeepSeek-V4.1-Flash-1017",
    "ocr": "qwen3-vl-30b-a3b",
    "vision": "qwen3-vl-30b-a3b",
    "vision_x": "qwen3-vl-30b-a3b",
    "image": "stable-diffusion-xl-base-v10",
    "voice": "whisper-large-v3-turbo",
    "voice_hq": "whisper-large-v3",
    "reason_lite": "gpt-oss-20b",
    "long_context": "Qwen3.5-9B",
    "reason_mid": "gpt-oss-120b",
}


def resolve_pricing_model(model: str) -> str:
    """Normalize proxy aliases/provider-prefixed IDs to OVH pricing IDs."""
    normalized = (model or "").strip()
    if "/" in normalized:
        maybe_prefix, maybe_model = normalized.split("/", 1)
        if maybe_prefix.lower() == "ovh":
            normalized = maybe_model
    resolved = OVH_PRICING_MODEL_ALIASES.get(normalized.lower(), normalized)
    # Models removed at OVH are redirected to their successor by the router; the
    # successor is billed (instead of "unknown" -> None).
    retired = find_deprecated_model(resolved)
    return retired.successor if retired is not None else resolved


def _warn_unpriced_model_once(model: str) -> None:
    """Warn once per normalized model without interrupting proxy requests."""
    with _unpriced_warning_lock:
        if model in _warned_unpriced_models:
            return
        _warned_unpriced_models.add(model)
    logger.warning("Preis fuer Modell %s unbekannt — Kosten nicht messbar", model)

# FX conversion USD → EUR. Conservative static value; ±5% is acceptable because
# token metering is internal, not billing.
USD_TO_EUR: Final[float] = 0.92


def cost_usd(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    *,
    n_images: int = 0,
    n_requests: int = 1,
    on: date | None = None,
) -> float | None:
    """Compute the OVH cost in USD of an inference call.

    Covers all four cost axes (prompt, completion, image, request). image and
    request are mostly 0 at OVH today.

    Args:
        model: OVH model id (e.g. "Mistral-Small-3.2-24B-Instruct-2506").
        prompt_tokens: input tokens (default 0).
        completion_tokens: output tokens (default 0).
        n_images: number of generated images (default 0).
        n_requests: number of requests (default 1), times the `request` cost.
        on: reference date for announced price changes (default today, UTC).

    Returns:
        Total cost in USD. Unknown model → None (no hard fail, but clearly distinct
        from a real price of zero).
    """
    pricing_model = resolve_pricing_model(model)
    if not is_priced(pricing_model):
        _warn_unpriced_model_once(pricing_model)
        return None
    pricing = effective_pricing(pricing_model, on=on)
    if pricing is None:
        _warn_unpriced_model_once(pricing_model)
        return None
    return (
        prompt_tokens * pricing["prompt"]
        + completion_tokens * pricing["completion"]
        + n_images * pricing.get("image", 0.0)
        + n_requests * pricing.get("request", 0.0)
    )


def cost_eur(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    *,
    n_images: int = 0,
    n_requests: int = 1,
    on: date | None = None,
) -> float | None:
    """USD-Cost in EUR konvertiert."""
    usd = cost_usd(
        model,
        prompt_tokens,
        completion_tokens,
        n_images=n_images,
        n_requests=n_requests,
        on=on,
    )
    return None if usd is None else usd * USD_TO_EUR


def audio_cost_usd(model: str, duration_seconds: float) -> float:
    """OVH cost in USD of a Whisper transcription (audio_seconds axis).

    Audio pricing is not in /v1/models; the source is the OVH invoice. Callers (e.g.
    the transcriptions endpoint) must use this instead of cost_usd(), because the
    prompt/completion fields are always 0 for Whisper.

    Args:
        model: Whisper model id.
        duration_seconds: audio length in seconds (`data.duration` of the OVH
                          verbose_json response).

    Returns:
        Cost in USD. Unknown model → 0.0.
    """
    pricing_model = resolve_pricing_model(model)
    rate = OVH_AUDIO_PRICING_USD.get(pricing_model)
    if rate is None or duration_seconds <= 0:
        return 0.0
    return float(duration_seconds) * rate


def audio_cost_eur(model: str, duration_seconds: float) -> float:
    """Audio-Cost in EUR."""
    return audio_cost_usd(model, duration_seconds) * USD_TO_EUR


def is_priced(model: str) -> bool:
    """True if an explicit price is stored for the model."""
    pricing_model = resolve_pricing_model(model)
    return pricing_model in OVH_MODEL_PRICING_USD or pricing_model in OVH_AUDIO_PRICING_USD


# ---------------------------------------------------------------------------
# Token weighting
# ---------------------------------------------------------------------------
# Tenant quota is counted in "virtual tokens". Anchor = Mistral-Small completion
# (0.31 USD/M = factor 1.0). More expensive models consume proportionally more of
# the budget; header format and limits stay the same, so clients need no change.
#
# Heuristic: weight = max(prompt_per_token, completion_per_token) / 0.31e-6.
# Audio: USD/s / 0.31e-6 = virtual tokens/s.
# Free models (SDXL): 0.0, they do not consume quota.
# Guard models: 0.0 until 2026-12-09, then derived from OVH_ANNOUNCED_PRICES
# (token_weight()); the table below only holds the state before that date.

_ANCHOR_USD_PER_TOKEN: Final[float] = 0.00000031  # Mistral-Small Completion = 0.31 USD/M

MODEL_TOKEN_WEIGHT: Final[dict[str, float]] = {
    "Mistral-Nemo-Instruct-2407": 0.5,
    "Mistral-Small-3.2-24B-Instruct-2506": 1.0,  # Anker
    "Meta-Llama-3_3-70B-Instruct": 2.4,
    "Qwen3.5-9B": 0.6,
    "Qwen3.5-397B-A17B": 13.71,  # 2026-07-19: max(0.71,4.25)/M / 0.31 Anker
    "Qwen3.6-27B": 10.29,  # 2026-07-19: max(0.47,3.19)/M / 0.31 Anker
    "Qwen3.8-27B": 10.29,  # same price as 3.6 -> same weight
    "Qwen2.5-VL-72B-Instruct": 3.3,
    "qwen3-vl-30b-a3b": 1.87,  # 2026-11-27: max(0.15,0.58)/M / 0.31 Anker
    "DeepSeek-V4.1-Flash-1017": 4.03,  # 2026-11-27: max(0.31,1.25)/M / 0.31 Anker
    "gpt-oss-20b": 0.6,
    "gpt-oss-120b": 1.5,
    "bge-m3": 0.05,
    "bge-multilingual-gemma2": 0.05,
    "Qwen3-Embedding-8B": 0.4,
    # Guard: state before 2026-12-10 (free); afterwards token_weight() -> OVH_ANNOUNCED_PRICES
    "Qwen3Guard-Gen-0.6B": 0.0,
    "Qwen3Guard-Gen-8B": 0.0,
    # Free
    "stable-diffusion-xl-base-v10": 0.0,
    "stabilityai/stable-diffusion-xl-base-1.0": 0.0,
}

# Virtual tokens per audio second = (USD/s) / (USD/token anchor).
#   turbo: 0.0000216 / 0.00000031 ≈ 69.7 vTokens/s
#   v3-full: 0.0000864 / 0.00000031 ≈ 278.7 vTokens/s
# 1 min of turbo ≈ 4,181 vTokens, 1 h ≈ 250,838 vTokens (about 0.072 EUR, the
# cost of ~250k Mistral-Small output tokens).
AUDIO_TOKEN_WEIGHT_PER_SEC: Final[dict[str, float]] = {
    "whisper-large-v3-turbo": 69.7,
    "whisper-large-v3": 278.7,
}


def token_weight(model: str, *, on: date | None = None) -> float:
    """Quota weight of the model on day ``on`` (default today, UTC).

    Static weight from ``MODEL_TOKEN_WEIGHT``. It is derived from the price —
    max(prompt, completion) / anchor — from the date of an announced price change
    (``OVH_ANNOUNCED_PRICES``) and for priced models without a table entry. Unknown
    models and models with catalog price 0 and no entry: 1.0 (conservative; 0 does
    not mean "free" for audio).
    """
    pricing_model = resolve_pricing_model(model)
    announced = OVH_ANNOUNCED_PRICES.get(pricing_model)
    repriced = announced is not None and (on or _today_utc()) >= announced.effective_from
    if not repriced and pricing_model in MODEL_TOKEN_WEIGHT:
        return MODEL_TOKEN_WEIGHT[pricing_model]
    pricing = effective_pricing(pricing_model, on=on)
    price = max(pricing["prompt"], pricing["completion"]) if pricing is not None else 0.0
    return price / _ANCHOR_USD_PER_TOKEN if price > 0 else 1.0


def billable_tokens(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    audio_seconds: float = 0.0,
    *,
    on: date | None = None,
) -> int:
    """Weighted tokens for quota tracking.

    The tenant still sees tokens, but more expensive models consume proportionally
    more of the budget. Anchor = Mistral-Small (1.0). Llama-70B = 2.4×,
    Qwen2.5-VL = 3.3×, Whisper-turbo = 69.7/s, free models (SDXL, guard before
    2026-12-10) = 0×.

    Unknown models: weight=1.0 (conservative, so a new OVH entry does not silently
    bypass the budget).

    Args:
        model: model id (original, NOT the resolved OpenAI-compat id).
        prompt_tokens: input tokens.
        completion_tokens: output tokens.
        audio_seconds: audio length for Whisper calls.

    Returns:
        Weighted (virtual) token count, at least 0. Free models without audio: 0.
    """
    pricing_model = resolve_pricing_model(model)
    w = token_weight(pricing_model, on=on)
    audio_w = AUDIO_TOKEN_WEIGHT_PER_SEC.get(pricing_model, 0.0)
    weighted = (prompt_tokens + completion_tokens) * w + audio_seconds * audio_w
    if weighted <= 0:
        return 0
    return int(round(weighted))


__all__ = [
    "AUDIO_TOKEN_WEIGHT_PER_SEC",
    "MODEL_TOKEN_WEIGHT",
    "OVH_ANNOUNCED_PRICES",
    "OVH_AUDIO_PRICING_USD",
    "OVH_MODEL_PRICING_USD",
    "OVH_PRICING_MODEL_ALIASES",
    "USD_TO_EUR",
    "AnnouncedPrice",
    "audio_cost_eur",
    "audio_cost_usd",
    "billable_tokens",
    "cost_eur",
    "cost_usd",
    "effective_pricing",
    "effective_pricing_table",
    "is_priced",
    "resolve_pricing_model",
    "token_weight",
]
