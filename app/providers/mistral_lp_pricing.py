"""Mistral La Plateforme — static pricing map + token weighting.

Model prices (USD per token, from mistral.ai/pricing):
- mistral-large-latest: $2.00/$6.00 per M = 0.000002 / 0.000006 USD/token
- mistral-small-latest: $0.20/$0.60 per M = 0.0000002 / 0.0000006 USD/token
- mistral-medium-latest: $0.40/$2.00 per M
- pixtral-large-latest: $2.00/$6.00 per M (premium vision)
- ministral-3b-latest: $0.04/$0.04 per M
- ministral-8b-latest: $0.10/$0.10 per M
- codestral-latest: $0.30/$0.90 per M (code)

Anchor for token weighting (same as ovh_pricing):
    Mistral-Small output via OVH = $0.31/M = factor 1.0

So mistral-large ($6.00 output) weighs ~19.4: a client consumes 19.4 times as
many virtual tokens per output token as with OVH Mistral-Small, mirroring the
real cost. Clients must request the premium aliases explicitly
(`report_premium`, `report_structure`).
"""

from __future__ import annotations

from typing import Final

# Prices in USD per single token.
MISTRAL_LP_PRICING_USD: Final[dict[str, dict[str, float]]] = {
    "mistral-large-latest": {
        "prompt": 0.000002, "completion": 0.000006,
        "image": 0.0, "request": 0.0,
    },
    "mistral-large-2407": {
        "prompt": 0.000002, "completion": 0.000006,
        "image": 0.0, "request": 0.0,
    },
    "mistral-medium-latest": {
        "prompt": 0.0000004, "completion": 0.000002,
        "image": 0.0, "request": 0.0,
    },
    "mistral-small-latest": {
        "prompt": 0.0000002, "completion": 0.0000006,
        "image": 0.0, "request": 0.0,
    },
    "ministral-3b-latest": {
        "prompt": 0.00000004, "completion": 0.00000004,
        "image": 0.0, "request": 0.0,
    },
    "ministral-8b-latest": {
        "prompt": 0.0000001, "completion": 0.0000001,
        "image": 0.0, "request": 0.0,
    },
    "codestral-latest": {
        "prompt": 0.0000003, "completion": 0.0000009,
        "image": 0.0, "request": 0.0,
    },
    "pixtral-large-latest": {
        "prompt": 0.000002, "completion": 0.000006,
        "image": 0.0, "request": 0.0,
    },
    # Image generation via the `image_generation` tool (FLUX, EU) — pseudo model for
    # /v1/images/generations (app/providers/image_backends.py). List price about
    # $100 per 1000 images; the orchestration tokens of the agent model are not
    # included. Check against your invoice.
    "mistral-image-generation": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.10, "request": 0.0,
    },
}


# Mistral has versioned and unversioned model names.
# Normalisation: everything → the "-latest" spelling of the pricing map.
MISTRAL_LP_PRICING_MODEL_ALIASES: Final[dict[str, str]] = {
    "mistral-large": "mistral-large-latest",
    "mistral-medium": "mistral-medium-latest",
    "mistral-small": "mistral-small-latest",
    "ministral-3b": "ministral-3b-latest",
    "ministral-8b": "ministral-8b-latest",
    "codestral": "codestral-latest",
    "pixtral-large": "pixtral-large-latest",
}


def resolve_pricing_model(model: str) -> str:
    """Normalise a model name to a pricing map key.

    Accepts:
    - `"mistral-large-latest"` (canonical)
    - `"mistral-large"` (alias → canonical)
    - `"Mistral-Large"` (case-insensitive)
    """
    if not model:
        return ""
    normalized = model.strip()
    if normalized in MISTRAL_LP_PRICING_USD:
        return normalized
    lower = normalized.lower()
    return MISTRAL_LP_PRICING_MODEL_ALIASES.get(lower, lower)


# Anchor = OVH Mistral-Small completion (0.31 USD/M), same as ovh_pricing so that
# token weights compare across providers.
_ANCHOR_USD_PER_TOKEN: Final[float] = 0.00000031

MISTRAL_LP_TOKEN_WEIGHT: Final[dict[str, float]] = {
    # large = 6.00/0.31 ≈ 19.4 — Premium-Anker
    "mistral-large-latest": 19.4,
    "mistral-large-2407": 19.4,
    # medium = 2.00/0.31 ≈ 6.5
    "mistral-medium-latest": 6.5,
    # small = 0.60/0.31 ≈ 1.9 (a bit more expensive than OVH Mistral-Small)
    "mistral-small-latest": 1.9,
    # Tiny-Tier (Mini-Modelle): unter Anker, billig
    "ministral-3b-latest": 0.15,
    "ministral-8b-latest": 0.35,
    # Codestral: spezialisiert, mittlere Stufe
    "codestral-latest": 2.9,
    # Pixtral = Mistral-Large multimodal, gleicher Preis
    "pixtral-large-latest": 19.4,
}


def billable_tokens(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> int:
    """Weighted tokens for quota tracking (Mistral path).

    Anchor = OVH Mistral-Small (1.0). Mistral Large = 19.4× per token, expensive on
    purpose so that clients notice.

    Unknown models: weight = 5.0 (conservative: Mistral is premium-priced, no free
    lunch by default).
    """
    pricing_model = resolve_pricing_model(model)
    weight = MISTRAL_LP_TOKEN_WEIGHT.get(pricing_model, 5.0)
    weighted = (prompt_tokens + completion_tokens) * weight
    if weighted <= 0:
        return 0
    return int(round(weighted))


def cost_usd(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    n_images: int = 0,
) -> float:
    """Reale Kosten in USD (Tokens + Bild-Achse)."""
    pricing_model = resolve_pricing_model(model)
    pricing = MISTRAL_LP_PRICING_USD.get(pricing_model)
    if not pricing:
        return 0.0
    return (
        prompt_tokens * pricing["prompt"]
        + completion_tokens * pricing["completion"]
        + n_images * pricing["image"]
    )


def is_priced(model: str) -> bool:
    """True if the model is in the pricing map."""
    return resolve_pricing_model(model) in MISTRAL_LP_PRICING_USD


__all__ = [
    "MISTRAL_LP_PRICING_USD",
    "MISTRAL_LP_PRICING_MODEL_ALIASES",
    "MISTRAL_LP_TOKEN_WEIGHT",
    "billable_tokens",
    "cost_usd",
    "is_priced",
    "resolve_pricing_model",
]
