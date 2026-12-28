"""Tests of the OVH pricing of Qwen3.5-397B-A17B and Qwen3.6-27B in
OVH_MODEL_PRICING_USD and MODEL_TOKEN_WEIGHT (see app/providers/ovh_pricing.py).
"""

from __future__ import annotations

import pytest

from app.providers.ovh_pricing import (
    MODEL_TOKEN_WEIGHT,
    cost_usd,
    is_priced,
)


def test_cost_usd_qwen35_397b_a17b_matches_ovh_rate():
    # Qwen3.5-397B-A17B: $0.71/M prompt + $4.25/M completion
    cost = cost_usd("Qwen3.5-397B-A17B", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == pytest.approx(0.71 + 4.25, abs=1e-6)


def test_cost_usd_qwen36_27b_matches_ovh_rate():
    # Qwen3.6-27B: $0.47/M prompt + $3.19/M completion
    cost = cost_usd("Qwen3.6-27B", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == pytest.approx(0.47 + 3.19, abs=1e-6)


def test_is_priced_true_for_new_qwen_models():
    assert is_priced("Qwen3.5-397B-A17B")
    assert is_priced("Qwen3.6-27B")


def test_new_qwen_models_have_token_weight_above_anchor():
    """Both are more expensive than the Mistral-Small anchor (1.0), so they need an
    explicit weight entry > 1.0.
    """
    assert "Qwen3.5-397B-A17B" in MODEL_TOKEN_WEIGHT
    assert "Qwen3.6-27B" in MODEL_TOKEN_WEIGHT
    assert MODEL_TOKEN_WEIGHT["Qwen3.5-397B-A17B"] > 1.0
    assert MODEL_TOKEN_WEIGHT["Qwen3.6-27B"] > 1.0
