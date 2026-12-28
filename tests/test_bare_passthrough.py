"""Tests for bare model passthrough.

Every API key should be able to use ANY OVH model, including new or unlisted
ones, as with OpenAI/OpenRouter. More expensive is fine (metering handles it),
but there is NO silent downgrade.

Only the real empty/`default`/`auto`/`free-model` sentinel falls back to `low`.
Every other bare name is forwarded verbatim to the primary provider (OVH).
"""

from __future__ import annotations

from app.config import Settings
from app.providers.router import ProviderRegistry


def _settings() -> Settings:
    """Settings without .env override (canonical config.py defaults)."""
    return Settings(_env_file=None)  # type: ignore[call-arg]


# ─── Bare unbekannter Name → OVH-Passthrough (NICHT low) ──────────────


def test_bare_unknown_model_passthrough_to_ovh_not_low():
    """Qwen3.5-397B-A17B (bare, no alias, no prefix) goes to OVH verbatim instead of
    being redirected to `low`.
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("Qwen3.5-397B-A17B")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "Qwen3.5-397B-A17B"
    assert decision.preferred_model != s.model_alias_low.split("/", 1)[1]


def test_bare_unknown_model_matches_prefixed_passthrough():
    """Bare and `ovh/` prefixed must resolve to the same model: passthrough must not
    depend on the prefix.
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    bare = registry._resolve_route_decision("Qwen3.5-397B-A17B")
    prefixed = registry._resolve_route_decision("ovh/Qwen3.5-397B-A17B")
    assert bare.preferred_provider == prefixed.preferred_provider == "ovh"
    assert bare.preferred_model == prefixed.preferred_model == "Qwen3.5-397B-A17B"


def test_bare_qwen36_passthrough_to_ovh():
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("Qwen3.6-27B")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "Qwen3.6-27B"


def test_bare_arbitrary_future_model_name_passthrough():
    """A completely unknown, not yet existing model is still passed through (no
    allowlist check in the router).
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("SomeNewModel-9000B-Instruct")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "SomeNewModel-9000B-Instruct"


# ─── Sentinel cases → still `low` (no regression) ──────────────────────


def test_empty_string_falls_back_to_low():
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == s.model_alias_low.split("/", 1)[1]


def test_default_sentinel_falls_back_to_low():
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("default")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == s.model_alias_low.split("/", 1)[1]


def test_auto_sentinel_falls_back_to_low():
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("auto")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == s.model_alias_low.split("/", 1)[1]


def test_free_model_sentinel_falls_back_to_low():
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("free-model")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == s.model_alias_low.split("/", 1)[1]


def test_whitespace_only_falls_back_to_low():
    """Whitespace only normalises to empty (_normalize_requested_model) → sentinel
    case, not passthrough.
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("   ")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == s.model_alias_low.split("/", 1)[1]


# ─── Regression: bekannte Aliase/Prefixe unveraendert ──────────────────


def test_known_tier_alias_unchanged():
    """Regression: `high` stays a normal tier route, no passthrough."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("high")
    assert decision.preferred_provider == "ovh"
    assert "Mistral-Small" in decision.preferred_model


def test_known_provider_prefix_unchanged():
    """Regression: `ovh/gpt-oss-120b` stays a prefixed route."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("ovh/gpt-oss-120b")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "gpt-oss-120b"


# ─── Reasoning detection for new passthrough families ─────────────────


def test_qwen35_family_is_reasoning_model():
    """Qwen3.5-397B-A17B (passthrough, bare) must be recognised as reasoning model,
    otherwise the token floor does not apply and <think> cuts off on a small
    max_tokens.
    """
    from app.providers.router import is_reasoning_model

    assert is_reasoning_model("Qwen3.5-397B-A17B") is True
    assert is_reasoning_model("ovh/Qwen3.5-397B-A17B") is True


def test_qwen36_family_is_reasoning_model():
    from app.providers.router import is_reasoning_model

    assert is_reasoning_model("Qwen3.6-27B") is True
    assert is_reasoning_model("ovh/Qwen3.6-27B") is True


def test_reasoning_floor_applies_to_bare_passthrough_qwen35():
    """End to end: a bare Qwen3.5 model with a small max_tokens gets the
    MODEL-SPECIFIC floor of 24000, not the global 8000: 8000 is not enough to finish
    thinking, and 24000 is about 4x the measured peak.
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    payload = {
        "model": "Qwen3.5-397B-A17B",
        "max_tokens": 1400,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    adjusted, policy = registry._apply_model_policy("Qwen3.5-397B-A17B", payload)
    assert adjusted["max_tokens"] == 24000
    assert policy["reasoning_floor_applied"] is True
    assert policy["reasoning_floor_to"] == 24000


def test_reasoning_floor_applies_to_bare_passthrough_qwen36():
    s = _settings()
    registry = ProviderRegistry(settings=s)
    payload = {
        "model": "Qwen3.6-27B",
        "max_tokens": 500,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    adjusted, policy = registry._apply_model_policy("Qwen3.6-27B", payload)
    assert adjusted["max_tokens"] == 24000
    assert policy["reasoning_floor_applied"] is True


def test_reasoning_floor_does_not_cap_client_value_above_high_floor():
    """The client already sends 30000 (above the 24000 floor) → the floor does not
    lower it (only raise, never cap).
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    payload = {
        "model": "Qwen3.5-397B-A17B",
        "max_tokens": 30000,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    adjusted, policy = registry._apply_model_policy("Qwen3.5-397B-A17B", payload)
    assert adjusted["max_tokens"] == 30000
    assert "reasoning_floor_applied" not in policy


def test_gpt_oss_keeps_default_floor_not_high_floor():
    """Regression: gpt-oss (no Qwen3.5/3.6 marker) stays at the global floor of 8000;
    the higher floor is targeted, not general.
    """
    s = _settings()
    registry = ProviderRegistry(settings=s)
    payload = {
        "model": "gpt-oss-120b",
        "max_tokens": 1400,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    adjusted, policy = registry._apply_model_policy("gpt-oss-120b", payload)
    assert adjusted["max_tokens"] == 8000
    assert policy["reasoning_floor_to"] == 8000


# ─── reasoning_token_floor() Unit-Tests ────────────────────────────────


def test_reasoning_token_floor_qwen35_raises_above_default():
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor("Qwen3.5-397B-A17B", 8000) == 24000
    assert reasoning_token_floor("ovh/Qwen3.5-397B-A17B", 8000) == 24000


def test_reasoning_token_floor_qwen36_raises_above_default():
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor("Qwen3.6-27B", 8000) == 24000


def test_reasoning_token_floor_non_qwen_keeps_default():
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor("gpt-oss-120b", 8000) == 8000
    assert reasoning_token_floor("o1", 8000) == 8000


def test_reasoning_token_floor_respects_higher_custom_default():
    """If the global default already exceeds the high floor (e.g. env override 30000)
    the higher value wins: only raise, never cap.
    """
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor("Qwen3.5-397B-A17B", 30000) == 30000


def test_reasoning_token_floor_none_model_returns_default():
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor(None, 8000) == 8000
