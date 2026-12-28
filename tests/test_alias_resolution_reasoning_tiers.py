"""Tests for alias resolution of the finer reasoning tiers.

Verifies that reason_lite, long_context and reason_mid are resolved correctly by
the router. These tiers sit between the chat and reason/xhigh tiers.
Mapping (authoritative source: app/config.py):
- reason_lite   = ovh/gpt-oss-20b   (small reasoning model, 131k context)
- long_context  = ovh/Qwen3.5-9B    (262k context)
- reason_mid    = ovh/gpt-oss-120b  (mid-tier reasoner)
"""

from __future__ import annotations

from app.config import Settings
from app.providers.router import ProviderRegistry


def _settings() -> Settings:
    """Settings without .env override (canonical config.py defaults)."""
    return Settings(_env_file=None)  # type: ignore[call-arg]


# ─── _ALL_ALIASES Inventar ─────────────────────────────────────────────


def test_all_aliases_includes_reasoning_tiers_aliases():
    """reason_lite, long_context, reason_mid must be registered in _ALL_ALIASES."""
    aliases = ProviderRegistry._ALL_ALIASES
    for new_alias in ("reason_lite", "long_context", "reason_mid"):
        assert new_alias in aliases, f"Alias {new_alias!r} fehlt in _ALL_ALIASES"


def test_all_aliases_legacy_intact_after_reasoning_tiers():
    """Tier, task and media aliases stay unchanged."""
    aliases = ProviderRegistry._ALL_ALIASES
    expected = {
        "xhigh", "high", "medium", "low",
        "classify", "extract", "compose", "chat", "reason", "report",
        "ocr", "vision", "vision_x",
        "image", "voice", "voice_hq",
    }
    missing = expected - aliases
    assert not missing, f"Aliases verloren: {missing}"


# ─── Settings default values (canonical, without .env override) ────────


def test_settings_defaults_for_reasoning_tiers_aliases():
    """The mapping in app/config.py must be exact, otherwise it drifts from ovh_pricing.py."""
    s = _settings()
    assert s.model_alias_reason_lite == "ovh/gpt-oss-20b"
    assert s.model_alias_long_context == "ovh/Qwen3.5-9B"
    assert s.model_alias_reason_mid == "ovh/gpt-oss-120b"


def test_fallback_providers_for_reasoning_tiers_default_to_ovh():
    """The three reasoning-tier aliases default their fallback to ovh."""
    s = _settings()
    assert s.fallback_providers_reason_lite == "ovh"
    assert s.fallback_providers_long_context == "ovh"
    assert s.fallback_providers_reason_mid == "ovh"


def test_fallback_provider_list_for_route_reasoning_tiers():
    """The route-specific fallback chain yields ['ovh'] for all three."""
    s = _settings()
    for route in ("reason_lite", "long_context", "reason_mid"):
        chain = s.fallback_provider_list_for_route(route)
        assert chain == ["ovh"], (
            f"Route {route!r} sollte ['ovh'] liefern, ist {chain!r}"
        )


# ─── Router-Resolution (End-to-End) ────────────────────────────────────


def test_resolve_reason_lite_to_gpt_oss_20b():
    """`reason_lite` → ovh/gpt-oss-20b (small reasoning model)."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("reason_lite")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "gpt-oss-20b"


def test_resolve_long_context_to_qwen35_9b():
    """`long_context` → ovh/Qwen3.5-9B (262k Kontext)."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("long_context")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "Qwen3.5-9B"


def test_resolve_reason_mid_to_gpt_oss_120b():
    """`reason_mid` → ovh/gpt-oss-120b."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("reason_mid")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "gpt-oss-120b"
    assert decision.deprecation is None


def test_resolve_reason_unchanged_after_reasoning_tiers():
    """Regression check: the existing `reason` (gpt-oss-120b) is not redirected by accident."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("reason")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "gpt-oss-120b"


# ─── Route key (for fallback chain routing) ────────────────────────────


def test_route_key_for_reasoning_tiers_aliases():
    registry = ProviderRegistry(settings=Settings())
    for alias in ("reason_lite", "long_context", "reason_mid"):
        assert registry._route_key(alias) == alias
