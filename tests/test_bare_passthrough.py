"""Tests fuer bare-Modell-Passthrough (OVH-Passthrough-Welle 2026-07-19).

Owner-Direktive: jeder orkoprox-API-Key soll theoretisch JEDES OVH-Modell
nutzen koennen, auch neue/ungelistete — genau wie bei OpenAI/OpenRouter.
"Teurer" ist ok (Metering regelt das), aber KEIN Silent-Downgrade.

Vorher: ein bare Roh-Name ohne `ovh/`-Prefix, der weder bekannter Alias
noch bekannter Provider-Prefix ist, wurde ueber route_key=="default" still
auf `model_alias_low` (damals Mistral-Nemo) umgebogen — der Client bekam ein
schwaecheres Modell ohne Fehler/Warnung.

Nachher: nur der echte leere/`default`/`auto`/`free-model`-Sentinel faellt
auf `low` zurueck. Jeder andere bare Name wird verbatim an den primaeren
Provider (OVH) durchgereicht.
"""

from __future__ import annotations

from app.config import Settings
from app.providers.router import ProviderRegistry


def _settings() -> Settings:
    """Settings ohne .env-Override (kanonische config.py-Defaults)."""
    return Settings(_env_file=None)  # type: ignore[call-arg]


# ─── Bare unbekannter Name → OVH-Passthrough (NICHT low) ──────────────


def test_bare_unknown_model_passthrough_to_ovh_not_low():
    """Kernfix: Qwen3.5-397B-A17B (bare, kein Alias, kein Prefix) geht
    verbatim an OVH statt auf Mistral-Nemo (low) umgebogen zu werden."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("Qwen3.5-397B-A17B")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "Qwen3.5-397B-A17B"
    assert decision.preferred_model != s.model_alias_low.split("/", 1)[1]


def test_bare_unknown_model_matches_prefixed_passthrough():
    """Bare und `ovh/`-prefixed muessen auf dasselbe Modell aufloesen —
    Passthrough darf nicht vom Prefix abhaengen."""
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
    """Zukunftssicherheit: ein voellig unbekanntes, noch nicht existierendes
    Modell wird trotzdem durchgereicht (kein Whitelist-Check im Router)."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("SomeNewModel-9000B-Instruct")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "SomeNewModel-9000B-Instruct"


# ─── Sentinel-Faelle → weiterhin `low` (keine Regression) ──────────────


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
    """Nur Whitespace normalisiert auf leer (_normalize_requested_model) →
    Sentinel-Fall, nicht Passthrough."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("   ")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == s.model_alias_low.split("/", 1)[1]


# ─── Regression: bekannte Aliase/Prefixe unveraendert ──────────────────


def test_known_tier_alias_unchanged():
    """Regression: `high` bleibt ein normales Tier-Routing, kein Passthrough."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("high")
    assert decision.preferred_provider == "ovh"
    assert "Mistral-Small" in decision.preferred_model


def test_known_provider_prefix_unchanged():
    """Regression: `ovh/gpt-oss-120b` bleibt Prefixed-Route."""
    s = _settings()
    registry = ProviderRegistry(settings=s)
    decision = registry._resolve_route_decision("ovh/gpt-oss-120b")
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == "gpt-oss-120b"


# ─── Reasoning-Erkennung fuer neue Passthrough-Familien ────────────────


def test_qwen35_family_is_reasoning_model():
    """Qwen3.5-397B-A17B (Passthrough, bare) muss als Reasoning-Modell
    erkannt werden, sonst greift der Token-Floor nicht und <think> schneidet
    bei knappem max_tokens ab (Hub-Befund 2026-07-19)."""
    from app.providers.router import is_reasoning_model

    assert is_reasoning_model("Qwen3.5-397B-A17B") is True
    assert is_reasoning_model("ovh/Qwen3.5-397B-A17B") is True


def test_qwen36_family_is_reasoning_model():
    from app.providers.router import is_reasoning_model

    assert is_reasoning_model("Qwen3.6-27B") is True
    assert is_reasoning_model("ovh/Qwen3.6-27B") is True


def test_reasoning_floor_applies_to_bare_passthrough_qwen35():
    """End-to-End: bare Qwen3.5-Modell mit knappem max_tokens bekommt den
    MODELL-SPEZIFISCHEN Headroom-Floor von 24000, nicht den globalen Default
    von 8000 — Hub-Root-Cause 2026-07-19: 8000 reicht empirisch NICHT zum
    Fertigdenken (Live-Beleg OVH direkt: Qwen3.5-397B schneidet bei
    max_tokens=2500 mitten im Denken ab). Headroom-First (Owner-Doktrin):
    24000 = ~4× gemessener Peak, damit lange/komplexe Traeume nicht anschlagen."""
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
    """Client sendet bereits 30000 (ueber dem 24000-Headroom-Floor) → Floor
    hebt NICHT ab (nur anheben, nie kappen), auch beim modell-spezifischen
    Floor."""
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
    """Regression: gpt-oss (kein Qwen3.5/3.6-Marker) bleibt beim globalen
    Default-Floor von 8000 — der hoehere Floor ist gezielt, nicht pauschal."""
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
    """Wenn der globale Default schon ueber dem High-Floor liegt (z.B. Env-
    Override auf 30000), gewinnt der hoehere Wert — nur ANHEBEN, nie kappen."""
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor("Qwen3.5-397B-A17B", 30000) == 30000


def test_reasoning_token_floor_none_model_returns_default():
    from app.providers.router import reasoning_token_floor

    assert reasoning_token_floor(None, 8000) == 8000
