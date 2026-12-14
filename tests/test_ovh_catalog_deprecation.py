"""Beweis-Tests: bei OVH entfernte Modelle werden umgeleitet, nicht 404.

Live-Messung 2026-10-16: Qwen3-32B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3
und Qwen3-Coder-30B-A3B-Instruct liefern bei OVH `model_not_found`. Der Router
leitet sie auf den Nachfolger um und meldet das im Header
`X-Orkoprox-Model-Deprecated` (kein stilles Downgrade).
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.ovh_catalog import OVH_DEPRECATED_MODELS, find_deprecated_model
from app.providers.ovh_pricing import (
    OVH_MODEL_PRICING_USD,
    OVH_PRICING_MODEL_ALIASES,
    resolve_pricing_model,
)
from app.providers.router import (
    OVH_UNSUPPORTED_PARAMS,
    ProviderRegistry,
    is_reasoning_model,
    reasoning_token_floor,
)

RETIRED = {
    "Qwen3-32B": "gpt-oss-120b",
    "Llama-3.1-8B-Instruct": "Mistral-Small-3.2-24B-Instruct-2506",
    "Mistral-7B-Instruct-v0.3": "Mistral-Small-3.2-24B-Instruct-2506",
    "Mistral-Nemo-Instruct-2407": "Mistral-Small-3.2-24B-Instruct-2506",
    "Qwen3-Coder-30B-A3B-Instruct": "gpt-oss-120b",
}


def _registry() -> ProviderRegistry:
    return ProviderRegistry(settings=Settings(_env_file=None))  # type: ignore[call-arg]


@pytest.mark.parametrize("retired,successor", sorted(RETIRED.items()))
@pytest.mark.parametrize("prefix", ["", "ovh/", "OVH/", "ovh_ai_endpoints/"])
def test_retired_model_is_redirected_to_successor(retired: str, successor: str, prefix: str) -> None:
    provider, model, deprecation = _registry().resolve_target(f"{prefix}{retired}")
    assert provider == "ovh"
    assert model == successor
    assert deprecation is not None
    assert deprecation.name == retired
    assert deprecation.successor == successor


def test_retired_model_name_is_case_insensitive() -> None:
    _, model, deprecation = _registry().resolve_target("qwen3-32b")
    assert model == "gpt-oss-120b"
    assert deprecation is not None


@pytest.mark.parametrize(
    "live_model",
    ["gpt-oss-120b", "Mistral-Small-3.2-24B-Instruct-2506", "Qwen3.5-397B-A17B", "Qwen3.8-27B"],
)
def test_live_model_is_not_redirected(live_model: str) -> None:
    provider, model, deprecation = _registry().resolve_target(live_model)
    assert (provider, model, deprecation) == ("ovh", live_model, None)


def test_retired_model_is_not_confused_with_live_sibling() -> None:
    """`Qwen3-32B` ist Abgang, `Qwen3-Embedding-8B`/`Qwen3.6-27B` bleiben Live-Modelle."""
    assert find_deprecated_model("Qwen3-32B") is not None
    assert find_deprecated_model("Qwen3-Embedding-8B") is None
    assert find_deprecated_model("Qwen3.6-27B") is None
    assert find_deprecated_model("") is None
    assert find_deprecated_model(None) is None


def test_every_successor_is_priced_and_not_itself_retired() -> None:
    for entry in OVH_DEPRECATED_MODELS.values():
        assert entry.successor in OVH_MODEL_PRICING_USD, entry
        assert find_deprecated_model(entry.successor) is None, entry


def test_retired_models_are_gone_from_static_price_list() -> None:
    for name in RETIRED:
        assert name not in OVH_MODEL_PRICING_USD


def test_pricing_follows_successor_for_retired_model() -> None:
    assert resolve_pricing_model("Qwen3-32B") == "gpt-oss-120b"
    assert resolve_pricing_model("ovh/Llama-3.1-8B-Instruct") == "Mistral-Small-3.2-24B-Instruct-2506"


def test_no_pricing_alias_points_to_retired_model() -> None:
    for alias, model in OVH_PRICING_MODEL_ALIASES.items():
        assert find_deprecated_model(model) is None, (alias, model)


def test_no_alias_target_points_to_retired_model() -> None:
    """Kein eingebauter Alias darf auf ein entferntes Modell zeigen — sonst
    laeuft jeder Aufruf ueber die Umleitung statt direkt."""
    for alias, target in Settings(_env_file=None).model_alias_map.items():  # type: ignore[call-arg]
        assert find_deprecated_model(target) is None, (alias, target)


def test_pricing_alias_map_matches_router_alias_targets() -> None:
    """Die Preis-Alias-Map ist eine zweite Wahrheit neben `model_alias_map`;
    fuer alle OVH-Ziele muessen beide dasselbe Modell meinen (Drift-Schutz)."""
    alias_map = Settings(_env_file=None).model_alias_map  # type: ignore[call-arg]
    for alias, priced in OVH_PRICING_MODEL_ALIASES.items():
        target = alias_map.get(alias)
        if target is None or not target.lower().startswith("ovh/"):
            continue  # z. B. classify -> ollama/qwen3:14b (Preis-Alias gilt fuer den OVH-Fallback)
        assert target.split("/", 1)[1] == priced, (alias, target, priced)


def test_reason_mid_no_longer_points_to_retired_qwen3() -> None:
    assert Settings(_env_file=None).model_alias_map["reason_mid"] == "ovh/gpt-oss-120b"  # type: ignore[call-arg]


# ─── Qwen3.x: Reasoning-Floor + chat_template_kwargs ──────────────────────


@pytest.mark.parametrize("model", ["Qwen3.5-9B", "Qwen3.6-27B", "Qwen3.8-27B", "ovh/Qwen3.5-397B-A17B"])
def test_qwen3x_reasoners_get_high_floor(model: str) -> None:
    """Live 2026-10-16: Qwen3.8-27B liefert bei max_tokens=50 leeren content."""
    assert is_reasoning_model(model)
    assert reasoning_token_floor(model, 8000) == 24000


@pytest.mark.parametrize("model", ["Qwen3-Embedding-8B", "Qwen3Guard-Gen-8B"])
def test_qwen3_non_reasoning_models_keep_default_floor(model: str) -> None:
    assert reasoning_token_floor(model, 8000) == 8000


def test_ovh_provider_strips_chat_template_kwargs() -> None:
    """OVH antwortet auf `chat_template_kwargs` mit HTTP 400 (alle Chat-Modelle,
    live 2026-10-16) — der Provider darf den Parameter nie weiterreichen."""
    assert "chat_template_kwargs" in OVH_UNSUPPORTED_PARAMS
    provider = OpenAICompatibleProvider(
        name="ovh",
        base_url="https://example.test/v1",
        api_key="k",
        default_model="gpt-oss-120b",
        timeout_s=30,
        unsupported_params=OVH_UNSUPPORTED_PARAMS,
    )
    sanitized = provider._sanitize_payload(
        {
            "model": "Qwen3.6-27B",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    assert "chat_template_kwargs" not in sanitized
    assert sanitized["messages"] == [{"role": "user", "content": "hi"}]


def test_registry_builds_ovh_provider_with_unsupported_params() -> None:
    provider = _registry()._build_provider("ovh")
    assert isinstance(provider, OpenAICompatibleProvider)
    assert "chat_template_kwargs" in provider.unsupported_params
