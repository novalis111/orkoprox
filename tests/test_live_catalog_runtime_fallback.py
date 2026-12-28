"""Runtime fallback: an alias target disappears at OVH and the router switches.

OVH may remove a model without notice, after which the alias would answer 502
until someone changes the code. These tests show that the router switches on its
own, and that it does NOT redirect when it could not verify the catalog (third
state, no silent guessing).
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.config import Settings
from app.providers.ovh_catalog import OvhLiveCatalog
from app.providers.router import ProviderRegistry

MEDIUM = "Mistral-Small-3.2-24B-Instruct-2506"
REASON = "gpt-oss-120b"
VERSCHWUNDEN = "Modell-Das-Es-Nicht-Mehr-Gibt"


def _registry(live_ids: list[str] | None, *, down: bool = False) -> ProviderRegistry:
    """Registry with a catalog double. ``live_ids=None`` = no catalog wired at all."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    settings.model_alias_low = f"ovh/{VERSCHWUNDEN}"
    registry = ProviderRegistry(settings=settings)
    if live_ids is None:
        return registry

    def upstream(request: httpx.Request) -> httpx.Response:
        if down:
            raise httpx.ConnectError("boom", request=request)
        body: dict[str, Any] = {"object": "list", "data": [{"id": i} for i in live_ids]}
        return httpx.Response(200, json=body)

    registry.ovh_live_catalog = OvhLiveCatalog(
        "https://ovh.test/v1", "secret", transport=httpx.MockTransport(upstream)
    )
    return registry


def _route(registry: ProviderRegistry, model: str = "low"):
    return asyncio.run(registry._resolve_route_for_request(model))


def test_verschwundenes_ziel_weicht_auf_standardmodell_aus() -> None:
    decision = _route(_registry([MEDIUM, REASON]))
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == MEDIUM
    assert decision.deprecation is not None
    assert decision.deprecation.name == VERSCHWUNDEN
    assert decision.deprecation.successor == MEDIUM
    assert "Laufzeit-Fallback" in decision.deprecation.reason


def test_fehlt_auch_das_standardmodell_greift_die_naechste_stufe() -> None:
    decision = _route(_registry([REASON]))
    assert decision.preferred_model == REASON
    assert decision.deprecation is not None


def test_lebendes_ziel_bleibt_unveraendert() -> None:
    decision = _route(_registry([VERSCHWUNDEN, MEDIUM]))
    assert decision.preferred_model == VERSCHWUNDEN
    assert decision.deprecation is None


def test_katalog_nicht_pruefbar_biegt_nichts_um() -> None:
    """OVH catalog never reachable = unverified: nothing is known, so no redirect."""
    decision = _route(_registry([MEDIUM], down=True))
    assert decision.preferred_model == VERSCHWUNDEN
    assert decision.deprecation is None


def test_kein_kandidat_lebt_bleibt_beim_ziel() -> None:
    """Sabotage test: if none of the candidates is live, nothing is guessed."""
    decision = _route(_registry(["Qwen3.8-27B"]))
    assert decision.preferred_model == VERSCHWUNDEN
    assert decision.deprecation is None


def test_ohne_verdrahteten_katalog_kein_fallback() -> None:
    decision = _route(_registry(None))
    assert decision.preferred_model == VERSCHWUNDEN


def test_modellliste_zeigt_das_tote_ziel_weiter_ehrlich() -> None:
    """``resolve_target`` (model list/diagnostics) does NOT hide the removal behind the fallback."""
    registry = _registry([MEDIUM, REASON])
    _route(registry)  # the catalog is loaded now
    provider, upstream, _ = registry.resolve_target("low")
    assert (provider, upstream) == ("ovh", VERSCHWUNDEN)


def test_fremder_anbieter_wird_nie_angefasst() -> None:
    registry = _registry([MEDIUM])
    decision = _route(registry, "ollama/qwen3:14b")
    assert decision.preferred_provider == "ollama"
    assert decision.deprecation is None
