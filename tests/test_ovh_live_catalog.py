"""Beweis-Tests: `/v1/models` zeigt nur, was OVH live liefert (G-TOOL-HONESTY).

Vorher listete orkoprox Modelle, die OVH nicht mehr hat (Qwen3-32B,
Llama-3.1-8B …), und verschwieg Neuzugaenge. Jetzt gilt der gecachte
OVH-Live-Katalog; bei Ausfall der letzte gute Stand mit Alter, ohne je einen
guten Stand der Status `unverified` — nie eine leere Liste als „ok".
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest

from app.providers.ovh_catalog import CatalogSnapshot, OvhLiveCatalog

LIVE_IDS = ["gpt-oss-120b", "gpt-oss-20b", "Mistral-Nemo-Instruct-2407", "Qwen3.8-27B"]


def _body(ids: list[str]) -> dict[str, Any]:
    return {"object": "list", "data": [{"id": i, "pricing": {"prompt": "0.1"}} for i in ids]}


class _Upstream:
    """Steuerbarer OVH-Ersatz: zaehlt Aufrufe, kann ausfallen."""

    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.calls = 0
        self.mode = "ok"  # ok | down | empty | garbage | http500

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.mode == "down":
            raise httpx.ConnectError("boom", request=request)
        if self.mode == "http500":
            return httpx.Response(500, json={"error": "x"})
        if self.mode == "empty":
            return httpx.Response(200, json={"object": "list", "data": []})
        if self.mode == "garbage":
            return httpx.Response(200, text="<html>not json</html>")
        return httpx.Response(200, json=_body(self.ids))


def _catalog(upstream: _Upstream, **kwargs: Any) -> OvhLiveCatalog:
    return OvhLiveCatalog(
        "https://ovh.test/v1",
        "secret",
        transport=httpx.MockTransport(upstream),
        **kwargs,
    )


def test_live_snapshot_contains_exactly_the_ovh_models() -> None:
    upstream = _Upstream(LIVE_IDS)
    snap = asyncio.run(_catalog(upstream).snapshot())
    assert snap.status == "live"
    assert snap.verified
    assert snap.model_ids == frozenset(LIVE_IDS)
    assert snap.age_seconds is not None and snap.age_seconds < 5
    assert snap.error is None


def test_snapshot_is_cached_within_ttl() -> None:
    upstream = _Upstream(LIVE_IDS)
    catalog = _catalog(upstream, ttl_seconds=300)

    async def run() -> None:
        await catalog.snapshot()
        await catalog.snapshot()
        await catalog.snapshot()

    asyncio.run(run())
    assert upstream.calls == 1


def test_expired_ttl_triggers_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = _Upstream(LIVE_IDS)
    catalog = _catalog(upstream, ttl_seconds=10)
    clock = {"now": time.time()}
    monkeypatch.setattr("app.providers.ovh_catalog.time.time", lambda: clock["now"])

    async def run() -> CatalogSnapshot:
        await catalog.snapshot()
        clock["now"] += 11
        upstream.ids = [*LIVE_IDS, "Neuzugang-1B"]
        return await catalog.snapshot()

    snap = asyncio.run(run())
    assert upstream.calls == 2
    assert "Neuzugang-1B" in snap.model_ids


@pytest.mark.parametrize("mode", ["down", "http500", "empty", "garbage"])
def test_outage_without_prior_state_is_unverified_never_empty_ok(mode: str) -> None:
    upstream = _Upstream(LIVE_IDS)
    upstream.mode = mode
    snap = asyncio.run(_catalog(upstream).snapshot())
    assert snap.status == "unverified"
    assert not snap.verified
    assert snap.error
    assert snap.as_dict()["source"] == "static"


def test_empty_ovh_answer_does_not_wipe_last_good_state() -> None:
    """Eine leere OVH-Antwort ist ein Fehler, kein „OVH hat keine Modelle"."""
    upstream = _Upstream(LIVE_IDS)
    catalog = _catalog(upstream, ttl_seconds=0)

    async def run() -> CatalogSnapshot:
        await catalog.snapshot()
        upstream.mode = "empty"
        return await catalog.snapshot(force=True)

    snap = asyncio.run(run())
    assert snap.status == "stale"
    assert snap.model_ids == frozenset(LIVE_IDS)
    assert snap.error


def test_outage_after_good_state_returns_stale_with_age(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = _Upstream(LIVE_IDS)
    catalog = _catalog(upstream, ttl_seconds=10)
    clock = {"now": time.time()}
    monkeypatch.setattr("app.providers.ovh_catalog.time.time", lambda: clock["now"])

    async def run() -> CatalogSnapshot:
        await catalog.snapshot()
        upstream.mode = "down"
        clock["now"] += 120
        return await catalog.snapshot()

    snap = asyncio.run(run())
    assert snap.status == "stale"
    assert snap.model_ids == frozenset(LIVE_IDS)
    assert snap.age_seconds is not None and snap.age_seconds >= 120
    assert "ConnectError" in (snap.error or "")


def test_failure_is_not_retried_on_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = _Upstream(LIVE_IDS)
    upstream.mode = "down"
    catalog = _catalog(upstream)
    clock = {"now": time.time()}
    monkeypatch.setattr("app.providers.ovh_catalog.time.time", lambda: clock["now"])

    async def run() -> None:
        for _ in range(5):
            await catalog.snapshot()
        clock["now"] += 16
        await catalog.snapshot()

    asyncio.run(run())
    assert upstream.calls == 2  # eine Sperre von 15 s, dann ein neuer Versuch


def test_recovery_after_outage_goes_back_to_live() -> None:
    upstream = _Upstream(LIVE_IDS)
    upstream.mode = "down"
    catalog = _catalog(upstream)

    async def run() -> CatalogSnapshot:
        await catalog.snapshot()
        upstream.mode = "ok"
        return await catalog.snapshot(force=True)

    snap = asyncio.run(run())
    assert snap.status == "live"
    assert snap.error is None


def test_disabled_catalog_is_unverified_and_makes_no_request() -> None:
    upstream = _Upstream(LIVE_IDS)
    snap = asyncio.run(_catalog(upstream, enabled=False).snapshot())
    assert snap.status == "unverified"
    assert upstream.calls == 0


def test_api_key_is_sent_as_bearer_but_never_exposed() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization", "")
        return httpx.Response(200, json=_body(LIVE_IDS))

    catalog = OvhLiveCatalog("https://ovh.test/v1", "secret", transport=httpx.MockTransport(handler))
    snap = asyncio.run(catalog.snapshot())
    assert seen["auth"] == "Bearer secret"
    assert "secret" not in repr(snap.as_dict())


# ─── /v1/models ───────────────────────────────────────────────────────────


def _ids(payload: dict[str, Any]) -> set[str]:
    return {row["id"] for row in payload["data"]}


def test_models_payload_has_no_phantom_ovh_models_when_live(client: Any) -> None:
    """Kernbeweis: jede `ovh/<id>`-Zeile steht im Live-Katalog, Abgaenge fehlen."""
    import app.main as main

    live = frozenset(
        {
            "gpt-oss-120b",
            "gpt-oss-20b",
            "Mistral-Nemo-Instruct-2407",
            "Mistral-Small-3.2-24B-Instruct-2506",
            "Meta-Llama-3_3-70B-Instruct",
            "Qwen3.5-9B",
            "Qwen3.8-27B",
        }
    )
    snap = CatalogSnapshot("live", live, time.time(), 1.0, None)
    payload = main._build_models_payload(snap)
    ids = _ids(payload)

    raw = {i.split("/", 1)[1] for i in ids if i.startswith("ovh/")}
    assert raw <= live
    assert "ovh/Qwen3.8-27B" in ids  # Neuzugang erscheint ohne Codeaenderung
    for gone in ("Qwen3-32B", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen3-Coder-30B-A3B-Instruct"):
        assert f"ovh/{gone}" not in ids
        assert gone not in ids
    assert payload["orkoprox_catalog"]["status"] == "live"
    assert payload["orkoprox_catalog"]["source"] == "ovh_live"
    assert payload["orkoprox_catalog"]["models"] == len(live)


def test_models_payload_hides_aliases_whose_target_is_gone(client: Any) -> None:
    import app.main as main

    live = frozenset({"Mistral-Nemo-Instruct-2407"})  # gpt-oss-120b fehlt bewusst
    payload = main._build_models_payload(CatalogSnapshot("live", live, time.time(), 1.0, None))
    ids = _ids(payload)
    assert "reason" not in ids
    assert "reason_mid" not in ids
    assert payload["orkoprox_catalog"]["unavailable_aliases"]["reason"] == "ovh/gpt-oss-120b"
    assert "low" in ids


def test_models_payload_without_live_state_is_labelled_unverified(client: Any) -> None:
    import app.main as main

    payload = main._build_models_payload(None)
    assert payload["orkoprox_catalog"]["status"] == "unverified"
    assert payload["orkoprox_catalog"]["source"] == "static"
    assert payload["data"], "statische Liste darf nicht leer sein"
    ids = _ids(payload)
    for gone in ("Qwen3-32B", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3"):
        assert f"ovh/{gone}" not in ids


def test_models_endpoint_reports_catalog_headers(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.main as main

    upstream = _Upstream(LIVE_IDS)
    live_catalog = OvhLiveCatalog(
        "https://ovh.test/v1", "", transport=httpx.MockTransport(upstream)
    )
    monkeypatch.setattr(main, "ovh_catalog", live_catalog)

    resp = client.get("/v1/models", headers={"x-api-key": "test-key"})
    assert resp.status_code == 200
    assert resp.headers["x-orkoprox-catalog-status"] == "live"
    body = resp.json()
    assert {i for i in _ids(body) if i.startswith("ovh/")} == {f"ovh/{i}" for i in LIVE_IDS}

    upstream.mode = "down"
    monkeypatch.setattr(main, "ovh_catalog", _down_after_good(upstream))
    resp = client.get("/v1/models", headers={"x-api-key": "test-key"})
    assert resp.status_code == 200
    assert resp.headers["x-orkoprox-catalog-status"] == "stale"
    assert "x-orkoprox-catalog-age-seconds" in resp.headers
    assert resp.json()["orkoprox_catalog"]["error"]


def _down_after_good(upstream: _Upstream) -> OvhLiveCatalog:
    """Katalog mit gutem Stand, dessen TTL abgelaufen ist, waehrend OVH ausfaellt."""
    upstream.mode = "ok"
    catalog = OvhLiveCatalog(
        "https://ovh.test/v1", "", ttl_seconds=0, transport=httpx.MockTransport(upstream)
    )
    asyncio.run(catalog.snapshot())
    upstream.mode = "down"
    catalog._failed_at = None  # Retry-Sperre ausblenden: wir wollen den Fehlerpfad sehen
    return catalog


def test_models_endpoint_without_network_is_unverified_not_empty(client: Any) -> None:
    """conftest schaltet den Live-Abruf ab: Status `unverified`, Liste nicht leer."""
    resp = client.get("/v1/models", headers={"x-api-key": "test-key"})
    assert resp.status_code == 200
    assert resp.headers["x-orkoprox-catalog-status"] == "unverified"
    assert resp.json()["data"]
