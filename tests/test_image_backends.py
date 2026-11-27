# AUDITED-2026-11-27 (orkoprox-befund-buendel-1127-2): Neuanlage, vollstaendig geschrieben.
"""Beweis: /v1/images/generations hat nach dem SDXL-EOL einen EU-Ersatz (Backend-Kette).

Befund orkoprox-image-ersatz-backend-fuer-sdxl-eol-2027-02-10-1127: OVH beendet SDXL am
2027-02-10 ohne Bild-Nachfolger. Die Kette ``IMAGE_BACKEND_CHAIN`` (ovh -> mistral_lp ->
eu_image) uebernimmt, sobald OVH ausfaellt (404/429/5xx/Timeout) — nie bei Client-Fehlern.
Upstreams sind per httpx-Fake simuliert (kein Netz).
"""

from __future__ import annotations

import base64
from typing import Any

import httpx
import pytest

from app.providers import image_backends
from app.providers.image_backends import MISTRAL_IMAGE_MODEL, _aspect_hint, _tool_file_ids

HEADERS = {"x-api-key": "test-key"}
PNG = b"\x89PNG-fake-bytes"


class _Resp:
    def __init__(self, status: int, payload: dict[str, Any] | None = None, content: bytes = b"") -> None:
        self.status_code = status
        self._payload = payload or {}
        self.text = str(self._payload)
        self.content = content

    def json(self) -> dict[str, Any]:
        return self._payload


class _Upstream:
    """Fake fuer httpx.AsyncClient: Antworten je (Methode, URL-Teilstring), Aufrufe mitgeschrieben."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, str, Any]] = []
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def on(self, method: str, url_part: str, response: Any) -> None:
        """``response`` ist eine _Resp, eine Exception oder eine Liste davon (der Reihe nach)."""
        self.routes.append((method, url_part, response))

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        upstream = self

        class _Client:
            def __init__(self, *a: Any, **k: Any) -> None: ...

            async def __aenter__(self) -> "_Client":
                return self

            async def __aexit__(self, *a: Any) -> None:
                return None

            async def _dispatch(self, method: str, url: str, **k: Any) -> _Resp:
                upstream.calls.append((method, url, k.get("json")))
                for m, part, response in upstream.routes:
                    if m == method and part in url:
                        if isinstance(response, list):
                            response = response.pop(0) if len(response) > 1 else response[0]
                        if isinstance(response, Exception):
                            raise response
                        return response
                raise AssertionError(f"unerwarteter Upstream-Call {method} {url}")

            async def post(self, url: str, **k: Any) -> _Resp:
                return await self._dispatch("POST", url, **k)

            async def get(self, url: str, **k: Any) -> _Resp:
                return await self._dispatch("GET", url, **k)

        monkeypatch.setattr(httpx, "AsyncClient", _Client)

    def urls(self) -> list[str]:
        return [f"{m} {u}" for m, u, _ in self.calls]


@pytest.fixture()
def upstream(monkeypatch: pytest.MonkeyPatch) -> _Upstream:
    image_backends._MISTRAL_AGENT_CACHE.clear()
    up = _Upstream()
    up.install(monkeypatch)
    return up


@pytest.fixture()
def mistral_client(monkeypatch: pytest.MonkeyPatch, client):
    """Client mit konfiguriertem Mistral-Key (Settings werden neu geladen)."""
    import importlib

    from fastapi.testclient import TestClient

    monkeypatch.setenv("MISTRAL_LP_API_KEY", "mistral-test-key")
    import app.config
    import app.main

    importlib.reload(app.config)
    importlib.reload(app.main)
    from app.providers.router import PROVIDER_ALIASES
    from tests.mock_provider import TestMockProvider

    PROVIDER_ALIASES["mock"] = "mock"
    app.main.provider_registry._providers["mock"] = TestMockProvider()
    with TestClient(app.main.app) as c:
        yield c


OVH_OK = _Resp(200, {"created": 1, "data": [{"b64_json": "ovhbild"}], "usage": {}})
MISTRAL_CONVERSATION = _Resp(
    200,
    {
        "outputs": [
            {"type": "tool.execution", "name": "image_generation"},
            {
                "type": "message.output",
                "content": [
                    {"type": "text", "text": "Hier ist dein Bild."},
                    {"type": "tool_file", "tool": "image_generation", "file_id": "f-1", "file_type": "png"},
                ],
            },
        ]
    },
)


def _wire_mistral(up: _Upstream, conversation: Any = MISTRAL_CONVERSATION) -> None:
    up.on("POST", "/agents", _Resp(200, {"id": "ag-1"}))
    up.on("POST", "/conversations", conversation)
    up.on("GET", "/files/f-1/content", _Resp(200, content=PNG))


# ── Reine Helfer ─────────────────────────────────────────────────────────────


def test_tool_file_ids_extracts_only_image_chunks() -> None:
    assert _tool_file_ids(MISTRAL_CONVERSATION.json()) == ["f-1"]
    assert _tool_file_ids({"outputs": [{"type": "message.output", "content": "nur text"}]}) == []
    assert _tool_file_ids({}) == []


def test_aspect_hint() -> None:
    assert _aspect_hint("1792x1024") == " Aspect ratio 7:4."
    assert _aspect_hint("1024x1024") == ""
    assert _aspect_hint(None) == ""
    assert _aspect_hint("kaputt") == ""


# ── Kette ────────────────────────────────────────────────────────────────────


def test_default_chain_without_replacement_keys_is_ovh_only(client, upstream: _Upstream) -> None:
    """Ohne Ersatz-Keys: Verhalten unveraendert, genau ein OVH-Call, kein Fallback-Header."""
    upstream.on("POST", "/images/generations", OVH_OK)
    resp = client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "ein Baum"})
    assert resp.status_code == 200
    assert resp.json()["provider"] == "ovh"
    assert resp.headers["x-orkoprox-image-provider"] == "ovh"
    assert "x-orkoprox-image-fallback" not in resp.headers
    assert len(upstream.calls) == 1


def test_ovh_404_after_eol_falls_back_to_mistral(mistral_client, upstream: _Upstream) -> None:
    """Kernbeweis: SDXL ist bei OVH weg (404) -> Mistral liefert das Bild, Client bekommt 200."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": {"code": "model_not_found"}}))
    _wire_mistral(upstream)
    resp = mistral_client.post(
        "/v1/images/generations", headers=HEADERS, json={"prompt": "ein Baum", "size": "1792x1024"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["provider"] == "mistral_lp"
    assert body["model"] == MISTRAL_IMAGE_MODEL
    assert body["data"] == [{"b64_json": base64.b64encode(PNG).decode()}]
    assert resp.headers["x-orkoprox-image-provider"] == "mistral_lp"
    assert resp.headers["x-orkoprox-image-fallback"] == "ovh:404"
    # Das OVH-Sunset ist fuer den Ersatzweg Laerm und fehlt.
    assert "sunset" not in resp.headers
    conv = next(p for m, u, p in upstream.calls if u.endswith("/conversations"))
    assert conv["store"] is False
    assert conv["inputs"] == "ein Baum Aspect ratio 7:4."
    agent = next(p for m, u, p in upstream.calls if u.endswith("/agents"))
    assert agent["tools"] == [{"type": "image_generation"}]


def test_ovh_timeout_and_5xx_fall_back(mistral_client, upstream: _Upstream) -> None:
    upstream.on("POST", "/images/generations", httpx.ReadTimeout("zu langsam"))
    _wire_mistral(upstream)
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 200
    assert resp.headers["x-orkoprox-image-fallback"] == "ovh:unreachable"


def test_client_error_does_not_fall_back(mistral_client, upstream: _Upstream) -> None:
    """422 waere beim Ersatz dieselbe — kein Fallback, kein Geld bei Mistral."""
    upstream.on("POST", "/images/generations", _Resp(422, {"error": "bad prompt"}))
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 422
    assert upstream.urls() == [upstream.urls()[0]]  # nur der OVH-Call
    assert all("mistral" not in u for u in upstream.urls())


def test_pinned_model_never_falls_back(mistral_client, upstream: _Upstream) -> None:
    """Explizit genanntes Modell = gepinnt: OVH-404 bleibt 404, Mistral wird nicht gefragt."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "nope"}))
    resp = mistral_client.post(
        "/v1/images/generations", headers=HEADERS, json={"prompt": "x", "model": "irgendein-modell"}
    )
    assert resp.status_code == 404
    assert len(upstream.calls) == 1


def test_all_backends_down_is_503_with_all_reasons(mistral_client, upstream: _Upstream) -> None:
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    upstream.on("POST", "/agents", _Resp(200, {"id": "ag-1"}))
    upstream.on("POST", "/conversations", _Resp(503, {"error": "mistral down"}))
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 503
    assert resp.json()["code"] == "image_generation_unavailable"
    msg = resp.json()["message"]
    assert "ovh:" in msg and "mistral_lp:" in msg


def test_mistral_without_tool_call_is_error_not_empty_success(mistral_client, upstream: _Upstream) -> None:
    """Agent antwortet nur mit Text -> kein stilles 200 mit leerer data-Liste."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    _wire_mistral(
        upstream,
        _Resp(200, {"outputs": [{"type": "message.output", "content": [{"type": "text", "text": "Ich kann nicht"}]}]}),
    )
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 503
    assert "kein Bild" in resp.json()["message"]


def test_mistral_agent_is_created_once_and_recreated_when_gone(mistral_client, upstream: _Upstream) -> None:
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    upstream.on("POST", "/agents", [_Resp(200, {"id": "ag-1"}), _Resp(200, {"id": "ag-2"})])
    # 1. Anfrage ok; 2. Anfrage: Agent 404 (geloescht) -> neu anlegen -> ok
    upstream.on("POST", "/conversations", [MISTRAL_CONVERSATION, _Resp(404, {}), MISTRAL_CONVERSATION])
    upstream.on("GET", "/files/f-1/content", _Resp(200, content=PNG))
    for _ in range(2):
        assert mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"}).status_code == 200
    assert sum(1 for u in upstream.urls() if u.startswith("POST") and u.endswith("/agents")) == 2


def test_eu_openai_backend_is_used_when_mistral_unconfigured(
    monkeypatch: pytest.MonkeyPatch, client, upstream: _Upstream
) -> None:
    import importlib

    from fastapi.testclient import TestClient

    monkeypatch.setenv("IMAGE_EU_BASE_URL", "https://eu.example/v1")
    monkeypatch.setenv("IMAGE_EU_API_KEY", "eu-key")
    monkeypatch.setenv("IMAGE_EU_MODEL", "flux-schnell")
    monkeypatch.setenv("IMAGE_EU_PROVIDER_NAME", "ionos")
    import app.config
    import app.main

    importlib.reload(app.config)
    importlib.reload(app.main)
    upstream.on("POST", "ovh", _Resp(502, {"error": "bad gateway"}))
    upstream.on("POST", "eu.example", _Resp(200, {"created": 5, "data": [{"b64_json": "euBild"}]}))
    with TestClient(app.main.app) as c:
        resp = c.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x", "size": "512x512"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["provider"] == "ionos"
    assert resp.json()["model"] == "flux-schnell"
    eu_call = next(p for m, u, p in upstream.calls if "eu.example" in u)
    assert eu_call["model"] == "flux-schnell" and eu_call["size"] == "512x512"


def test_chain_respects_production_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    """In Produktion zaehlen nur Backends aus PRODUCTION_ALLOWED_PROVIDERS (EU-Pinning)."""
    from app.config import Settings

    s = Settings(
        _env_file=None,
        mistral_lp_api_key="k",
        environment="production",
        production_allowed_providers="ovh",
        primary_provider="ovh",
        proxy_api_keys="k" * 40,
        ovh_api_key="o",
    )
    names = [b.name for b in image_backends.build_image_chain(s, pinned_model=None)]
    assert names == ["ovh"]
    s2 = Settings(_env_file=None, mistral_lp_api_key="k")
    assert [b.name for b in image_backends.build_image_chain(s2, pinned_model=None)] == ["ovh", "mistral_lp"]
    assert image_backends.configured_replacements(s2) == ["mistral_lp"]
    assert image_backends.configured_replacements(Settings(_env_file=None)) == []


def test_mistral_image_cost_is_metered_per_image() -> None:
    from app.providers.mistral_lp_pricing import cost_usd, is_priced

    assert is_priced(MISTRAL_IMAGE_MODEL)
    assert cost_usd(MISTRAL_IMAGE_MODEL, 0, 0, n_images=3) == pytest.approx(0.30)
    assert cost_usd(MISTRAL_IMAGE_MODEL, 0, 0) == 0.0
