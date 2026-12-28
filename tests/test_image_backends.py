"""/v1/images/generations has an EU replacement after the SDXL end of life (backend chain).

OVH ends SDXL on 2027-02-10 without an image successor. The chain
``IMAGE_BACKEND_CHAIN`` (ovh -> mistral_lp -> eu_image) takes over when OVH fails
(404/429/5xx/timeout), never on client errors. Upstreams are simulated with an
httpx fake (no network).
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from app.providers import image_backends
from app.providers.image_backends import (
    MISTRAL_IMAGE_MODEL,
    _aspect_hint,
    _image_refs,
    _tool_file_ids,
)

HEADERS = {"x-api-key": "test-key"}
PNG = b"\x89PNG-fake-bytes"


class _Resp:
    def __init__(
        self, status: int, payload: dict[str, Any] | None = None, content: bytes = b""
    ) -> None:
        self.status_code = status
        self._payload = payload or {}
        self.text = str(self._payload)
        self.content = content

    def json(self) -> dict[str, Any]:
        return self._payload


class _Upstream:
    """Fake for httpx.AsyncClient: answers per (method, URL substring), calls recorded."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, str, Any]] = []
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.headers: list[dict[str, str]] = []

    def on(self, method: str, url_part: str, response: Any) -> None:
        """``response`` is a _Resp, an exception or a list of them (in order)."""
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
                upstream.headers.append(k.get("headers") or {})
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
    up = _Upstream()
    up.install(monkeypatch)
    return up


@pytest.fixture()
def mistral_client(monkeypatch: pytest.MonkeyPatch, client):
    """Client with a configured Mistral key (settings are reloaded)."""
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
                    {
                        "type": "tool_file",
                        "tool": "image_generation",
                        "file_id": "f-1",
                        "file_type": "png",
                    },
                ],
            },
        ]
    },
)


def _wire_mistral(up: _Upstream, conversation: Any = MISTRAL_CONVERSATION) -> None:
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
    """Without replacement keys: exactly one OVH call, no fallback header."""
    upstream.on("POST", "/images/generations", OVH_OK)
    resp = client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "ein Baum"})
    assert resp.status_code == 200
    assert resp.json()["provider"] == "ovh"
    assert resp.headers["x-orkoprox-image-provider"] == "ovh"
    assert "x-orkoprox-image-fallback" not in resp.headers
    assert len(upstream.calls) == 1


def test_ovh_404_after_eol_falls_back_to_mistral(mistral_client, upstream: _Upstream) -> None:
    """SDXL is gone at OVH (404) -> Mistral delivers the image, the client gets 200."""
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
    # The OVH sunset is noise for the replacement path and is absent.
    assert "sunset" not in resp.headers
    conv = next(p for m, u, p in upstream.calls if u.endswith("/conversations"))
    assert conv["store"] is False
    assert conv["inputs"] == "ein Baum Aspect ratio 7:4."
    # No agent: /agents is blocked (403/3000) -> /conversations directly with tool + model.
    assert not any(u.endswith("/agents") for u in upstream.urls())
    assert conv["tools"] == [{"type": "image_generation"}]
    assert conv["model"] == "mistral-medium-latest"
    assert "agent_id" not in conv


def test_ovh_timeout_and_5xx_fall_back(mistral_client, upstream: _Upstream) -> None:
    upstream.on("POST", "/images/generations", httpx.ReadTimeout("zu langsam"))
    _wire_mistral(upstream)
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 200
    assert resp.headers["x-orkoprox-image-fallback"] == "ovh:unreachable"


def test_client_error_does_not_fall_back(mistral_client, upstream: _Upstream) -> None:
    """A 422 would be the same at the replacement: no fallback, no money spent at Mistral."""
    upstream.on("POST", "/images/generations", _Resp(422, {"error": "bad prompt"}))
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 422
    assert upstream.urls() == [upstream.urls()[0]]  # only the OVH call
    assert all("mistral" not in u for u in upstream.urls())


def test_pinned_model_never_falls_back(mistral_client, upstream: _Upstream) -> None:
    """Explicitly named model = pinned: an OVH 404 stays 404, Mistral is not asked."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "nope"}))
    resp = mistral_client.post(
        "/v1/images/generations", headers=HEADERS, json={"prompt": "x", "model": "irgendein-modell"}
    )
    assert resp.status_code == 404
    assert len(upstream.calls) == 1


def test_all_backends_down_is_503_with_all_reasons(mistral_client, upstream: _Upstream) -> None:
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    upstream.on("POST", "/conversations", _Resp(503, {"error": "mistral down"}))
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 503
    assert resp.json()["code"] == "image_generation_unavailable"
    msg = resp.json()["message"]
    assert "ovh:" in msg and "mistral_lp:" in msg


def test_mistral_without_tool_call_is_error_not_empty_success(
    mistral_client, upstream: _Upstream
) -> None:
    """The agent answers with text only -> no silent 200 with an empty data list."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    _wire_mistral(
        upstream,
        _Resp(
            200,
            {
                "outputs": [
                    {
                        "type": "message.output",
                        "content": [{"type": "text", "text": "Ich kann nicht"}],
                    }
                ]
            },
        ),
    )
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 503
    assert "kein Bild" in resp.json()["message"]


BLOB_URL = "https://blob.example.net/img/abc.png?sig=geheim"
STRING_CONTENT_CONVERSATION = {
    "outputs": [
        {
            "type": "tool.execution",
            "name": "image_generation",
            "info": {"result": json.dumps({"url": BLOB_URL})},
        },
        {"type": "message.output", "content": f"Hier dein Bild: ![bild]({BLOB_URL})"},
    ],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 34,
        "connectors": {"image_generation": 1},
    },
}


def test_image_refs_priority_and_forms() -> None:
    # 1. tool_file-Chunks haben Vorrang
    assert _image_refs(MISTRAL_CONVERSATION.json()) == [("file", "f-1")]
    # 2. content-String + tool.execution: URL (dedupliziert)
    assert _image_refs(STRING_CONTENT_CONVERSATION) == [("url", BLOB_URL)]
    # 3. only Markdown in the content string
    only_md = {"outputs": [{"type": "message.output", "content": f"![x]({BLOB_URL})"}]}
    assert _image_refs(only_md) == [("url", BLOB_URL)]
    # only tool.execution (info.result as dict instead of JSON string)
    only_exec = {"outputs": [{"type": "tool.execution", "info": {"result": {"url": BLOB_URL}}}]}
    assert _image_refs(only_exec) == [("url", BLOB_URL)]
    # broken JSON / no https / text only -> no image
    assert (
        _image_refs({"outputs": [{"type": "tool.execution", "info": {"result": "kein json"}}]})
        == []
    )
    assert (
        _image_refs(
            {"outputs": [{"type": "message.output", "content": "![x](http://unsicher/a.png)"}]}
        )
        == []
    )
    assert _image_refs({"outputs": [{"type": "message.output", "content": "nur Text"}]}) == []


def test_mistral_string_content_with_url_and_usage(mistral_client, upstream: _Upstream) -> None:
    """Direct call form: content is a STRING with a Markdown URL; usage is taken over."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    upstream.on("POST", "/conversations", _Resp(200, STRING_CONTENT_CONVERSATION))
    upstream.on("GET", "blob.example.net", _Resp(200, content=PNG))
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["provider"] == "mistral_lp"
    assert body["data"] == [{"b64_json": base64.b64encode(PNG).decode()}]
    assert body["usage"] == STRING_CONTENT_CONVERSATION["usage"]
    # The Mistral key is never sent to the signed blob URL.
    blob_headers = next(
        h for (m, u, _), h in zip(upstream.calls, upstream.headers) if "blob.example.net" in u
    )
    assert "Authorization" not in blob_headers
    assert not any("/files/" in u for u in upstream.urls())


def test_mistral_tool_file_form_still_works_and_usage_empty_when_absent(
    mistral_client, upstream: _Upstream
) -> None:
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    _wire_mistral(upstream)
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 200
    assert resp.json()["usage"] == {}


def test_mistral_403_agents_forbidden_falls_through_to_eu_image(
    monkeypatch: pytest.MonkeyPatch, mistral_client, upstream: _Upstream
) -> None:
    """A 403 (code 3000) from the Mistral backend does not break the chain -> eu_image takes over."""
    import app.config
    import app.main

    monkeypatch.setattr(app.main.settings, "image_eu_base_url", "https://eu.example.net/v1")
    monkeypatch.setattr(app.main.settings, "image_eu_api_key", "eu-key")
    monkeypatch.setattr(app.main.settings, "image_eu_model", "flux-eu")
    assert app.config is not None
    upstream.on(
        "POST",
        "/images/generations",
        [_Resp(404, {"error": "weg"}), _Resp(200, {"data": [{"b64_json": "eubild"}]})],
    )
    upstream.on(
        "POST",
        "/conversations",
        _Resp(
            403,
            {"code": "3000", "message": "Creating agents is not available for this organization."},
        ),
    )
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"] == [{"b64_json": "eubild"}]
    assert resp.headers["x-orkoprox-image-provider"] == "eu_image"
    assert "mistral_lp:403" in resp.headers["x-orkoprox-image-fallback"]


def test_mistral_403_without_further_backend_is_503_not_silent(
    mistral_client, upstream: _Upstream
) -> None:
    """No further backend -> 503 with reason, no silent 'no image'."""
    upstream.on("POST", "/images/generations", _Resp(404, {"error": "weg"}))
    upstream.on("POST", "/conversations", _Resp(403, {"code": "3000"}))
    resp = mistral_client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "x"})
    assert resp.status_code == 503
    assert "mistral_lp:" in resp.json()["message"] and "403" in resp.json()["message"]


def test_fallback_status_contains_403() -> None:
    err = image_backends.ImageBackendError(
        "mistral_lp", http_status=403, detail="x", upstream_status=403
    )
    assert err.fallback_ok
    assert not image_backends.ImageBackendError(
        "m", http_status=401, detail="x", upstream_status=401
    ).fallback_ok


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
        resp = c.post(
            "/v1/images/generations", headers=HEADERS, json={"prompt": "x", "size": "512x512"}
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["provider"] == "ionos"
    assert resp.json()["model"] == "flux-schnell"
    eu_call = next(p for m, u, p in upstream.calls if "eu.example" in u)
    assert eu_call["model"] == "flux-schnell" and eu_call["size"] == "512x512"


def test_chain_respects_production_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    """In production only backends of PRODUCTION_ALLOWED_PROVIDERS count (EU pinning)."""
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
    assert [b.name for b in image_backends.build_image_chain(s2, pinned_model=None)] == [
        "ovh",
        "mistral_lp",
    ]
    assert image_backends.configured_replacements(s2) == ["mistral_lp"]
    assert image_backends.configured_replacements(Settings(_env_file=None)) == []


def test_mistral_image_cost_is_metered_per_image() -> None:
    from app.providers.mistral_lp_pricing import cost_usd, is_priced

    assert is_priced(MISTRAL_IMAGE_MODEL)
    assert cost_usd(MISTRAL_IMAGE_MODEL, 0, 0, n_images=3) == pytest.approx(0.30)
    assert cost_usd(MISTRAL_IMAGE_MODEL, 0, 0) == 0.0
