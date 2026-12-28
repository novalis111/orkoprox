"""Contract tests for the /v1/rerank endpoint (sidecar / cross_encoder path).

The chain is pinned to strategy ``cross_encoder`` (TEI sidecar, `reranker`
provider). The strategies ``embedding_hq`` / ``embedding`` / ``llm`` /
``embedding_llm``, budget and cache are tested in
``tests/test_rerank_strategies.py``. There are NO real network calls; httpx is
mocked.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest


class _FakeResponse:
    """Minimal httpx.Response substitute for the TEI rerank answer."""

    def __init__(self, status_code: int, json_body: Any) -> None:
        self.status_code = status_code
        self._json_body = json_body
        self.content = b"{}"

    def json(self) -> Any:
        return self._json_body


class _FakeAsyncClient:
    """Mocks httpx.AsyncClient with a given answer.

    ``behaviour`` controls the error case:
      - "ok": returns ``json_body``
      - "timeout": raises httpx.TimeoutException
      - "transport": raises httpx.ConnectError (sidecar down)
      - "http_error": returns status_code 500
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.behaviour: str = _FakeAsyncClient.behaviour
        self.json_body: Any = _FakeAsyncClient.json_body

    behaviour: str = "ok"
    json_body: Any = []

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        if self.behaviour == "timeout":
            raise httpx.TimeoutException("mock timeout")
        if self.behaviour == "transport":
            raise httpx.ConnectError("mock connection refused")
        if self.behaviour == "http_error":
            return _FakeResponse(500, {})
        return _FakeResponse(200, self.json_body)


def _install_fake_httpx(
    monkeypatch: pytest.MonkeyPatch,
    behaviour: str,
    json_body: Any,
) -> None:
    """Patches httpx.AsyncClient in the reranker provider module.

    Also enables ``reranker_enabled`` in the settings the router consults (the
    sidecar is OFF by default, but these tests check the ACTIVE path). The chain is
    pinned to ``cross_encoder`` (the default chain would call OVH).
    """
    import app.main as main_mod
    import app.providers.reranker as reranker_mod

    _FakeAsyncClient.behaviour = behaviour
    _FakeAsyncClient.json_body = json_body
    monkeypatch.setattr(reranker_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        main_mod.provider_registry.settings, "reranker_enabled", True, raising=False
    )
    monkeypatch.setattr(
        main_mod.provider_registry.settings, "rerank_chain", "cross_encoder", raising=False
    )


# ─── Disabled-by-default guard ───────────────────────────────────────────────


def test_rerank_disabled_by_default_returns_503(client, monkeypatch):
    """The reranker sidecar is OFF by default. Without RERANKER_ENABLED=true /v1/rerank
    must answer a clean 503 instead of dialling a sidecar that never started.
    """
    import app.main as main_mod

    monkeypatch.setattr(
        main_mod.provider_registry.settings, "reranker_enabled", False, raising=False
    )
    # Only cross_encoder configured + sidecar off → chain empty → 503.
    monkeypatch.setattr(
        main_mod.provider_registry.settings, "rerank_chain", "cross_encoder", raising=False
    )
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a", "b"]},
    )
    assert response.status_code == 503


# ─── Auth-Guard ────────────────────────────────────────────────────────────


def test_rerank_requires_auth(client):
    response = client.post(
        "/v1/rerank",
        json={
            "model": "rerank",
            "query": "what is python",
            "documents": ["python is a snake", "python is a language"],
        },
    )
    assert response.status_code in (401, 403)


# ─── Schema-Validation ─────────────────────────────────────────────────────


def test_rerank_rejects_empty_documents(client):
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": []},
    )
    assert response.status_code == 422


def test_rerank_rejects_empty_query(client):
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "  ", "documents": ["a"]},
    )
    assert response.status_code == 422


def test_rerank_rejects_missing_model(client):
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"query": "q", "documents": ["a"]},
    )
    assert response.status_code == 422


def test_rerank_rejects_invalid_top_n(client):
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a"], "top_n": 0},
    )
    assert response.status_code == 422


# ─── Happy Path / Contract ─────────────────────────────────────────────────


def test_rerank_returns_cohere_compatible_contract(client, monkeypatch):
    # TEI returns [{"index", "score"}, ...] — deliberately unsorted input; the provider
    # must sort by relevance_score descending.
    _install_fake_httpx(
        monkeypatch,
        "ok",
        [
            {"index": 0, "score": 0.12},
            {"index": 1, "score": 0.95},
            {"index": 2, "score": 0.40},
        ],
    )
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={
            "model": "rerank",
            "query": "what is python",
            "documents": [
                "a snake species",
                "a programming language",
                "a comedy group",
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    assert "model" in body
    results = body["results"]
    assert len(results) == 3
    # sorted by relevance_score descending
    scores = [r["relevance_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0]["index"] == 1
    # without return_documents no document field
    assert results[0].get("document") is None
    # labelling of the strategy chain
    assert body["strategy"] == "cross_encoder"
    assert body["provider"] == "reranker"
    assert body["degraded"] is False
    assert body["partial_fallback"] is None
    assert response.headers["x-rerank-strategy"] == "cross_encoder"
    assert response.headers["x-rerank-degraded"] == "false"


def test_rerank_top_n_truncates(client, monkeypatch):
    _install_fake_httpx(
        monkeypatch,
        "ok",
        [
            {"index": 0, "score": 0.10},
            {"index": 1, "score": 0.90},
            {"index": 2, "score": 0.50},
        ],
    )
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={
            "model": "rerank",
            "query": "q",
            "documents": ["d0", "d1", "d2"],
            "top_n": 2,
        },
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert results[0]["index"] == 1
    assert results[1]["index"] == 2


def test_rerank_return_documents_attaches_text(client, monkeypatch):
    _install_fake_httpx(
        monkeypatch,
        "ok",
        [{"index": 0, "score": 0.80}, {"index": 1, "score": 0.20}],
    )
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={
            "model": "rerank",
            "query": "q",
            "documents": ["first doc", "second doc"],
            "return_documents": True,
        },
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert results[0]["document"]["text"] == "first doc"
    assert results[1]["document"]["text"] == "second doc"


# ─── Sidecar-Fehlerfaelle ──────────────────────────────────────────────────


def test_rerank_sidecar_down_returns_clean_error(client, monkeypatch):
    _install_fake_httpx(monkeypatch, "transport", [])
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a", "b"]},
    )
    assert response.status_code == 503
    body = response.json()
    # All strategies of the chain failed → 503 rerank_unavailable; the single error is
    # in details.attempts.
    assert body.get("code") == "rerank_unavailable"
    attempts = body["details"]["attempts"]
    assert attempts[0]["strategy"] == "cross_encoder"
    assert attempts[0]["outcome"] == "rerank_unavailable"


def test_rerank_sidecar_timeout_returns_504(client, monkeypatch):
    _install_fake_httpx(monkeypatch, "timeout", [])
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a", "b"]},
    )
    assert response.status_code == 504
    assert response.json().get("code") == "rerank_budget_exceeded"
    assert response.json()["details"]["attempts"][0]["outcome"] == "rerank_timeout"


def test_rerank_sidecar_http_error_returns_503(client, monkeypatch):
    _install_fake_httpx(monkeypatch, "http_error", [])
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a", "b"]},
    )
    assert response.status_code == 503
    assert response.json().get("code") == "rerank_unavailable"
    assert response.json()["details"]["attempts"][0]["outcome"] == "rerank_upstream_error"


def test_rerank_disabled_returns_503(client, monkeypatch):
    import app.main

    monkeypatch.setattr(app.main.provider_registry.settings, "reranker_enabled", False)
    monkeypatch.setattr(app.main.provider_registry.settings, "rerank_chain", "cross_encoder")
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a"]},
    )
    assert response.status_code == 503
    assert response.json().get("code") == "reranker_disabled"
