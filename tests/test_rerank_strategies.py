"""Rerank-Strategien (embedding / llm / embedding_llm), Kette, Budget, Cache.

Alle Tests laufen gegen einen Fake-OVH-Provider (kein Netz). Die Registry wird
wie in ``test_embedding_model_selection.py`` aufgebaut: der Fake ersetzt
``registry._providers["ovh"]``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from app.config import Settings
from app.providers.base import (
    BaseProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderRequestContext,
)
from app.providers.reranker import RerankEngine, truncate_text
from app.providers.router import ProviderRegistry, _ProviderState

# Gezielte Vektoren: Kosinus zur Query [1, 0] → close > mid > far.
_VECTORS: dict[str, list[float]] = {
    "q": [1.0, 0.0],
    "close": [1.0, 0.1],
    "mid": [1.0, 1.0],
    "far": [0.0, 1.0],
}


class _FakeOvh(BaseProvider):
    """Fake-OVH: Embeddings (gezielte Vektoren) + Chat (festes Reply)."""

    def __init__(self) -> None:
        self.name = "ovh"
        self.capabilities = ProviderCapabilities()
        self.embedding_calls: list[list[str]] = []
        self.chat_payloads: list[dict[str, Any]] = []
        self.embed_delay_s = 0.0
        self.embed_error: ProviderError | None = None
        self.chat_error: ProviderError | None = None
        self.chat_reply = "0:3"

    async def chat_completions_stream(self, payload, ctx):  # type: ignore[override]
        raise AssertionError("stream not expected")
        yield b""

    async def embeddings(self, payload: dict[str, Any], ctx):  # type: ignore[override]
        inputs = list(payload["input"])
        self.embedding_calls.append(inputs)
        if self.embed_delay_s:
            await asyncio.sleep(self.embed_delay_s)
        if self.embed_error is not None:
            raise self.embed_error
        return {
            "object": "list",
            "model": payload["model"],
            "data": [
                {"object": "embedding", "index": i, "embedding": _VECTORS.get(t, [1.0, 0.5])}
                for i, t in enumerate(inputs)
            ],
            "usage": {"prompt_tokens": 10 * len(inputs), "total_tokens": 10 * len(inputs)},
        }

    async def chat_completions(self, payload: dict[str, Any], ctx):  # type: ignore[override]
        self.chat_payloads.append(payload)
        if self.chat_error is not None:
            raise self.chat_error
        return {
            "choices": [{"message": {"role": "assistant", "content": self.chat_reply}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }


def _ctx() -> ProviderRequestContext:
    return ProviderRequestContext(request_id="t", forward_headers={})


def _registry(**overrides: Any) -> tuple[ProviderRegistry, _FakeOvh]:
    overrides.setdefault("rerank_chain", "embedding")
    settings = Settings(proxy_api_keys="", **overrides)
    registry = ProviderRegistry(settings)
    fake = _FakeOvh()
    registry._providers["ovh"] = fake
    registry._state.setdefault("ovh", _ProviderState())
    return registry, fake


async def _rerank(
    registry: ProviderRegistry,
    documents: list[str],
    *,
    model: str = "rerank",
    query: str = "q",
    **extra: Any,
) -> dict[str, Any]:
    payload = {"model": model, "query": query, "documents": documents, **extra}
    _, _, data, _ = await registry.rerank(model, payload, _ctx())
    return data


def _order(data: dict[str, Any]) -> list[int]:
    return [r["index"] for r in data["results"]]


# ─── 1. embedding ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_embedding_cosine_ranking_and_normalisation() -> None:
    registry, fake = _registry()
    data = await _rerank(registry, ["far", "close", "mid"])

    assert _order(data) == [1, 2, 0]
    scores = [r["relevance_score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert data["strategy"] == "embedding"
    assert data["provider"] == "ovh"
    assert data["model"] == "bge-m3"
    assert data["degraded"] is False
    assert data["partial_fallback"] is None
    assert data["usage"]["prompt_tokens"] == 40  # 1 Query + 3 Dokumente a 10
    assert data["attempts"][0]["outcome"] == "ok"
    # Query steht an Position 0 des (einzigen) Batches.
    assert fake.embedding_calls == [["q", "far", "close", "mid"]]


@pytest.mark.asyncio
async def test_embedding_batches_30_documents() -> None:
    registry, fake = _registry()
    docs = [f"doc{i}" for i in range(30)]
    data = await _rerank(registry, docs)

    assert len(data["results"]) == 30
    assert len(fake.embedding_calls) == 2  # 31 Eingaben → 24 + 7
    assert all(len(call) <= 24 for call in fake.embedding_calls)
    assert fake.embedding_calls[0][0] == "q"
    assert sum(len(call) for call in fake.embedding_calls) == 31


@pytest.mark.asyncio
async def test_embedding_query_prefix_is_applied() -> None:
    registry, fake = _registry(rerank_embedding_query_prefix="query: ")
    await _rerank(registry, ["close"])
    assert fake.embedding_calls[0][0] == "query: q"


# ─── 2. llm ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_llm_parses_grades_and_missing_is_zero() -> None:
    registry, fake = _registry(rerank_chain="llm")
    fake.chat_reply = "0:3\n2:2"  # Dokument 1 und 3 fehlen → Note 0
    data = await _rerank(registry, ["d0", "d1", "d2", "d3"])

    assert data["strategy"] == "llm"
    assert data["model"] == "Mistral-Small-3.2-24B-Instruct-2506"
    # 0 (0.95) > 2 (0.6) > 1 und 3 (0.02, Gleichstand → Eingabereihenfolge)
    assert _order(data) == [0, 2, 1, 3]
    by_index = {r["index"]: r["relevance_score"] for r in data["results"]}
    assert by_index[0] == pytest.approx(0.95)
    assert by_index[2] == pytest.approx(0.6)
    assert by_index[1] == pytest.approx(0.02)
    assert data["usage"]["prompt_tokens"] == 100
    assert data["usage"]["completion_tokens"] == 10


@pytest.mark.asyncio
async def test_llm_only_pool_goes_to_llm_rest_scores_zero() -> None:
    registry, fake = _registry(rerank_chain="llm", rerank_llm_max_documents=2)
    fake.chat_reply = "0:1\n1:3"
    data = await _rerank(registry, ["a", "b", "c", "d"])

    user = fake.chat_payloads[0]["messages"][1]["content"]
    assert "[0] a" in user and "[1] b" in user and "[2]" not in user
    assert _order(data) == [1, 0, 2, 3]
    by_index = {r["index"]: r["relevance_score"] for r in data["results"]}
    assert by_index[2] == 0.0 and by_index[3] == 0.0


@pytest.mark.asyncio
async def test_llm_unparseable_falls_through_to_next_strategy() -> None:
    registry, fake = _registry(rerank_chain="llm,embedding")
    fake.chat_reply = "ich weiss es nicht"
    data = await _rerank(registry, ["far", "close", "mid"])

    assert data["strategy"] == "embedding"
    assert [a["outcome"] for a in data["attempts"]] == ["rerank_llm_unparseable", "ok"]
    assert _order(data) == [1, 2, 0]


@pytest.mark.asyncio
async def test_llm_think_block_is_stripped_before_parsing() -> None:
    registry, fake = _registry(rerank_chain="llm")
    fake.chat_reply = "<think>0:0 vielleicht</think>\n0:3\n1:1"
    data = await _rerank(registry, ["a", "b"])
    by_index = {r["index"]: r["relevance_score"] for r in data["results"]}
    assert by_index[0] == pytest.approx(0.95)
    assert by_index[1] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_llm_qwen3_flags_and_small_max_tokens() -> None:
    registry, fake = _registry(rerank_chain="llm", rerank_llm_model="Qwen3-32B")
    await _rerank(registry, ["a", "b", "c"])

    payload = fake.chat_payloads[0]
    assert payload["model"] == "Qwen3-32B"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["messages"][1]["content"].endswith(" /no_think")
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == 8 * 3 + 32  # NICHT durch den Reasoning-Floor angehoben
    assert payload["stop"] == ["\n\n\n"]


@pytest.mark.asyncio
async def test_llm_gpt_oss_flags() -> None:
    registry, fake = _registry(rerank_chain="llm", rerank_llm_model="gpt-oss-120b")
    await _rerank(registry, ["a", "b"])
    payload = fake.chat_payloads[0]
    assert payload["reasoning_effort"] == "low"
    assert payload["max_tokens"] == 1500
    assert "chat_template_kwargs" not in payload


@pytest.mark.asyncio
async def test_llm_default_model_has_no_special_flags() -> None:
    registry, fake = _registry(rerank_chain="llm")
    await _rerank(registry, ["a"])
    payload = fake.chat_payloads[0]
    assert "chat_template_kwargs" not in payload
    assert "reasoning_effort" not in payload
    assert payload["max_tokens"] == 8 * 1 + 32


def test_truncate_text_word_boundary_and_ellipsis() -> None:
    text = "wort " * 200
    cut, was_truncated = truncate_text(text, 16, ellipsis=True)  # 64 Zeichen
    assert was_truncated
    assert cut.endswith("…")
    assert len(cut) <= 65
    assert not cut[:-1].endswith(" ")
    assert truncate_text("kurz", 16) == ("kurz", False)


def test_truncate_text_query_window_keeps_deep_hit() -> None:
    # Treffer tief im Chunk: ein Kopfschnitt verliert ihn, das Query-Fenster nicht.
    text = "Titel Mastermind\n" + "fuellwort " * 300 + "Stornierung kostenfrei bis 14 Tage " + "rest " * 100
    head_only, _ = truncate_text(text, 32)
    assert "Stornierung" not in head_only
    cut, was_truncated = truncate_text(text, 32, query="Wie funktioniert die Stornierung?", ellipsis=True)
    assert was_truncated
    assert cut.startswith("Titel Mastermind")
    assert "Stornierung kostenfrei" in cut
    assert cut.endswith("…")
    assert len(cut) <= 32 * 4 + 4


def test_truncate_text_query_without_deep_hit_falls_back_to_head() -> None:
    text = "Stornierung vorne " + "fuellwort " * 300
    assert truncate_text(text, 32, query="Stornierung") == truncate_text(text, 32)


# ─── 3. embedding_llm ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_embedding_llm_combines_scores() -> None:
    registry, fake = _registry(rerank_chain="embedding_llm", rerank_llm_max_documents=2)
    # Embedding-Rang: close(1), mid(2), far(0) → Pool = [close, mid]
    fake.chat_reply = "0:1\n1:3"  # close → 1, mid → 3
    data = await _rerank(registry, ["far", "close", "mid"])

    assert data["strategy"] == "embedding_llm"
    assert data["partial_fallback"] is None
    assert data["model"] == "Mistral-Small-3.2-24B-Instruct-2506"
    assert _order(data) == [2, 1, 0]  # mid (LLM 3) vor close (LLM 1) vor far (nicht im Pool)
    by_index = {r["index"]: r["relevance_score"] for r in data["results"]}
    assert by_index[0] < min(by_index[1], by_index[2])
    # Embedding-Tokens getrennt ausgewiesen, Preisbasis = LLM-Tokens.
    assert data["usage"]["prompt_tokens"] == 100
    assert data["usage"]["embedding_tokens"] == 40
    # Das LLM sieht nur den Pool, in Embedding-Reihenfolge.
    user = fake.chat_payloads[0]["messages"][1]["content"]
    assert "[0] close" in user and "[1] mid" in user and "far" not in user


@pytest.mark.asyncio
async def test_embedding_llm_llm_failure_falls_back_to_embedding_ranking() -> None:
    registry, fake = _registry(rerank_chain="embedding_llm")
    fake.chat_error = ProviderError(
        "boom", status_code=502, code="upstream_error", details={"provider_status": 500}
    )
    data = await _rerank(registry, ["far", "close", "mid"])

    assert data["strategy"] == "embedding_llm"
    assert data["partial_fallback"] == "embedding"
    assert data["degraded"] is False
    assert _order(data) == [1, 2, 0]
    assert data["model"] == "bge-m3"
    assert data["attempts"][0]["outcome"] == "ok"
    # Das Teil-Ergebnis darf nicht als volles Ergebnis gecacht werden.
    again = await _rerank(registry, ["far", "close", "mid"])
    assert again["cached_documents"] == 0


@pytest.mark.asyncio
async def test_embedding_llm_unparseable_llm_also_falls_back() -> None:
    registry, fake = _registry(rerank_chain="embedding_llm")
    fake.chat_reply = "keine Ahnung"
    data = await _rerank(registry, ["far", "close", "mid"])
    assert data["partial_fallback"] == "embedding"
    assert _order(data) == [1, 2, 0]


# ─── 4. Budget ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_budget_timeout_moves_on_to_next_strategy() -> None:
    registry, fake = _registry(rerank_chain="embedding,llm")
    fake.embed_delay_s = 5.0
    fake.chat_reply = "1:3\n0:1"
    started = time.perf_counter()
    data = await _rerank(registry, ["a", "b"], max_latency_ms=1000)
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert data["strategy"] == "llm"
    assert [a["outcome"] for a in data["attempts"]] == ["rerank_timeout", "ok"]
    assert _order(data) == [1, 0]
    assert elapsed_ms < 1000 + 200


@pytest.mark.asyncio
async def test_budget_timeout_does_not_start_cooldown() -> None:
    registry, fake = _registry(rerank_chain="embedding")
    fake.embed_delay_s = 5.0
    with pytest.raises(ProviderError):
        await _rerank(registry, ["a"], max_latency_ms=300)
    assert not registry._is_cooling_down("rerank", scope="embedding")


@pytest.mark.asyncio
async def test_budget_is_clamped_to_max() -> None:
    registry, fake = _registry(rerank_chain="embedding", rerank_max_budget_ms=400)
    fake.embed_delay_s = 5.0
    started = time.perf_counter()
    with pytest.raises(ProviderError) as info:
        await _rerank(registry, ["a"], max_latency_ms=30000)
    assert (time.perf_counter() - started) < 1.0
    assert info.value.code == "rerank_budget_exceeded"


# ─── 5. Alle scheitern ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_all_fail_budget_returns_504_with_attempts() -> None:
    registry, fake = _registry(rerank_chain="embedding")
    fake.embed_delay_s = 5.0
    with pytest.raises(ProviderError) as info:
        await _rerank(registry, ["a", "b"], max_latency_ms=300)
    exc = info.value
    assert exc.status_code == 504
    assert exc.code == "rerank_budget_exceeded"
    attempts = exc.details["attempts"]
    assert attempts[0]["strategy"] == "embedding"
    assert attempts[0]["outcome"] == "rerank_timeout"


@pytest.mark.asyncio
async def test_all_fail_upstream_returns_503_and_cooldown_skips_next_time() -> None:
    registry, fake = _registry(rerank_chain="embedding")
    fake.embed_error = ProviderError(
        "net", status_code=502, code="upstream_network_error", retryable=True
    )
    with pytest.raises(ProviderError) as info:
        await _rerank(registry, ["a"])
    assert info.value.status_code == 503
    assert info.value.code == "rerank_unavailable"
    assert info.value.details["attempts"][0]["outcome"] == "rerank_unavailable"

    # Zweiter Aufruf: Strategie im Cooldown → ohne Upstream-Call uebersprungen.
    calls_before = len(fake.embedding_calls)
    with pytest.raises(ProviderError) as info2:
        await _rerank(registry, ["a"])
    assert info2.value.details["attempts"][0]["outcome"] == "skipped_cooldown"
    assert len(fake.embedding_calls) == calls_before


@pytest.mark.asyncio
async def test_cooldown_strategy_is_skipped_and_chain_continues() -> None:
    registry, fake = _registry(rerank_chain="embedding,llm")
    fake.embed_error = ProviderError("net", status_code=502, code="upstream_network_error")
    fake.chat_reply = "0:3"
    first = await _rerank(registry, ["a"])
    assert [a["outcome"] for a in first["attempts"]] == ["rerank_unavailable", "ok"]
    second = await _rerank(registry, ["b"])
    assert [a["outcome"] for a in second["attempts"]] == ["skipped_cooldown", "ok"]


@pytest.mark.asyncio
async def test_all_fail_with_allow_degraded_returns_input_order() -> None:
    registry, fake = _registry(rerank_chain="embedding")
    fake.embed_delay_s = 5.0
    data = await _rerank(
        registry,
        ["a", "b", "c"],
        max_latency_ms=300,
        allow_degraded=True,
        return_documents=True,
    )
    assert data["degraded"] is True
    assert data["provider"] == "none"
    assert data["strategy"] == "none"
    assert _order(data) == [0, 1, 2]
    assert all(r["relevance_score"] is None for r in data["results"])
    assert data["results"][1]["document"]["text"] == "b"
    assert data["attempts"][0]["outcome"] == "rerank_timeout"
    assert data["usage"]["total_tokens"] == 0


# ─── 6. Cache ────────────────────────────────────────────────────────────────


def _install_clock(registry: ProviderRegistry) -> list[float]:
    """Eigene Uhr fuer den Score-Cache (Liste mit einem Element = 'jetzt')."""
    now = [1000.0]
    engine = RerankEngine(registry)
    engine.cache._clock = lambda: now[0]
    registry._rerank_engine = engine
    return now


@pytest.mark.asyncio
async def test_cache_second_identical_call_is_fully_cached() -> None:
    registry, fake = _registry()
    docs = ["far", "close", "mid"]
    first = await _rerank(registry, docs)
    assert first["cached_documents"] == 0
    calls = len(fake.embedding_calls)

    second = await _rerank(registry, docs)
    assert second["cached_documents"] == len(docs)
    assert len(fake.embedding_calls) == calls  # Provider nicht erneut gerufen
    assert _order(second) == _order(first)
    assert second["usage"]["total_tokens"] == 0
    assert second["strategy"] == "embedding"


@pytest.mark.asyncio
async def test_cache_partial_hit_for_embedding_scores_only_missing() -> None:
    registry, fake = _registry()
    await _rerank(registry, ["far", "close"])
    data = await _rerank(registry, ["far", "close", "mid"])
    assert data["cached_documents"] == 2
    assert fake.embedding_calls[-1] == ["q", "mid"]
    assert _order(data) == [1, 2, 0]


@pytest.mark.asyncio
async def test_cache_listwise_only_on_full_hit() -> None:
    registry, fake = _registry(rerank_chain="llm")
    fake.chat_reply = "0:3\n1:1"
    await _rerank(registry, ["a", "b"])
    assert len(fake.chat_payloads) == 1

    hit = await _rerank(registry, ["a", "b"])
    assert hit["cached_documents"] == 2
    assert len(fake.chat_payloads) == 1

    # Andere Liste (auch wenn ein Dokument bekannt ist) → komplett neu bewerten.
    miss = await _rerank(registry, ["a", "c"])
    assert miss["cached_documents"] == 0
    assert len(fake.chat_payloads) == 2


@pytest.mark.asyncio
async def test_cache_ttl_expiry_calls_provider_again() -> None:
    registry, fake = _registry()
    now = _install_clock(registry)
    await _rerank(registry, ["close"])
    await _rerank(registry, ["close"])
    assert len(fake.embedding_calls) == 1

    now[0] += 901  # TTL (900 s) abgelaufen
    data = await _rerank(registry, ["close"])
    assert data["cached_documents"] == 0
    assert len(fake.embedding_calls) == 2


@pytest.mark.asyncio
async def test_cache_disabled_with_ttl_zero() -> None:
    registry, fake = _registry(rerank_cache_ttl_s=0)
    await _rerank(registry, ["close"])
    await _rerank(registry, ["close"])
    assert len(fake.embedding_calls) == 2


@pytest.mark.asyncio
async def test_cache_lru_cap() -> None:
    registry, _fake = _registry(rerank_cache_max_entries=2)
    await _rerank(registry, ["d1", "d2", "d3"])
    assert len(registry._rerank_engine.cache) == 2


# ─── 7. Kuerzung ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_truncation_counts_and_return_documents_has_original() -> None:
    registry, fake = _registry()
    long_doc = "wort " * 1000  # 5000 Zeichen
    data = await _rerank(registry, [long_doc, "kurz"], max_doc_tokens=64, return_documents=True)
    assert data["truncated"] is True
    assert data["truncated_documents"] == 1
    sent = fake.embedding_calls[0][1]
    assert len(sent) <= 64 * 4
    by_index = {r["index"]: r for r in data["results"]}
    assert by_index[0]["document"]["text"] == long_doc  # ORIGINAL, ungekuerzt
    assert by_index[1]["document"]["text"] == "kurz"


@pytest.mark.asyncio
async def test_no_truncation_flags_when_documents_fit() -> None:
    registry, _ = _registry()
    data = await _rerank(registry, ["close", "mid"])
    assert data["truncated"] is False
    assert data["truncated_documents"] == 0


@pytest.mark.asyncio
async def test_top_n_cuts_results() -> None:
    registry, _ = _registry()
    data = await _rerank(registry, ["far", "close", "mid"], top_n=2)
    assert _order(data) == [1, 2]


# ─── 8. Strategiewahl per model ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_explicit_strategy_overrides_chain() -> None:
    registry, fake = _registry(rerank_chain="llm")
    data = await _rerank(registry, ["far", "close"], model="rerank:embedding")
    assert data["strategy"] == "embedding"
    assert fake.chat_payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "rerank",
        "default",
        "bge-reranker-v2-m3",
        "BGE-Reranker-V2-M3",
        "rerank-v3.5",
        "jina-reranker-v2",
    ],
)
async def test_chain_model_names_use_configured_chain(model: str) -> None:
    registry, _ = _registry(rerank_chain="embedding")
    data = await _rerank(registry, ["far", "close"], model=model)
    assert data["strategy"] == "embedding"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["rerank:nonsense", "rerank:"])
async def test_unknown_strategy_is_400(model: str) -> None:
    registry, _ = _registry()
    with pytest.raises(ProviderError) as info:
        await _rerank(registry, ["a"], model=model)
    assert info.value.status_code == 400
    assert info.value.code == "rerank_unknown_strategy"


@pytest.mark.asyncio
async def test_unknown_names_in_chain_are_ignored() -> None:
    registry, _ = _registry(rerank_chain="bogus,embedding")
    data = await _rerank(registry, ["far", "close"])
    assert data["strategy"] == "embedding"
    assert [a["strategy"] for a in data["attempts"]] == ["embedding"]


@pytest.mark.asyncio
async def test_cross_encoder_without_sidecar_leaves_chain_empty() -> None:
    registry, _ = _registry(rerank_chain="cross_encoder", reranker_enabled=False)
    with pytest.raises(ProviderError) as info:
        await _rerank(registry, ["a"])
    assert info.value.status_code == 503
    assert info.value.code == "reranker_disabled"
    with pytest.raises(ProviderError) as info2:
        await _rerank(registry, ["a"], model="rerank:cross_encoder")
    assert info2.value.code == "reranker_disabled"


@pytest.mark.asyncio
async def test_cross_encoder_dropped_from_chain_when_sidecar_off() -> None:
    registry, _ = _registry(rerank_chain="cross_encoder,embedding", reranker_enabled=False)
    data = await _rerank(registry, ["far", "close"])
    assert data["strategy"] == "embedding"
    assert [a["strategy"] for a in data["attempts"]] == ["embedding"]


# ─── 9. Endpoint ─────────────────────────────────────────────────────────────


def _endpoint_with_fake_ovh(client, monkeypatch, **settings_overrides: Any) -> _FakeOvh:
    import app.main as main_mod

    registry = main_mod.provider_registry
    fake = _FakeOvh()
    monkeypatch.setitem(registry._providers, "ovh", fake)
    monkeypatch.setitem(registry._state, "ovh", _ProviderState())
    monkeypatch.setattr(registry.settings, "rerank_chain", "embedding", raising=False)
    for key, value in settings_overrides.items():
        monkeypatch.setattr(registry.settings, key, value, raising=False)
    return fake


def test_endpoint_exposes_strategy_metadata_and_headers(client, monkeypatch):
    _endpoint_with_fake_ovh(client, monkeypatch)
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["far", "close", "mid"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert [r["index"] for r in body["results"]] == [1, 2, 0]
    assert body["strategy"] == "embedding"
    assert body["provider"] == "ovh"
    assert body["model"] == "bge-m3"
    assert isinstance(body["latency_ms"], int)
    assert body["truncated"] is False
    assert body["truncated_documents"] == 0
    assert body["cached_documents"] == 0
    assert body["degraded"] is False
    assert body["partial_fallback"] is None
    assert body["attempts"][0]["outcome"] == "ok"
    assert response.headers["x-rerank-strategy"] == "embedding"
    assert response.headers["x-rerank-degraded"] == "false"
    assert int(response.headers["x-rerank-latency-ms"]) >= 0


def test_endpoint_degraded_header_and_null_scores(client, monkeypatch):
    fake = _endpoint_with_fake_ovh(client, monkeypatch)
    fake.embed_error = ProviderError("net", status_code=502, code="upstream_network_error")
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={
            "model": "rerank",
            "query": "q",
            "documents": ["a", "b"],
            "allow_degraded": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["degraded"] is True
    assert body["provider"] == "none"
    assert [r["relevance_score"] for r in body["results"]] == [None, None]
    assert response.headers["x-rerank-degraded"] == "true"
    assert response.headers["x-rerank-strategy"] == "none"


def test_endpoint_all_fail_returns_attempts_in_details(client, monkeypatch):
    fake = _endpoint_with_fake_ovh(client, monkeypatch)
    fake.embed_error = ProviderError("net", status_code=502, code="upstream_network_error")
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a"]},
    )
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "rerank_unavailable"
    assert body["details"]["attempts"][0]["strategy"] == "embedding"


def test_endpoint_rejects_too_many_documents(client, monkeypatch):
    _endpoint_with_fake_ovh(client, monkeypatch, rerank_max_documents=2)
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a", "b", "c"]},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "rerank_too_many_documents"


def test_endpoint_unknown_strategy_is_400(client, monkeypatch):
    _endpoint_with_fake_ovh(client, monkeypatch)
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank:nope", "query": "q", "documents": ["a"]},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "rerank_unknown_strategy"


@pytest.mark.parametrize(
    "field",
    [
        {"max_latency_ms": 50},
        {"max_latency_ms": 60001},
        {"max_doc_tokens": 8},
        {"max_doc_tokens": 4096},
    ],
)
def test_endpoint_validates_new_request_fields(client, field):
    response = client.post(
        "/v1/rerank",
        headers={"x-api-key": "test-key"},
        json={"model": "rerank", "query": "q", "documents": ["a"], **field},
    )
    assert response.status_code == 422
