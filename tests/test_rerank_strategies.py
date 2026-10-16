# AUDITED-2026-10-16 (orkoprox-rerank-perfekt-1016): Tiefen-Audit, Datei vollstaendig gelesen.
"""Rerank-Strategien (embedding / llm / embedding_llm), Kette, Budget, Cache.

Alle Tests laufen gegen einen Fake-OVH-Provider (kein Netz). Die Registry wird
wie in ``test_embedding_model_selection.py`` aufgebaut: der Fake ersetzt
``registry._providers["ovh"]``.
"""

from __future__ import annotations

import asyncio
import logging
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
from app.providers.reranker import (
    EmbeddingStrategy,
    EmbeddingVectorCache,
    RerankEngine,
    embedding_profile,
    truncate_text,
)
from app.providers.router import ProviderRegistry, _ProviderState

# Gezielte Vektoren: Kosinus zur Query [1, 0] → close > mid > far.
_VECTORS: dict[str, list[float]] = {
    "q": [1.0, 0.0],
    "close": [1.0, 0.1],
    "mid": [1.0, 1.0],
    "far": [0.0, 1.0],
}


def _vector_for(text: str) -> list[float]:
    """Deterministischer Vektor je Text; eine Query-Instruktion wird abgestreift."""
    if text.startswith("Instruct:"):
        text = text.rsplit("Query: ", 1)[-1]
    return _VECTORS.get(text, [1.0, 0.5])


class _FakeOvh(BaseProvider):
    """Fake-OVH: Embeddings (gezielte Vektoren) + Chat (festes Reply)."""

    def __init__(self) -> None:
        self.name = "ovh"
        self.capabilities = ProviderCapabilities()
        self.embedding_calls: list[list[str]] = []
        # Modell je embeddings-Call (parallel zu embedding_calls)
        self.embedding_models: list[str] = []
        self.chat_payloads: list[dict[str, Any]] = []
        self.embed_delay_s = 0.0
        # Optional: Verzoegerung je Call der Reihe nach (danach embed_delay_s).
        self.embed_delay_seq: list[float] = []
        # Optional: Fehler je Call der Reihe nach (None = kein Fehler).
        self.embed_error_seq: list[ProviderError | None] = []
        self.embed_error: ProviderError | None = None
        self.chat_error: ProviderError | None = None
        self.chat_reply = "0:3"

    async def chat_completions_stream(self, payload, ctx):  # type: ignore[override]
        raise AssertionError("stream not expected")
        yield b""

    async def embeddings(self, payload: dict[str, Any], ctx):  # type: ignore[override]
        inputs = list(payload["input"])
        self.embedding_calls.append(inputs)
        self.embedding_models.append(str(payload["model"]))
        delay = self.embed_delay_seq.pop(0) if self.embed_delay_seq else self.embed_delay_s
        if delay:
            await asyncio.sleep(delay)
        error = self.embed_error_seq.pop(0) if self.embed_error_seq else self.embed_error
        if error is not None:
            raise error
        return {
            "object": "list",
            "model": payload["model"],
            "data": [
                {"object": "embedding", "index": i, "embedding": _vector_for(t)}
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


def _live_engine(registry: ProviderRegistry) -> RerankEngine:
    """Die von registry.rerank() angelegte Engine (nach dem ersten Aufruf gesetzt)."""
    engine = registry._rerank_engine
    assert engine is not None
    return engine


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
    assert len(fake.embedding_calls) == 3  # 31 Eingaben → 12 + 12 + 7
    assert all(len(call) <= 12 for call in fake.embedding_calls)
    assert fake.embedding_calls[0][0] == "q"
    assert sum(len(call) for call in fake.embedding_calls) == 31


@pytest.mark.asyncio
async def test_embedding_default_model_has_no_query_instruction() -> None:
    # bge-m3-Profil: Template "{query}" → Query unveraendert.
    registry, fake = _registry()
    await _rerank(registry, ["close"])
    assert fake.embedding_calls[0][0] == "q"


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
    assert "chat_template_kwargs" not in payload  # OVH: 400 bei jedem Chat-Modell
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
    text = (
        "Titel Mastermind\n"
        + "fuellwort " * 300
        + "Stornierung kostenfrei bis 14 Tage "
        + "rest " * 100
    )
    head_only, _ = truncate_text(text, 32)
    assert "Stornierung" not in head_only
    cut, was_truncated = truncate_text(
        text, 32, query="Wie funktioniert die Stornierung?", ellipsis=True
    )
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
    assert len(_live_engine(registry).cache) == 2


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


# ─── 9. Vektor-Cache, Profile, embedding_hq, Warm-up ─────────────────────────

_HQ_MODEL = "bge-multilingual-gemma2"
_INSTRUCT_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def log_messages():
    """Sammelt die Meldungen des Proxy-Loggers (unabhaengig von propagate)."""
    target = logging.getLogger("llm-unified-proxy")
    handler = _ListHandler()
    old_level = target.level
    target.addHandler(handler)
    target.setLevel(logging.INFO)
    yield handler.messages
    target.removeHandler(handler)
    target.setLevel(old_level)


def _hq_calls(fake: _FakeOvh) -> list[list[str]]:
    """Embedding-Calls, die an das HQ-Modell gingen."""
    return [
        c
        for c, m in zip(fake.embedding_calls, fake.embedding_models, strict=True)
        if m == _HQ_MODEL
    ]


def _engine(registry: ProviderRegistry) -> RerankEngine:
    engine = RerankEngine(registry)
    registry._rerank_engine = engine
    return engine


def _docs(n: int) -> list[str]:
    return [f"d{i}" for i in range(n)]


def test_vector_cache_normalises_to_float32() -> None:
    cache = EmbeddingVectorCache(ttl_s=60, max_bytes=10_000)
    cache.put("m", "text", [3.0, 4.0])
    vec = cache.get("m", "text")
    assert vec is not None
    assert vec.typecode == "f"
    assert list(vec) == pytest.approx([0.6, 0.8])
    assert len(cache) == 1
    assert cache.bytes_used == 2 * 4 + 64
    # Modell ist Teil des Schluessels.
    assert cache.get("other", "text") is None


def test_vector_cache_zero_vector_stays_zero() -> None:
    cache = EmbeddingVectorCache(ttl_s=60, max_bytes=10_000)
    cache.put("m", "leer", [0.0, 0.0, 0.0])
    vec = cache.get("m", "leer")
    assert vec is not None and list(vec) == [0.0, 0.0, 0.0]


def test_vector_cache_evicts_lru_over_byte_budget() -> None:
    entry = 2 * 4 + 64  # 2 float32 + Overhead-Schaetzwert
    cache = EmbeddingVectorCache(ttl_s=60, max_bytes=2 * entry + 6)  # Platz fuer 2 Eintraege
    cache.put("m", "a", [1.0, 0.0])
    cache.put("m", "b", [0.0, 1.0])
    assert cache.get("m", "a") is not None  # a ist jetzt juenger als b
    cache.put("m", "c", [1.0, 1.0])

    assert cache.get("m", "b") is None  # aeltester Eintrag verdraengt
    assert cache.get("m", "a") is not None
    assert cache.get("m", "c") is not None
    assert len(cache) == 2
    assert cache.bytes_used == 2 * entry


def test_vector_cache_entry_larger_than_budget_is_not_stored() -> None:
    cache = EmbeddingVectorCache(ttl_s=60, max_bytes=100)
    cache.put("m", "gross", [1.0] * 100)  # 464 Byte > 100
    assert len(cache) == 0 and cache.bytes_used == 0


def test_vector_cache_ttl_expiry_removes_entry() -> None:
    cache = EmbeddingVectorCache(ttl_s=10, max_bytes=10_000)
    now = [1000.0]
    cache._clock = lambda: now[0]
    cache.put("m", "a", [1.0, 0.0])
    now[0] = 1009.0
    assert cache.get("m", "a") is not None
    now[0] = 1011.0
    assert cache.get("m", "a") is None
    assert len(cache) == 0
    assert cache.bytes_used == 0


@pytest.mark.parametrize(("ttl_s", "max_bytes"), [(0, 10_000), (60, 0), (-1, 10_000)])
def test_vector_cache_disabled(ttl_s: int, max_bytes: int) -> None:
    cache = EmbeddingVectorCache(ttl_s=ttl_s, max_bytes=max_bytes)
    assert cache.enabled is False
    cache.put("m", "a", [1.0, 0.0])
    assert cache.get("m", "a") is None
    assert len(cache) == 0 and cache.bytes_used == 0


@pytest.mark.asyncio
async def test_embedding_second_call_sends_only_the_query() -> None:
    registry, fake = _registry(rerank_cache_ttl_s=0)  # Score-Cache aus → Strategie laeuft erneut
    docs = ["far", "close", "mid"]
    first = await _rerank(registry, docs)
    assert first["usage"]["prompt_tokens"] == 40
    assert len(_live_engine(registry).vector_cache) == 3

    second = await _rerank(registry, docs)
    assert fake.embedding_calls[-1] == ["q"]  # nur die Query, nie im Cache
    assert second["usage"]["prompt_tokens"] == 10  # nur tatsaechlich gesendete Eingaben
    assert _order(second) == _order(first) == [1, 2, 0]
    # Der Query-Vektor wird nicht gecacht.
    assert len(_live_engine(registry).vector_cache) == 3


@pytest.mark.asyncio
async def test_embedding_vectors_are_shared_across_queries() -> None:
    registry, fake = _registry(rerank_cache_ttl_s=0)
    docs = ["far", "close", "mid"]
    await _rerank(registry, docs, query="q")
    await _rerank(registry, docs, query="mid")
    assert fake.embedding_calls[-1] == ["mid"]


@pytest.mark.asyncio
async def test_embedding_sends_only_missing_documents_plus_query() -> None:
    registry, fake = _registry(rerank_cache_ttl_s=0)
    await _rerank(registry, ["far", "close"])
    data = await _rerank(registry, ["far", "close", "mid"])
    assert fake.embedding_calls[-1] == ["q", "mid"]
    assert data["usage"]["prompt_tokens"] == 20
    assert _order(data) == [1, 2, 0]


@pytest.mark.asyncio
async def test_embedding_vector_cache_off_sends_everything_again() -> None:
    registry, fake = _registry(rerank_cache_ttl_s=0, rerank_vector_cache_max_mb=0)
    await _rerank(registry, ["far", "close"])
    await _rerank(registry, ["far", "close"])
    assert fake.embedding_calls[-1] == ["q", "far", "close"]
    assert len(_live_engine(registry).vector_cache) == 0


@pytest.mark.asyncio
async def test_embedding_without_engine_has_no_vector_cache() -> None:
    registry, fake = _registry()
    strategy = EmbeddingStrategy(registry)  # direkt, ohne Engine
    docs = ["far", "close"]
    await strategy.score("q", docs, _ctx(), 5.0)
    again = await strategy.score("q", docs, _ctx(), 5.0)
    assert fake.embedding_calls == [["q", "far", "close"], ["q", "far", "close"]]
    assert again.prompt_tokens == 30


@pytest.mark.asyncio
async def test_embedding_duplicate_documents_are_embedded_once() -> None:
    registry, fake = _registry()
    data = await _rerank(registry, ["close", "far", "close"])
    assert fake.embedding_calls == [["q", "close", "far"]]
    by_index = {r["index"]: r["relevance_score"] for r in data["results"]}
    assert by_index[0] == by_index[2]


@pytest.mark.asyncio
async def test_embedding_llm_shares_the_vector_cache() -> None:
    registry, fake = _registry(rerank_chain="embedding_llm", rerank_cache_ttl_s=0)
    await _rerank(registry, ["far", "close", "mid"])
    await _rerank(registry, ["far", "close", "mid"])
    assert fake.embedding_calls[-1] == ["q"]


def test_embedding_profile_lookup_is_case_insensitive_with_default() -> None:
    m3 = embedding_profile("BGE-M3")
    assert (m3.query_template, m3.calib_center, m3.calib_scale) == ("{query}", 0.478, 0.02)
    gemma = embedding_profile("BGE-Multilingual-Gemma2")
    assert gemma.query_template == _INSTRUCT_PREFIX + "{query}"
    assert (gemma.calib_center, gemma.calib_scale) == (0.281, 0.05)
    assert embedding_profile("qwen3-embedding-8b").query_template == gemma.query_template
    unknown = embedding_profile("mystery-embedder")
    assert (unknown.query_template, unknown.calib_center, unknown.calib_scale) == (
        "{query}",
        0.5,
        0.08,
    )


@pytest.mark.asyncio
async def test_profile_instruction_only_on_query_not_on_documents() -> None:
    registry, fake = _registry(rerank_chain="embedding_hq")
    docs = ["far", "close", "mid"]
    data = await _rerank(registry, docs)
    assert data["strategy"] == "embedding_hq"
    assert data["model"] == _HQ_MODEL
    assert fake.embedding_calls == [[_INSTRUCT_PREFIX + "q", *docs]]
    assert _order(data) == [1, 2, 0]


@pytest.mark.asyncio
async def test_profile_query_with_curly_braces_does_not_crash() -> None:
    registry, fake = _registry(rerank_chain="embedding_hq")
    query = "Was bedeutet {query} oder {0} bzw. {x} und } { ?"
    await _rerank(registry, ["close"], query=query)
    assert fake.embedding_calls[0][0] == _INSTRUCT_PREFIX + query
    assert fake.embedding_calls[0][1] == "close"


@pytest.mark.asyncio
async def test_unknown_embedding_model_uses_default_profile() -> None:
    registry, fake = _registry(rerank_embedding_model="mystery-embedder")
    data = await _rerank(registry, ["close"])
    assert fake.embedding_calls[0] == ["q", "close"]  # keine Instruktion
    assert data["model"] == "mystery-embedder"
    assert fake.embedding_models[0] == "mystery-embedder"


@pytest.mark.asyncio
async def test_hq_cold_falls_back_to_embedding_then_runs_warm(
    log_messages: list[str],
) -> None:
    registry, fake = _registry(rerank_chain="embedding_hq,embedding")
    docs = _docs(10)  # > 4 kalte Dokumente
    first = await _rerank(registry, docs)

    assert first["strategy"] == "embedding"
    assert [a["outcome"] for a in first["attempts"]] == ["cold_cache", "ok"]
    assert not registry._is_cooling_down("rerank", scope="embedding_hq")
    assert any("rerank_strategy_cold" in m for m in log_messages)
    assert not any("rerank_strategy_failed" in m for m in log_messages)

    engine = _live_engine(registry)
    await asyncio.gather(*list(engine._warm_tasks))
    assert _hq_calls(fake) == [docs]  # Warm-up: nur Dokumente, ohne Instruktion, ein Call
    assert not engine._warm_inflight
    assert any("rerank_warmup_done" in m for m in log_messages)

    second = await _rerank(registry, docs)
    assert second["strategy"] == "embedding_hq"
    assert second["model"] == _HQ_MODEL
    assert [a["outcome"] for a in second["attempts"]] == ["ok"]
    assert _hq_calls(fake)[-1] == [_INSTRUCT_PREFIX + "q"]  # nur noch die Query
    assert second["usage"]["prompt_tokens"] == 10


@pytest.mark.asyncio
async def test_hq_cold_error_details_and_no_upstream_call() -> None:
    registry, fake = _registry(rerank_chain="embedding_hq")
    engine = _engine(registry)
    strategy = engine._strategy("embedding_hq")
    with pytest.raises(ProviderError) as info:
        await strategy.score("q", _docs(10), _ctx(), 5.0)
    assert info.value.status_code == 503
    assert info.value.code == "rerank_cold_cache"
    assert info.value.details == {"missing": 10, "warming": True}
    assert fake.embedding_calls == []  # sofort, ohne Upstream-Call (Warm-up laeuft noch nicht)
    await asyncio.gather(*list(engine._warm_tasks))


@pytest.mark.asyncio
async def test_hq_only_chain_cold_is_unavailable_without_cooldown() -> None:
    registry, _ = _registry(rerank_chain="embedding_hq")
    with pytest.raises(ProviderError) as info:
        await _rerank(registry, _docs(10))
    assert info.value.code == "rerank_unavailable"
    assert info.value.details["attempts"][0]["outcome"] == "cold_cache"
    assert not registry._is_cooling_down("rerank", scope="embedding_hq")
    await asyncio.gather(*list(_live_engine(registry)._warm_tasks))


@pytest.mark.asyncio
async def test_hq_within_max_cold_computes_synchronously() -> None:
    registry, fake = _registry(rerank_chain="embedding_hq,embedding")
    docs = _docs(4)  # genau die Grenze
    data = await _rerank(registry, docs)
    assert data["strategy"] == "embedding_hq"
    assert [a["outcome"] for a in data["attempts"]] == ["ok"]
    assert not _live_engine(registry)._warm_tasks
    assert _hq_calls(fake) == [[_INSTRUCT_PREFIX + "q", *docs]]


@pytest.mark.asyncio
async def test_hq_max_cold_setting_moves_the_threshold() -> None:
    registry, _ = _registry(
        rerank_chain="embedding_hq,embedding", rerank_embedding_hq_max_cold_documents=2
    )
    warm = await _rerank(registry, _docs(2))
    assert warm["strategy"] == "embedding_hq"
    cold = await _rerank(registry, ["x1", "x2", "x3"])
    assert cold["attempts"][0]["outcome"] == "cold_cache"
    await asyncio.gather(*list(_live_engine(registry)._warm_tasks))


@pytest.mark.asyncio
async def test_hq_with_vector_cache_off_behaves_like_embedding() -> None:
    registry, fake = _registry(rerank_chain="embedding_hq,embedding", rerank_vector_cache_max_mb=0)
    data = await _rerank(registry, _docs(10))
    assert data["strategy"] == "embedding_hq"
    assert [a["outcome"] for a in data["attempts"]] == ["ok"]
    assert not _live_engine(registry)._warm_tasks
    assert len(_hq_calls(fake)) == 1


@pytest.mark.asyncio
async def test_hq_cold_with_warmup_disabled_raises_but_does_not_warm() -> None:
    registry, fake = _registry(rerank_chain="embedding_hq", rerank_warmup_enabled=False)
    engine = _engine(registry)
    with pytest.raises(ProviderError) as info:
        await engine._strategy("embedding_hq").score("q", _docs(10), _ctx(), 5.0)
    assert info.value.code == "rerank_cold_cache"
    assert info.value.details == {"missing": 10, "warming": False}
    assert not engine._warm_tasks and not engine._warm_inflight
    assert fake.embedding_calls == []


@pytest.mark.asyncio
async def test_warmup_dedupes_same_cold_documents() -> None:
    registry, fake = _registry()
    fake.embed_delay_s = 0.05  # Task bleibt zwischen den beiden Aufrufen in-flight
    engine = _engine(registry)
    docs = _docs(10)

    assert engine.schedule_warmup(_HQ_MODEL, docs, "r1") is True
    assert engine.schedule_warmup(_HQ_MODEL, docs, "r2") is True  # laeuft schon
    assert len(engine._warm_tasks) == 1
    assert len(engine._warm_inflight) == 10
    await asyncio.gather(*list(engine._warm_tasks))

    assert len(_hq_calls(fake)) == 1
    assert not engine._warm_inflight and not engine._warm_tasks
    assert len(engine.vector_cache) == 10
    # Alles gecacht → nichts mehr zu tun.
    assert engine.schedule_warmup(_HQ_MODEL, docs, "r3") is False
    assert not engine._warm_tasks


@pytest.mark.asyncio
async def test_warmup_only_embeds_not_yet_cached_documents_in_batches() -> None:
    registry, fake = _registry(rerank_embedding_batch=2)
    engine = _engine(registry)
    engine.vector_cache.put(_HQ_MODEL, "d0", [1.0, 0.0])
    assert engine.schedule_warmup(_HQ_MODEL, _docs(6), "r1") is True
    await asyncio.gather(*list(engine._warm_tasks))
    assert _hq_calls(fake) == [["d1", "d2"], ["d3", "d4"], ["d5"]]
    assert len(engine.vector_cache) == 6


@pytest.mark.asyncio
async def test_warmup_pending_cap_schedules_nothing() -> None:
    registry, fake = _registry(rerank_warmup_max_pending_documents=1)
    engine = _engine(registry)
    assert engine.schedule_warmup(_HQ_MODEL, ["a", "b"], "r1") is False
    assert not engine._warm_tasks and not engine._warm_inflight
    assert fake.embedding_calls == []

    # Genau am Deckel geht noch; ein weiteres Dokument darueber nicht mehr.
    assert engine.schedule_warmup(_HQ_MODEL, ["a"], "r2") is True
    assert engine.schedule_warmup(_HQ_MODEL, ["c"], "r3") is False
    assert len(engine._warm_tasks) == 1
    await asyncio.gather(*list(engine._warm_tasks))
    assert not engine._warm_inflight


@pytest.mark.asyncio
async def test_warmup_failure_is_logged_not_raised(log_messages: list[str]) -> None:
    registry, fake = _registry()
    fake.embed_error = ProviderError("net", status_code=502, code="upstream_network_error")
    engine = _engine(registry)
    assert engine.schedule_warmup(_HQ_MODEL, _docs(3), "r1") is True

    results = await asyncio.gather(*list(engine._warm_tasks), return_exceptions=True)
    assert results == [None]  # Task endet ohne Exception
    assert not engine._warm_inflight and not engine._warm_tasks
    assert len(engine.vector_cache) == 0
    assert any("rerank_warmup_failed" in m for m in log_messages)
    # Nach dem Fehler darf erneut eingeplant werden (kein haengender in-flight-Schluessel).
    fake.embed_error = None
    assert engine.schedule_warmup(_HQ_MODEL, _docs(3), "r2") is True
    await asyncio.gather(*list(engine._warm_tasks))
    assert len(engine.vector_cache) == 3


@pytest.mark.asyncio
async def test_warmup_is_skipped_when_vector_cache_is_off() -> None:
    registry, fake = _registry(rerank_vector_cache_max_mb=0)
    engine = _engine(registry)
    assert engine.schedule_warmup(_HQ_MODEL, _docs(3), "r1") is False
    assert not engine._warm_tasks
    assert fake.embedding_calls == []


@pytest.mark.asyncio
async def test_run_updates_vector_cache_limits_from_settings() -> None:
    registry, _ = _registry(rerank_vector_cache_ttl_s=123, rerank_vector_cache_max_mb=3)
    await _rerank(registry, ["close"])
    cache = _live_engine(registry).vector_cache
    assert cache.ttl_s == 123
    assert cache.max_bytes == 3 * 1024 * 1024


def test_default_chain_starts_with_embedding_hq() -> None:
    settings = Settings(proxy_api_keys="")
    assert settings.rerank_chain_list == ["embedding_hq", "embedding", "cross_encoder"]


# ─── 10. Endpoint ────────────────────────────────────────────────────────────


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


# ─── Kuerzungsart je Strategie ───────────────────────────────────────────────

# 4 Tokens Kopf ("Kopf" + Fueller), danach ein Treffer tief im Text.
_LONG_DOC = "Kopfzeile " + "fueller " * 40 + "Stornierung geht so " + "rest " * 40


@pytest.mark.asyncio
async def test_embedding_cut_is_query_independent_so_vectors_hit_across_queries() -> None:
    registry, fake = _registry(rerank_cache_ttl_s=0)
    first = await _rerank(registry, [_LONG_DOC], query="Stornierung", max_doc_tokens=32)
    second = await _rerank(registry, [_LONG_DOC], query="Kopfzeile", max_doc_tokens=32)
    head, was_truncated = truncate_text(_LONG_DOC, 32)
    assert was_truncated
    assert fake.embedding_calls[0] == ["Stornierung", head]  # Kopfschnitt, nicht query-zentriert
    assert fake.embedding_calls[1] == ["Kopfzeile"]  # Dokument-Vektor aus dem Cache
    assert first["truncated_documents"] == second["truncated_documents"] == 1


@pytest.mark.asyncio
async def test_llm_cut_is_query_centred() -> None:
    registry, fake = _registry(rerank_chain="llm", rerank_llm_doc_tokens=2048)
    await _rerank(registry, [_LONG_DOC], query="Stornierung", max_doc_tokens=32)
    centred, _ = truncate_text(_LONG_DOC, 32, query="Stornierung")
    assert "Stornierung geht so" in centred
    user = fake.chat_payloads[0]["messages"][1]["content"]
    assert " ".join(centred.split()) in user


# ─── Hedging im synchronen Embedding-Pfad ────────────────────────────────────


@pytest.mark.asyncio
async def test_hedge_slow_batch_is_sent_twice_and_first_answer_wins(
    log_messages: list[str],
) -> None:
    registry, fake = _registry(rerank_embedding_hedge_ms=50)
    fake.embed_delay_seq = [2.0, 0.0]  # erster Request haengt, der Hedge ist sofort da
    t0 = time.perf_counter()
    data = await _rerank(registry, ["far", "close", "mid"])
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert _order(data) == [1, 2, 0]
    assert fake.embedding_calls == [["q", "far", "close", "mid"]] * 2
    assert any("rerank_embedding_hedged" in m for m in log_messages)


@pytest.mark.asyncio
async def test_hedge_off_waits_for_the_single_request() -> None:
    registry, fake = _registry(rerank_embedding_hedge_ms=0)
    fake.embed_delay_seq = [0.2]
    await _rerank(registry, ["far", "close"])
    assert len(fake.embedding_calls) == 1


@pytest.mark.asyncio
async def test_hedge_fast_error_is_not_hedged() -> None:
    registry, fake = _registry(rerank_embedding_hedge_ms=50, rerank_chain="embedding")
    fake.embed_error_seq = [ProviderError("boom", status_code=400, code="bad_request")]
    with pytest.raises(ProviderError):
        await _rerank(registry, ["far", "close"])
    assert len(fake.embedding_calls) == 1


@pytest.mark.asyncio
async def test_hedge_slow_first_succeeds_when_hedge_fails() -> None:
    registry, fake = _registry(rerank_embedding_hedge_ms=50)
    fake.embed_delay_seq = [0.2, 0.0]
    fake.embed_error_seq = [None, ProviderError("boom", status_code=500, code="upstream_error")]
    data = await _rerank(registry, ["far", "close"])
    assert data["strategy"] == "embedding"
    assert len(fake.embedding_calls) == 2


def test_default_embedding_batch_respects_ovh_maximum() -> None:
    s = Settings(proxy_api_keys="")
    assert 1 <= s.rerank_embedding_batch <= 25
