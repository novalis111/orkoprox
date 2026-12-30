# AUDITED-2026-12-29 (orkoprox-befund-buendel-1229): Tiefen-Audit, Datei vollstaendig gelesen.
"""The score scale must not depend on the state of the vector cache.

``embedding_hq`` steps aside when cold and ``embedding`` answers instead. Clients
with a fixed ``min_score`` see both, so the two calibrations have to agree.

``fixtures/rerank_calibration_pairs.json``: per query a list of
``[cosine bge-m3, cosine gemma2 (instructed query), relevance grade]`` for the
same query/document pair (47 queries, measured against OVH; numbers only).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.providers.base import BaseProvider, ProviderRequestContext
from app.providers.reranker import RerankEngine
from app.providers.router import ProviderRegistry

_QUERIES: list[list[list[float]]] = json.loads(
    (Path(__file__).parent / "fixtures" / "rerank_calibration_pairs.json").read_text()
)


class _MeasuredOvh(BaseProvider):
    """Embeddings whose cosine to the query is exactly the measured one."""

    name = "ovh"

    def __init__(self, pairs: list[list[float]]) -> None:
        self.pairs = pairs

    async def chat_completions(self, payload: dict[str, Any], ctx: Any) -> dict[str, Any]:
        raise AssertionError("not used")

    async def chat_completions_stream(self, payload: dict[str, Any], ctx: Any):  # type: ignore[override]
        raise AssertionError("not used")
        yield b""

    async def embeddings(self, payload: dict[str, Any], ctx: Any) -> dict[str, Any]:
        column = 1 if "gemma" in payload["model"] else 0
        rows = []
        for index, text in enumerate(payload["input"]):
            cos = self.pairs[int(text[1:])][column] if text.startswith("d") else 1.0
            rows.append({"index": index, "embedding": [cos, math.sqrt(1.0 - cos * cos)]})
        return {"data": rows}


async def _scores(registry: ProviderRegistry, n: int, strategy: str) -> list[float]:
    _, _, data, _ = await registry.rerank(
        "rerank",
        {"query": "q", "documents": [f"d{i}" for i in range(n)]},
        ProviderRequestContext(request_id="t", forward_headers={}),
    )
    assert data["strategy"] == strategy
    by_index = {r["index"]: r["relevance_score"] for r in data["results"]}
    return [by_index[i] for i in range(n)]


def _warm_up(engine: RerankEngine, pairs: list[list[float]], n: int) -> None:
    for i, pair in enumerate(pairs[:n]):
        vector = [pair[1], math.sqrt(1.0 - pair[1] ** 2)]
        engine.vector_cache.put("bge-multilingual-gemma2", f"d{i}", vector)


async def _cold_and_warm() -> list[tuple[list[float], list[float], list[float]]]:
    """Per query: (grades, cold fallback scores, warm scores) through the engine."""
    out = []
    for pairs in _QUERIES:
        registry = ProviderRegistry(
            Settings(
                rerank_chain="embedding_hq,embedding",
                rerank_warmup_enabled=False,
                rerank_cache_ttl_s=0,
                rerank_default_budget_ms=10000,
            )
        )
        fake = _MeasuredOvh(pairs)
        registry._providers["ovh"] = fake
        cold = await _scores(registry, len(pairs), "embedding")
        assert registry._rerank_engine is not None
        _warm_up(registry._rerank_engine, pairs, len(pairs))
        warm = await _scores(registry, len(pairs), "embedding_hq")
        out.append(([p[2] for p in pairs], cold, warm))
    return out


@pytest.mark.asyncio
async def test_fixed_min_score_passes_about_as_many_hits_cold_as_warm() -> None:
    results = await _cold_and_warm()
    for threshold, tolerance in ((0.2, 0.5), (0.3, 0.4), (0.4, 0.2), (0.5, 0.2), (0.7, 0.5)):
        cold = sum(s >= threshold for _, scores, _ in results for s in scores)
        warm = sum(s >= threshold for _, _, scores in results for s in scores)
        assert abs(cold - warm) <= tolerance * warm, f"{threshold}: cold {cold}, warm {warm}"
    same = [(c >= 0.4) == (w >= 0.4) for _, cold, warm in results for c, w in zip(cold, warm)]
    assert sum(same) / len(same) >= 0.93


@pytest.mark.asyncio
async def test_tail_cutter_keeps_relevant_documents_on_both_paths() -> None:
    results = await _cold_and_warm()
    for path in (1, 2):
        kept = [r[path][i] >= 0.1 for r in results for i, grade in enumerate(r[0]) if grade >= 1]
        assert sum(kept) / len(kept) >= 0.98


@pytest.mark.asyncio
async def test_partly_cold_request_is_scored_on_one_scale_only() -> None:
    """Documents already scored warm are scored again when the rest is cold."""
    pairs = _QUERIES[0]
    registry = ProviderRegistry(
        Settings(rerank_chain="embedding_hq,embedding", rerank_warmup_enabled=False)
    )
    fake = _MeasuredOvh(pairs)
    registry._providers["ovh"] = fake
    registry._rerank_engine = RerankEngine(registry)
    _warm_up(registry._rerank_engine, pairs, 6)
    await _scores(registry, 6, "embedding_hq")

    mixed = await _scores(registry, len(pairs), "embedding")
    alone = ProviderRegistry(Settings(rerank_chain="embedding"))
    alone._providers["ovh"] = fake

    assert mixed == await _scores(alone, len(pairs), "embedding")
