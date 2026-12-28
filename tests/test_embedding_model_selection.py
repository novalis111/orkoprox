"""/v1/embeddings: the router uses the requested OVH embedding model.

``ProviderRegistry.embeddings`` must not always substitute
``settings.ovh_embedding_model``: a client expecting bge-m3 (1024 dim) would
silently get another vector space.

Contract: a model of ``OVH_EMBEDDING_MODELS`` (with or without ``ovh/`` prefix,
case ignored) is passed through; alias ``embed`` follows ``MODEL_ALIAS_EMBED``;
everything else (empty, OpenAI names like ``text-embedding-3-small``, unknown
models) falls back to the default.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.config import Settings
from app.providers.base import BaseProvider, ProviderCapabilities, ProviderRequestContext
from app.providers.router import ProviderRegistry, _ProviderState


class _RecordingEmbedder(BaseProvider):
    def __init__(self) -> None:
        self.name = "ovh"
        self.capabilities = ProviderCapabilities()
        self.seen_models: list[str] = []

    async def chat_completions(self, payload, ctx):  # type: ignore[override]
        raise AssertionError("chat not expected")

    async def chat_completions_stream(self, payload, ctx):  # type: ignore[override]
        raise AssertionError("stream not expected")
        yield b""

    async def embeddings(self, payload: dict[str, Any], ctx):  # type: ignore[override]
        self.seen_models.append(payload["model"])
        return {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
            "model": payload["model"],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }


def _ctx() -> ProviderRequestContext:
    return ProviderRequestContext(request_id="t", forward_headers={})


def _registry(**overrides: Any) -> tuple[ProviderRegistry, _RecordingEmbedder]:
    settings = Settings(proxy_api_keys="", **overrides)
    registry = ProviderRegistry(settings)
    fake = _RecordingEmbedder()
    registry._providers["ovh"] = fake
    registry._state.setdefault("ovh", _ProviderState())
    return registry, fake


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("ovh/bge-m3", "bge-m3"),
        ("bge-m3", "bge-m3"),
        ("ovh/Qwen3-Embedding-8B", "Qwen3-Embedding-8B"),
        ("ovh/qwen3-embedding-8b", "Qwen3-Embedding-8B"),
        ("ovh/bge-multilingual-gemma2", "bge-multilingual-gemma2"),
        ("embed", "bge-multilingual-gemma2"),
        ("text-embedding-3-small", "bge-multilingual-gemma2"),
        ("ovh/unbekanntes-modell", "bge-multilingual-gemma2"),
        ("", "bge-multilingual-gemma2"),
    ],
)
async def test_embedding_route_honours_requested_model(requested: str, expected: str) -> None:
    registry, fake = _registry()
    _, resolved, data, route_debug = await registry.embeddings(requested, {"input": ["x"]}, _ctx())
    assert fake.seen_models == [expected]
    assert resolved == expected
    assert data["model"] == expected
    assert route_debug["selected_model"] == expected


@pytest.mark.asyncio
async def test_embed_alias_follows_configured_alias() -> None:
    registry, fake = _registry(model_alias_embed="ovh/bge-m3")
    _, resolved, _, _ = await registry.embeddings("embed", {"input": ["x"]}, _ctx())
    assert resolved == "bge-m3"
    assert fake.seen_models == ["bge-m3"]


@pytest.mark.asyncio
async def test_embedding_model_allowlist_is_configurable() -> None:
    registry, fake = _registry(ovh_embedding_models="bge-multilingual-gemma2")
    _, resolved, _, _ = await registry.embeddings("ovh/bge-m3", {"input": ["x"]}, _ctx())
    assert resolved == "bge-multilingual-gemma2"
    assert fake.seen_models == ["bge-multilingual-gemma2"]
