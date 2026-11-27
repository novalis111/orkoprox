"""Ollama (kringer) local-first provider: build, routing, G-EMBED-OVH guard.

W1 (persona-forge Block A): a dedicated Ollama provider module — not a
CUSTOM_PROVIDERS config entry — because Ollama has code-level quirks:
no API key, and it must NEVER serve embeddings (G-EMBED-OVH).
"""

from __future__ import annotations

import asyncio

import pytest

from app.config import Settings
from app.providers.base import ProviderError, ProviderRequestContext
from app.providers.ollama import OllamaProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.router import PROVIDER_ALIASES, ProviderRegistry


def _ctx() -> ProviderRequestContext:
    return ProviderRequestContext(request_id="test-req", forward_headers={})


# ── Provider build ──────────────────────────────────────────────────────────


def test_ollama_provider_is_built_for_ollama_name():
    registry = ProviderRegistry(settings=Settings())
    provider = registry.get_provider("ollama")
    assert isinstance(provider, OllamaProvider)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.name == "ollama"
    assert provider.base_url == "http://127.0.0.1:11434/v1"


def test_ollama_needs_no_api_key():
    # A local Ollama has no auth — requires_api_key must be False so an empty
    # key never raises "provider_misconfigured" in _headers().
    registry = ProviderRegistry(settings=Settings())
    provider = registry.get_provider("ollama")
    assert provider.requires_api_key is False
    headers = provider._headers(_ctx())  # must not raise
    assert "Authorization" not in headers


def test_kringer_alias_resolves_to_ollama_provider():
    # "kringer" is the human-facing name for the local Ollama on battlecat.
    assert PROVIDER_ALIASES["kringer"] == "ollama"
    registry = ProviderRegistry(settings=Settings())
    assert registry.get_provider("kringer").name == "ollama"


def test_ollama_base_url_env_override():
    s = Settings(ollama_base_url="http://ollama-host:11434/v1", ollama_default_model="gemma3:12b")
    registry = ProviderRegistry(settings=s)
    provider = registry.get_provider("ollama")
    assert provider.base_url == "http://ollama-host:11434/v1"
    assert provider.default_model == "gemma3:12b"


# ── Alias routing: local-first tier → Ollama, everything else → Upstream ────


@pytest.mark.parametrize("alias", ["local", "classify", "draft"])
def test_local_tier_aliases_route_to_ollama(alias: str):
    registry = ProviderRegistry(settings=Settings())
    decision = registry._resolve_route_decision(alias)
    assert decision.preferred_provider == "ollama"
    assert decision.preferred_model == "qwen3:14b"


@pytest.mark.parametrize(
    "alias,expected_model",
    [
        ("chat", "Mistral-Small-3.2-24B-Instruct-2506"),
        ("reason", "gpt-oss-120b"),
        ("long_context", "Qwen3.5-9B"),
        ("xhigh", "DeepSeek-V4.1-Flash-1017"),  # OVH-EOL-Migration 2026-11-27
        ("voice_hq", "whisper-large-v3"),
    ],
)
def test_upstream_tiers_stay_on_ovh(alias: str, expected_model: str):
    registry = ProviderRegistry(settings=Settings())
    decision = registry._resolve_route_decision(alias)
    assert decision.preferred_provider == "ovh"
    assert decision.preferred_model == expected_model


def test_ollama_prefix_routes_as_prefixed():
    registry = ProviderRegistry(settings=Settings())
    assert registry._route_key("ollama/qwen3:14b") == "prefixed"
    decision = registry._resolve_route_decision("ollama/qwen3:14b")
    assert decision.preferred_provider == "ollama"
    assert decision.preferred_model == "qwen3:14b"


def test_local_and_draft_are_known_aliases():
    assert "local" in ProviderRegistry._ALL_ALIASES
    assert "draft" in ProviderRegistry._ALL_ALIASES


# ── Fallback chains: kringer primary, OVH graceful fallback ─────────────────


@pytest.mark.parametrize("alias", ["local", "classify", "draft"])
def test_local_tier_falls_back_to_ovh(alias: str):
    registry = ProviderRegistry(settings=Settings())
    preferred = registry._resolve_route_decision(alias).preferred_provider
    chain = registry._fallback_chain_for_request(preferred, alias)
    assert chain[0] == "ollama"
    assert "ovh" in chain


# ── G-EMBED-OVH: embeddings NEVER go local ──────────────────────────────────


def test_ollama_has_no_embedding_default_model():
    # The load-bearing guard: an empty embedding default removes Ollama from
    # the embedding fallback chain (embeddings() filters providers by it).
    registry = ProviderRegistry(settings=Settings())
    assert registry._default_model_for_provider("ollama", is_embedding=True) == ""
    assert registry._default_model_for_provider("ollama") == "qwen3:14b"


def test_ollama_not_in_embedding_providers():
    assert "ollama" not in ProviderRegistry._EMBEDDING_PROVIDERS
    assert ProviderRegistry._EMBEDDING_PROVIDERS == ("ovh",)


def test_ollama_provider_refuses_embeddings_directly():
    # Defence in depth: even if a caller reached the provider directly, it
    # refuses embeddings with a clear, non-retryable 501.
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen3:14b",
        timeout_s=300,
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(provider.embeddings({"input": "x"}, _ctx()))
    err = exc_info.value
    assert err.status_code == 501
    assert err.code == "embeddings_unsupported_local"
    assert err.retryable is False
    assert "G-EMBED-OVH" in str(err)


def test_ollama_vision_disabled():
    # gemma3 can do vision but is too slow for the hot path — off on purpose so
    # image payloads never route to the local tier.
    provider = OllamaProvider(
        name="ollama", base_url="http://x/v1", default_model="qwen3:14b", timeout_s=1
    )
    assert provider.capabilities.supports_vision is False
    assert provider.capabilities.supports_response_format is True
    assert registry_ollama_vision_default_empty()


def registry_ollama_vision_default_empty() -> bool:
    registry = ProviderRegistry(settings=Settings())
    return registry._default_model_for_provider("ollama", is_vision=True) == ""


# ── /v1/models advertises the local aliases ─────────────────────────────────


def test_model_alias_map_contains_local_tier():
    s = Settings()
    alias_map = s.model_alias_map
    assert alias_map["local"] == "ollama/qwen3:14b"
    assert alias_map["draft"] == "ollama/qwen3:14b"
    assert alias_map["classify"] == "ollama/qwen3:14b"
    # Upstream tiers unchanged.
    assert alias_map["chat"].startswith("ovh/")
    assert alias_map["embed"].startswith("ovh/")


# ── chat_completions happy path (inherited OpenAI-compat behaviour) ─────────


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.content = b"{}"

    def json(self) -> dict:
        return self._payload


class _FakeAsyncClient:
    """Minimal httpx.AsyncClient stand-in capturing the outbound request."""

    last_url: str = ""
    last_json: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, headers=None, json=None):
        body = json or {}
        _FakeAsyncClient.last_url = url
        _FakeAsyncClient.last_json = body
        return _FakeResponse(
            200,
            {
                "id": "chatcmpl-local",
                "model": body.get("model", ""),
                "choices": [{"message": {"role": "assistant", "content": "OK"}}],
            },
        )


def test_ollama_chat_completions_hits_local_endpoint(monkeypatch):
    import app.providers.openai_compatible as oc

    monkeypatch.setattr(oc.httpx, "AsyncClient", _FakeAsyncClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen3:14b",
        timeout_s=30,
    )
    result = asyncio.run(
        provider.chat_completions({"messages": [{"role": "user", "content": "Sag OK"}]}, _ctx())
    )
    # Model default filled in, request went to the local Ollama endpoint.
    assert _FakeAsyncClient.last_url == "http://127.0.0.1:11434/v1/chat/completions"
    assert _FakeAsyncClient.last_json["model"] == "qwen3:14b"
    assert result["choices"][0]["message"]["content"] == "OK"
