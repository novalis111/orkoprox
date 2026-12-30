# AUDITED-2026-12-29 (orkoprox-befund-buendel-1228-2): Tiefen-Audit, Datei vollstaendig gelesen.
"""Ollama local-first provider: native /api/chat, num_ctx, routing, no embeddings.

A dedicated provider module, not a CUSTOM_PROVIDERS entry, because Ollama has
code-level requirements:
- native /api/chat with pinned options.num_ctx (default 8192) and default model
  gemma4:12b so local aliases never evict or reload a preloaded 8k model,
- no API key, and
- it must NEVER serve embeddings.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.base import ProviderError, ProviderRequestContext
from app.providers.ollama import (
    DEFAULT_OLLAMA_NUM_CTX,
    OllamaProvider,
    estimate_ollama_prompt_tokens,
)
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.router import PROVIDER_ALIASES, ProviderRegistry


def _ctx() -> ProviderRequestContext:
    return ProviderRequestContext(request_id="test-req", forward_headers={})


# ── Provider build & config ─────────────────────────────────────────────────


def test_ollama_provider_is_built_for_ollama_name():
    registry = ProviderRegistry(settings=Settings())
    provider = registry.get_provider("ollama")
    assert isinstance(provider, OllamaProvider)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.name == "ollama"
    assert provider.base_url == "http://127.0.0.1:11434"
    assert provider.default_model == "gemma4:12b"
    assert provider.num_ctx == DEFAULT_OLLAMA_NUM_CTX == 8192


def test_ollama_needs_no_api_key():
    # A local Ollama has no auth — requires_api_key must be False so an empty
    # key never raises "provider_misconfigured" in _headers().
    registry = ProviderRegistry(settings=Settings())
    provider = registry.get_provider("ollama")
    assert provider.requires_api_key is False
    headers = provider._headers(_ctx())  # must not raise
    assert "Authorization" not in headers


def test_configured_alias_resolves_to_ollama_provider(monkeypatch):
    monkeypatch.setitem(PROVIDER_ALIASES, "gpu-box", "unset")
    registry = ProviderRegistry(Settings(_env_file=None, ollama_provider_aliases="gpu-box"))
    assert PROVIDER_ALIASES["gpu-box"] == "ollama"
    assert registry.get_provider("gpu-box").name == "ollama"


def test_ollama_base_url_env_override_strips_legacy_v1():
    # Existing deployments may still have OLLAMA_BASE_URL=.../v1 configured;
    # OllamaProvider normalizes to the server root so /api/chat never becomes /v1/api/chat.
    s = Settings(
        ollama_base_url="http://ollama-host:11434/v1",
        ollama_default_model="gemma4:12b",
        ollama_num_ctx=16384,
    )
    registry = ProviderRegistry(settings=s)
    provider = registry.get_provider("ollama")
    assert isinstance(provider, OllamaProvider)
    assert provider.base_url == "http://ollama-host:11434"
    assert provider.default_model == "gemma4:12b"
    assert provider.num_ctx == 16384


@pytest.mark.parametrize("bad_ctx", [0, -1, -8192])
def test_ollama_num_ctx_must_be_positive(bad_ctx: int):
    with pytest.raises(ValidationError):
        Settings(ollama_num_ctx=bad_ctx)
    with pytest.raises(ValueError):
        OllamaProvider(
            name="ollama",
            base_url="http://127.0.0.1:11434",
            default_model="gemma4:12b",
            timeout_s=30,
            num_ctx=bad_ctx,
        )


# ── Alias routing: local-first tier → Ollama, everything else → Upstream ────


@pytest.mark.parametrize("alias", ["local", "classify", "draft"])
def test_local_tier_aliases_route_to_ollama(alias: str):
    registry = ProviderRegistry(settings=Settings())
    decision = registry._resolve_route_decision(alias)
    assert decision.preferred_provider == "ollama"
    assert decision.preferred_model == "gemma4:12b"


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
    assert registry._route_key("ollama/gemma4:12b") == "prefixed"
    decision = registry._resolve_route_decision("ollama/gemma4:12b")
    assert decision.preferred_provider == "ollama"
    assert decision.preferred_model == "gemma4:12b"


def test_local_and_draft_are_known_aliases():
    assert "local" in ProviderRegistry._ALL_ALIASES
    assert "draft" in ProviderRegistry._ALL_ALIASES


# ── Fallback chains: Ollama primary, OVH graceful fallback ─────────────────


@pytest.mark.parametrize("alias", ["local", "classify", "draft"])
def test_local_tier_falls_back_to_ovh(alias: str):
    registry = ProviderRegistry(settings=Settings())
    preferred = registry._resolve_route_decision(alias).preferred_provider
    chain = registry._fallback_chain_for_request(preferred, alias)
    assert chain[0] == "ollama"
    assert "ovh" in chain


# ── Embeddings NEVER go local ──────────────────────────────────


def test_ollama_has_no_embedding_default_model():
    # The load-bearing guard: an empty embedding default removes Ollama from
    # the embedding fallback chain (embeddings() filters providers by it).
    registry = ProviderRegistry(settings=Settings())
    assert registry._default_model_for_provider("ollama", is_embedding=True) == ""
    assert registry._default_model_for_provider("ollama") == "gemma4:12b"


def test_ollama_not_in_embedding_providers():
    assert "ollama" not in ProviderRegistry._EMBEDDING_PROVIDERS
    assert ProviderRegistry._EMBEDDING_PROVIDERS == ("ovh",)


def test_ollama_provider_refuses_embeddings_directly():
    # Defence in depth: even if a caller reached the provider directly, it
    # refuses embeddings with a clear, non-retryable 501.
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=300,
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(provider.embeddings({"input": "x"}, _ctx()))
    err = exc_info.value
    assert err.status_code == 501
    assert err.code == "embeddings_unsupported_local"
    assert err.retryable is False
    assert "embeddings" in str(err)


def test_ollama_vision_disabled():
    # Local vision is too slow for the hot path — off on purpose so
    # image payloads never route to the local tier.
    provider = OllamaProvider(
        name="ollama", base_url="http://x", default_model="gemma4:12b", timeout_s=1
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
    assert alias_map["local"] == "ollama/gemma4:12b"
    assert alias_map["draft"] == "ollama/gemma4:12b"
    assert alias_map["classify"] == "ollama/gemma4:12b"
    # Upstream tiers unchanged.
    assert alias_map["chat"].startswith("ovh/")
    assert alias_map["embed"].startswith("ovh/")


# ── Native /api/chat non-streaming & streaming translation ──────────────────


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]):
        self.status_code = status_code
        self._payload = payload
        self.content = json.dumps(payload).encode("utf-8")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeStreamResponse:
    def __init__(
        self,
        status_code: int,
        lines: list[str] | None = None,
        error_body: bytes = b"",
    ):
        self.status_code = status_code
        self._lines = lines or []
        self._error_body = error_body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aread(self) -> bytes:
        return self._error_body

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeAsyncClient:
    """Minimal httpx.AsyncClient stand-in capturing the outbound /api/chat request."""

    last_url: str = ""
    last_json: dict[str, Any] = {}
    next_response: _FakeResponse | None = None
    next_stream: _FakeStreamResponse | None = None

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aclose(self):
        return None

    async def post(self, url, headers=None, json=None):
        body = json or {}
        _FakeAsyncClient.last_url = url
        _FakeAsyncClient.last_json = body
        if _FakeAsyncClient.next_response is not None:
            resp = _FakeAsyncClient.next_response
            _FakeAsyncClient.next_response = None
            return resp
        return _FakeResponse(
            200,
            {
                "model": body.get("model", ""),
                "message": {"role": "assistant", "content": "OK"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 4,
            },
        )

    def stream(self, method, url, headers=None, json=None):
        body = json or {}
        _FakeAsyncClient.last_url = url
        _FakeAsyncClient.last_json = body
        assert _FakeAsyncClient.next_stream is not None
        resp = _FakeAsyncClient.next_stream
        _FakeAsyncClient.next_stream = None
        return resp


def test_ollama_chat_completions_hits_api_chat_with_num_ctx(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",  # legacy /v1 must be stripped
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=8192,
    )
    result = asyncio.run(
        provider.chat_completions(
            {
                "messages": [{"role": "user", "content": "Sag OK"}],
                "temperature": 0.2,
                "max_tokens": 256,
                "stop": "END",
            },
            _ctx(),
        )
    )
    # Native /api/chat endpoint, pinned num_ctx, gemma4:12b default, stream=False.
    assert _FakeAsyncClient.last_url == "http://127.0.0.1:11434/api/chat"
    assert _FakeAsyncClient.last_json["model"] == "gemma4:12b"
    assert _FakeAsyncClient.last_json["stream"] is False
    assert _FakeAsyncClient.last_json["options"]["num_ctx"] == 8192
    assert _FakeAsyncClient.last_json["options"]["num_predict"] == 256
    assert _FakeAsyncClient.last_json["options"]["temperature"] == 0.2
    assert _FakeAsyncClient.last_json["options"]["stop"] == ["END"]

    # OpenAI response shape reconstructed cleanly.
    assert result["object"] == "chat.completion"
    assert result["model"] == "gemma4:12b"
    assert result["choices"][0]["message"] == {"role": "assistant", "content": "OK"}
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
    }


def test_local_alias_via_router_uses_gemma4_and_pinned_num_ctx(monkeypatch):
    """Acceptance: a local alias calls /api/chat with gemma4:12b + 8k num_ctx."""
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    registry = ProviderRegistry(settings=Settings(ollama_num_ctx=8192))
    provider_name, resolved_model, data, _ = asyncio.run(
        registry.chat_completions(
            "classify",
            {"model": "classify", "messages": [{"role": "user", "content": "Kategorie?"}]},
            _ctx(),
        )
    )
    assert provider_name == "ollama"
    assert resolved_model == "gemma4:12b"
    assert _FakeAsyncClient.last_url == "http://127.0.0.1:11434/api/chat"
    assert _FakeAsyncClient.last_json["model"] == "gemma4:12b"
    assert _FakeAsyncClient.last_json["options"]["num_ctx"] == 8192
    assert data["choices"][0]["message"]["content"] == "OK"


def test_ollama_response_format_and_content_blocks_translated(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=12288,
    )
    schema = {"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]}
    asyncio.run(
        provider.chat_completions(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Zeile 1"},
                            {"type": "text", "text": "Zeile 2"},
                        ],
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "tag_schema", "schema": schema, "strict": True},
                },
            },
            _ctx(),
        )
    )
    assert _FakeAsyncClient.last_json["format"] == schema
    assert _FakeAsyncClient.last_json["messages"] == [
        {"role": "user", "content": "Zeile 1\nZeile 2"}
    ]
    assert _FakeAsyncClient.last_json["options"]["num_ctx"] == 12288

    asyncio.run(
        provider.chat_completions(
            {
                "messages": [{"role": "user", "content": "JSON bitte"}],
                "response_format": {"type": "json_object"},
            },
            _ctx(),
        )
    )
    assert _FakeAsyncClient.last_json["format"] == "json"


def test_ollama_tool_calls_and_thinking_translation(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.next_response = _FakeResponse(
        200,
        {
            "model": "gemma4:12b",
            "message": {
                "role": "assistant",
                "content": "",
                "thinking": "Ich pruefe das Wetter.",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "function": {"name": "get_weather", "arguments": {"city": "Berlin"}},
                    }
                ],
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 20,
            "eval_count": 10,
        },
    )
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
    )
    result = asyncio.run(
        provider.chat_completions(
            {
                "messages": [
                    {"role": "user", "content": "Wetter?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_prev",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"q": "Berlin"}',
                                },
                            }
                        ],
                    },
                    {"role": "tool", "name": "lookup", "tool_call_id": "call_prev", "content": "ok"},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}},
                    }
                ],
            },
            _ctx(),
        )
    )
    # Outbound history tool_calls converted to Ollama dict arguments, tool_name forwarded.
    sent_msgs = _FakeAsyncClient.last_json["messages"]
    assert sent_msgs[1]["content"] == ""
    assert sent_msgs[1]["tool_calls"] == [
        {"function": {"name": "lookup", "arguments": {"q": "Berlin"}}}
    ]
    assert sent_msgs[2]["tool_name"] == "lookup"
    assert _FakeAsyncClient.last_json["tools"][0]["function"]["name"] == "get_weather"

    # Inbound tool_calls converted to OpenAI JSON-string arguments + reasoning preserved.
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["reasoning"] == "Ich pruefe das Wetter."
    assert choice["message"]["tool_calls"] == [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Berlin"}'},
        }
    ]


def test_ollama_native_error_string_extracted(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.next_response = _FakeResponse(
        404, {"error": "model 'does-not-exist' not found"}
    )
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            provider.chat_completions(
                {"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
                _ctx(),
            )
        )
    err = exc_info.value
    assert "model 'does-not-exist' not found" in str(err)
    assert err.details["provider_status"] == 404
    assert err.retryable is False


def test_ollama_stream_translates_ndjson_to_openai_sse_with_num_ctx(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.next_stream = _FakeStreamResponse(
        200,
        lines=[
            json.dumps(
                {
                    "model": "gemma4:12b",
                    "message": {"role": "assistant", "content": "Hal", "thinking": "Kurz"},
                    "done": False,
                }
            ),
            json.dumps(
                {
                    "model": "gemma4:12b",
                    "message": {"role": "assistant", "content": "lo!"},
                    "done": False,
                }
            ),
            json.dumps(
                {
                    "model": "gemma4:12b",
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 7,
                    "eval_count": 3,
                }
            ),
        ],
    )
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=8192,
    )

    async def _collect() -> list[bytes]:
        return [
            chunk
            async for chunk in provider.chat_completions_stream(
                {"messages": [{"role": "user", "content": "Sag Hallo"}]},
                _ctx(),
            )
        ]

    raw_chunks = asyncio.run(_collect())
    assert _FakeAsyncClient.last_url == "http://127.0.0.1:11434/api/chat"
    assert _FakeAsyncClient.last_json["stream"] is True
    assert _FakeAsyncClient.last_json["options"]["num_ctx"] == 8192

    assert raw_chunks[-1] == b"data: [DONE]\n\n"
    events = [
        json.loads(c.decode("utf-8").removeprefix("data: ").strip())
        for c in raw_chunks[:-1]
    ]
    assert len(events) == 3
    assert events[0]["object"] == "chat.completion.chunk"
    assert events[0]["choices"][0]["delta"] == {
        "role": "assistant",
        "content": "Hal",
        "reasoning": "Kurz",
    }
    assert events[0]["choices"][0]["finish_reason"] is None
    assert events[1]["choices"][0]["delta"] == {"content": "lo!"}
    assert events[2]["choices"][0]["delta"] == {}
    assert events[2]["choices"][0]["finish_reason"] == "stop"
    assert events[2]["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }


def test_ollama_stream_http_error_raises_provider_error(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.next_stream = _FakeStreamResponse(
        500, error_body=json.dumps({"error": "gpu oom"}).encode("utf-8")
    )
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
    )

    async def _drain() -> None:
        async for _ in provider.chat_completions_stream(
            {"messages": [{"role": "user", "content": "hi"}]},
            _ctx(),
        ):
            pass

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(_drain())
    assert "gpu oom" in str(exc_info.value)
    assert exc_info.value.retryable is True


# ── Context-window protection: clear error instead of silent truncation ─────


def test_ollama_rejects_oversized_prompt_before_calling_server(monkeypatch):
    """A prompt exceeding num_ctx=8192 fails loudly with 400 instead of being silently truncated."""
    import app.providers.ollama as ollama_mod

    called = False

    class _ForbidHttpClient(_FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            nonlocal called
            called = True
            return await super().post(url, headers=headers, json=json)

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _ForbidHttpClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=8192,
    )
    # ~10k words / ~40k bytes — clearly above 8192 context tokens.
    oversized_text = "wort " * 9000

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            provider.chat_completions(
                {"messages": [{"role": "user", "content": oversized_text}]},
                _ctx(),
            )
        )

    err = exc_info.value
    assert called is False, "oversized prompt must be rejected before calling Ollama"
    assert err.status_code == 400
    assert err.code == "context_length_exceeded"
    assert err.retryable is False
    assert err.details["provider_status"] == 400
    assert err.details["num_ctx"] == 8192
    assert err.details["estimated_prompt_tokens"] >= 8192
    assert "num_ctx=8192" in str(err)


def test_ollama_stream_rejects_oversized_prompt_before_calling_server(monkeypatch):
    import app.providers.ollama as ollama_mod

    called = False

    class _ForbidStreamClient(_FakeAsyncClient):
        def stream(self, method, url, headers=None, json=None):
            nonlocal called
            called = True
            return super().stream(method, url, headers=headers, json=json)

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _ForbidStreamClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=512,
    )
    oversized_text = "x " * 600

    async def _drain() -> None:
        async for _ in provider.chat_completions_stream(
            {"messages": [{"role": "user", "content": oversized_text}]},
            _ctx(),
        ):
            pass

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(_drain())

    assert called is False
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "context_length_exceeded"
    assert exc_info.value.retryable is False


def test_ollama_counts_tools_and_schema_towards_context_budget(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=256,
    )
    huge_tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": "Long tool description text " * 10,
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
        }
        for i in range(15)
    ]
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            provider.chat_completions(
                {"messages": [{"role": "user", "content": "hi"}], "tools": huge_tools},
                _ctx(),
            )
        )
    assert exc_info.value.code == "context_length_exceeded"
    assert estimate_ollama_prompt_tokens({"messages": [{"role": "user", "content": "hi"}]}) < 256


def test_ollama_rejects_response_when_server_reports_prompt_eval_at_num_ctx(monkeypatch):
    """Defense in depth: if a borderline prompt still hits num_ctx on Ollama, fail loudly."""
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.next_response = _FakeResponse(
        200,
        {
            "model": "gemma4:12b",
            "message": {"role": "assistant", "content": "truncated answer"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 8192,
            "eval_count": 20,
        },
    )
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=8192,
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            provider.chat_completions(
                {"messages": [{"role": "user", "content": "short borderline prompt"}]},
                _ctx(),
            )
        )
    err = exc_info.value
    assert err.status_code == 400
    assert err.code == "context_length_exceeded"
    assert err.details["prompt_eval_count"] == 8192


def test_ollama_stream_rejects_when_done_chunk_reports_prompt_eval_at_num_ctx(monkeypatch):
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    _FakeAsyncClient.next_stream = _FakeStreamResponse(
        200,
        lines=[
            json.dumps(
                {
                    "model": "gemma4:12b",
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 8192,
                    "eval_count": 1,
                }
            ),
        ],
    )
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=8192,
    )

    async def _drain() -> None:
        async for _ in provider.chat_completions_stream(
            {"messages": [{"role": "user", "content": "borderline"}]},
            _ctx(),
        ):
            pass

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(_drain())
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "context_length_exceeded"


def test_ollama_short_prompt_with_large_max_tokens_still_allowed(monkeypatch):
    """Negative case: max_tokens=8192 on a short prompt must NOT be rejected."""
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    provider = OllamaProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434",
        default_model="gemma4:12b",
        timeout_s=30,
        num_ctx=8192,
    )
    result = asyncio.run(
        provider.chat_completions(
            {"messages": [{"role": "user", "content": "Sag OK"}], "max_tokens": 8192},
            _ctx(),
        )
    )
    assert result["choices"][0]["message"]["content"] == "OK"


def test_router_local_only_surfaces_400_without_cooling_down_ollama(monkeypatch):
    """Router returns 400 context_length_exceeded on local-only chain without cooldown."""
    import app.providers.ollama as ollama_mod

    monkeypatch.setattr(ollama_mod.httpx, "AsyncClient", _FakeAsyncClient)
    registry = ProviderRegistry(
        settings=Settings(
            _env_file=None,
            ollama_num_ctx=512,
            fallback_providers="ollama",
            fallback_providers_local="ollama",
        )
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            registry.chat_completions(
                "local",
                {"model": "local", "messages": [{"role": "user", "content": "wort " * 600}]},
                _ctx(),
            )
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "context_length_exceeded"
    # Payload error must NOT poison Ollama for subsequent valid requests.
    assert registry._is_cooling_down("ollama", scope="local") is False
