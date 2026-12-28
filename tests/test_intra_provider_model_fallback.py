"""Tests for same-provider model failover.

Case: OVH returns HTTP 502 "failure to get a peer from the ring-balancer" for one
model while other models on the SAME account and key stay healthy.

With ``fallback_providers_chat`` = ``"ovh"`` (no secondary provider) the fallback
chain has exactly ONE candidate, so retries would hit the same broken pool and
the client would get a 502. `_should_try_intra_provider_model_fallback` allows
exactly ONE extra attempt on the SAME provider with a configured alternative
model (e.g. `MODEL_ALIAS_FALLBACK_CHAT=ovh/Meta-Llama-3_3-70B-Instruct`) for real
upstream errors (retryable, not payload validation). Without configuration the
behaviour is unchanged.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.config import Settings
from app.providers.base import (
    BaseProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderRequestContext,
)
from app.providers.router import ProviderRegistry, _ProviderState


class _PartiallyDownOvh(BaseProvider):
    """Simulates OVH: ONE model pool is down (502 ring-balancer), another model on the
    same provider and key is healthy.
    """

    def __init__(
        self,
        *,
        broken_model: str,
        healthy_content: dict[str, Any] | None = None,
    ) -> None:
        self.name = "ovh"
        self.capabilities = ProviderCapabilities(
            supports_stream=True,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_response_format=True,
        )
        self.api_key = "x"
        self.broken_model = broken_model
        self.healthy_content = healthy_content
        self.calls: list[str] = []

    async def chat_completions(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        model = payload.get("model", "")
        self.calls.append(model)
        if model == self.broken_model:
            raise ProviderError(
                "failure to get a peer from the ring-balancer",
                status_code=502,
                code="upstream_error",
                retryable=True,
                details={"provider_status": 503},
            )
        message = self.healthy_content or {
            "role": "assistant",
            "content": f"ok from {model}",
        }
        return {
            "id": "chatcmpl-ok",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        }

    async def chat_completions_stream(self, payload, ctx):  # type: ignore[override]
        raise ProviderError("not used in these tests", status_code=502, retryable=True)
        yield b""  # pragma: no cover

    async def embeddings(self, payload, ctx):  # type: ignore[override]
        raise ProviderError("not used in these tests", status_code=502, retryable=True)


def _settings(**overrides: Any) -> Settings:
    return Settings(
        proxy_api_keys="",
        primary_provider="ovh",
        default_provider="ovh",
        # Deliberately NO secondary provider: the default (fallback_providers_chat="ovh").
        fallback_providers_chat="ovh",
        # Fast test: no real retry backoff, no cooldown leaks.
        provider_max_retries=0,
        provider_retry_backoff_seconds=0.0,
        provider_cooldown_seconds=0,
        **overrides,
    )


def _registry_with(ovh: BaseProvider, settings: Settings) -> ProviderRegistry:
    registry = ProviderRegistry(settings)
    registry._providers["ovh"] = ovh
    registry._state.setdefault("ovh", _ProviderState())
    return registry


# ── Unit: _should_try_intra_provider_model_fallback ────────────────────────


def test_no_swap_without_configured_fallback_model() -> None:
    """Without MODEL_ALIAS_FALLBACK_CHAT the old behaviour stays."""
    r = ProviderRegistry(_settings())
    exc = ProviderError(
        "down", status_code=502, code="upstream_error", retryable=True,
        details={"provider_status": 503},
    )
    assert r._should_try_intra_provider_model_fallback(
        "ovh", "Mistral-Small-3.2-24B-Instruct-2506", "chat", exc
    ) is False


def test_swap_true_on_retryable_upstream_error_with_config() -> None:
    r = ProviderRegistry(
        _settings(model_alias_fallback_chat="ovh/Meta-Llama-3_3-70B-Instruct")
    )
    exc = ProviderError(
        "failure to get a peer from the ring-balancer",
        status_code=502,
        code="upstream_error",
        retryable=True,
        details={"provider_status": 503},
    )
    assert r._should_try_intra_provider_model_fallback(
        "ovh", "Mistral-Small-3.2-24B-Instruct-2506", "chat", exc
    ) is True


def test_no_swap_on_payload_validation_error() -> None:
    """A broken client payload (400/404/413/422) must NOT switch the model, the same
    boundary as `_start_cooldown`.
    """
    r = ProviderRegistry(
        _settings(model_alias_fallback_chat="ovh/Meta-Llama-3_3-70B-Instruct")
    )
    exc = ProviderError(
        "max_tokens must be at least 1",
        status_code=502,
        code="upstream_error",
        retryable=True,
        details={"provider_status": 400},
    )
    assert r._should_try_intra_provider_model_fallback(
        "ovh", "Mistral-Small-3.2-24B-Instruct-2506", "chat", exc
    ) is False


def test_no_swap_when_configured_target_equals_attempted_model() -> None:
    r = ProviderRegistry(
        _settings(model_alias_fallback_chat="ovh/Mistral-Small-3.2-24B-Instruct-2506")
    )
    exc = ProviderError(
        "down", status_code=502, code="upstream_error", retryable=True,
        details={"provider_status": 503},
    )
    assert r._should_try_intra_provider_model_fallback(
        "ovh", "Mistral-Small-3.2-24B-Instruct-2506", "chat", exc
    ) is False


# ── End to end: through the real routing loop ──────────────────────────────


@pytest.mark.asyncio
async def test_end_to_end_sibling_model_pool_outage_falls_back() -> None:
    """ONE provider ("ovh"), NO secondary, the requested model is down and the
    configured fallback model on the SAME provider is healthy.
    """
    broken = "Mistral-Small-3.2-24B-Instruct-2506"
    healthy = "Meta-Llama-3_3-70B-Instruct"
    settings = _settings(model_alias_fallback_chat=f"ovh/{healthy}")
    ovh = _PartiallyDownOvh(broken_model=broken)
    registry = _registry_with(ovh, settings)
    ctx = ProviderRequestContext(request_id="t", forward_headers={})

    payload = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
    provider_name, model, data, _route_debug = await registry.chat_completions(
        "chat", payload, ctx
    )

    assert provider_name == "ovh"
    assert model == healthy
    assert data["choices"][0]["message"]["content"] == f"ok from {healthy}"
    # First the broken pool (once, retries=0), then the sibling pool.
    assert ovh.calls == [broken, healthy]


@pytest.mark.asyncio
async def test_end_to_end_without_config_still_fails_like_before() -> None:
    """Without configuration the 502 stays visible."""
    broken = "Mistral-Small-3.2-24B-Instruct-2506"
    settings = _settings()  # no model_alias_fallback_chat
    ovh = _PartiallyDownOvh(broken_model=broken, healthy_content=None)
    registry = _registry_with(ovh, settings)
    ctx = ProviderRequestContext(request_id="t", forward_headers={})

    payload = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(ProviderError) as exc_info:
        await registry.chat_completions("chat", payload, ctx)

    assert exc_info.value.status_code == 502
    assert ovh.calls == [broken]


@pytest.mark.asyncio
async def test_end_to_end_fallback_model_reasoning_content_is_lifted() -> None:
    """The configured fallback model may itself be a reasoning model (e.g.
    gpt-oss-120b); its content-in-reasoning-field quirk must be lifted on the
    intra-provider fallback path too.
    """
    broken = "Mistral-Small-3.2-24B-Instruct-2506"
    reasoning_model = "gpt-oss-120b"
    settings = _settings(model_alias_fallback_chat=f"ovh/{reasoning_model}")
    ovh = _PartiallyDownOvh(
        broken_model=broken,
        healthy_content={
            "role": "assistant",
            "content": "",
            "reasoning": "Der Nutzer moechte OK hoeren. Antwort: OK.",
        },
    )
    registry = _registry_with(ovh, settings)
    ctx = ProviderRequestContext(request_id="t", forward_headers={})

    payload = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
    provider_name, model, data, _route_debug = await registry.chat_completions(
        "chat", payload, ctx
    )

    assert model == reasoning_model
    assert data["choices"][0]["message"]["content"].strip()  # lifted, not empty
