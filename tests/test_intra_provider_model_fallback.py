"""Tests fuer Same-Provider-Model-Failover (Vorfall 2026-09-24).

Live-Vorfall: OVH AI Endpoints (llm.true-code.de -> ovh) liefert fuer
Mistral-Small-3.2-24B (chat/high/medium/extract/compose/ocr/vision-Alias)
HTTP 502 "failure to get a peer from the ring-balancer", waehrend gpt-oss-120b
(reason), Meta-Llama-3_3-70B-Instruct (xhigh), Qwen3.5-9B (long_context) und
Mistral-Nemo-Instruct-2407 (low) auf DEMSELBEN OVH-Account/Key gesund blieben
(gemessen 2026-09-24 14:31 UTC).

VORHER: `fallback_providers_chat` default ist `"ovh"` (kein Sekundaer-Provider
konfiguriert) -> die Fallback-Chain hat genau EINEN Kandidaten. Schlaegt der
fehl, retryt `_run_with_retry` `provider_max_retries`-mal GEGEN DASSELBE
MODELL (den gleichen kaputten Pool), dann wird der Request mit 502 an den
Client durchgereicht. `_configured_fallback_model` (MODEL_ALIAS_FALLBACK_*)
wurde nur fuer einen ANDEREN Provider in der Chain ausgewertet, nie fuer den
Primaer-Provider selbst -> tote Config fuer genau diesen Fall.

NACHHER: `_should_try_intra_provider_model_fallback` erlaubt genau EINEN
zusaetzlichen Versuch auf DEMSELBEN Provider mit einem konfigurierten
Alternativ-Modell (z.B. `MODEL_ALIAS_FALLBACK_CHAT=ovh/Meta-Llama-3_3-70B-Instruct`),
wenn der Fehler ein echter Upstream-/Infra-Fehler ist (retryable, kein
Payload-Validierungsfehler). Ohne Config bleibt das Verhalten unveraendert
(Backward-Compat, wie bei allen anderen `fallback_<tier>`-Aliasen).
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
    """Simuliert OVH: EIN Modell-Pool ist down (502 ring-balancer), ein
    anderes Modell auf demselben Provider/Key ist gesund — wie am 24.09."""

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
        # Bewusst KEIN Sekundaer-Provider — reproduziert exakt den Live-Default
        # (fallback_providers_chat="ovh") und den Vorfall vom 24.09.
        fallback_providers_chat="ovh",
        # Schneller Test: kein echter Retry-Backoff, keine Cooldown-Leaks.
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
    """Backward-Compat: ohne MODEL_ALIAS_FALLBACK_CHAT bleibt altes Verhalten."""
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
    """Ein kaputter Client-Payload (400/404/413/422) darf NICHT das Modell
    wechseln — dieselbe Grenze wie bei `_start_cooldown`."""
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


# ── End-to-End: durch die echte Routing-Schleife ───────────────────────────


@pytest.mark.asyncio
async def test_end_to_end_sibling_model_pool_outage_falls_back() -> None:
    """Reproduziert den Vorfall: EIN Provider ("ovh"), KEIN Sekundaer-Provider
    konfiguriert, das angefragte Modell ist down, das konfigurierte
    Fallback-Modell auf DEMSELBEN Provider ist gesund."""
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
    # Erst der kaputte Pool (1x, retries=0), dann der Sibling-Pool.
    assert ovh.calls == [broken, healthy]


@pytest.mark.asyncio
async def test_end_to_end_without_config_still_fails_like_before() -> None:
    """Backward-Compat End-to-End: ohne Config bleibt der 502 sichtbar."""
    broken = "Mistral-Small-3.2-24B-Instruct-2506"
    settings = _settings()  # kein model_alias_fallback_chat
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
    """Das konfigurierte Fallback-Modell kann selbst ein Reasoning-Modell sein
    (z.B. gpt-oss-120b) — dessen Content-im-reasoning-Feld-Quirk muss auch auf
    dem Intra-Provider-Fallback-Pfad geliftet werden, nicht nur im Primaerpfad."""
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
    assert data["choices"][0]["message"]["content"].strip()  # geliftet, nicht leer
