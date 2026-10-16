"""Ollama haengt, ohne dass der Port zumacht -> schneller Fallback auf OVH.

Befund ``orkoprox-ollama-alias-haengt-ohne-fallback`` (P2, 2026-10-16):
Die Aliase ``classify``/``draft``/``local`` (``ollama/qwen3:14b``) haben
``fallback_providers_*="ollama,ovh"`` — der Fallback existierte, griff aber
erst nach dem Timeout: Ollama nahm die Verbindung an (Port offen, ``/v1/models``
200), lieferte aber keine Antwort (Modell laedt nicht / GPU belegt). httpx wartete
``ollama_timeout_seconds`` (300 s) mal ``provider_max_retries + 1`` Versuche, der
Client lief laengst in sein eigenes Timeout, OVH wurde nie gefragt.

Diese Tests benutzen einen ECHTEN haengenden TCP-Server (nimmt an, antwortet nie)
statt eines Fakes, damit der echte httpx-Pfad des ``OllamaProvider`` im Test liegt.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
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


class _HangingServer:
    """Nimmt Verbindungen an, liest die Anfrage und antwortet nie (haengendes Ollama)."""

    def __init__(self) -> None:
        self.connections = 0
        self._server: asyncio.AbstractServer | None = None
        self._writers: list[asyncio.StreamWriter] = []
        self.port = 0

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        self._writers.append(writer)
        try:
            await reader.read(65536)
            await asyncio.sleep(3600)
        except (asyncio.CancelledError, ConnectionError):
            pass

    async def __aenter__(self) -> _HangingServer:  # noqa: PYI034
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        for w in self._writers:
            w.close()
        assert self._server is not None
        self._server.close()


class _FakeOvh(BaseProvider):
    def __init__(self) -> None:
        self.name = "ovh"
        self.capabilities = ProviderCapabilities(
            supports_stream=True,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_response_format=True,
        )
        self.api_key = "x"
        self.calls: list[str] = []

    async def chat_completions(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        self.calls.append(str(payload.get("model", "")))
        return {
            "id": "chatcmpl-ovh",
            "object": "chat.completion",
            "model": payload.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok von ovh"},
                    "finish_reason": "stop",
                }
            ],
        }

    async def chat_completions_stream(  # type: ignore[override]
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> AsyncIterator[bytes]:
        self.calls.append(str(payload.get("model", "")))
        yield b'data: {"choices":[{"delta":{"content":"ok von ovh"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def embeddings(self, payload, ctx):  # type: ignore[override]
        raise ProviderError("nicht benutzt", status_code=502, retryable=True)


def _settings(port: int = 1, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "proxy_api_keys": "",
        "primary_provider": "ovh",
        "default_provider": "ovh",
        "ollama_base_url": f"http://127.0.0.1:{port}/v1",
        "ollama_timeout_seconds": 300,
        "ollama_fallback_timeout_seconds": 1,
        # Defaults mit Retries lassen: genau sie haben den Befund zu 3x300 s gemacht.
        "provider_max_retries": 2,
        "provider_retry_backoff_seconds": 0.0,
        "provider_cooldown_seconds": 5,
    }
    values.update(overrides)
    return Settings(**values)


def _registry(settings: Settings) -> tuple[ProviderRegistry, _FakeOvh]:
    registry = ProviderRegistry(settings)
    ovh = _FakeOvh()
    registry._providers["ovh"] = ovh
    registry._state.setdefault("ovh", _ProviderState())
    return registry, ovh


def _ctx() -> ProviderRequestContext:
    return ProviderRequestContext(request_id="t", forward_headers={})


_PAYLOAD = {"model": "classify", "messages": [{"role": "user", "content": "hi"}]}


# ── Unit: Zeitbudget nur, wenn danach noch ein Fallback kommt ──────────────


def test_budget_gilt_fuer_ollama_mit_fallback() -> None:
    r, _ = _registry(_settings())
    out = r._ctx_for_candidate(_ctx(), "ollama", ["ollama", "ovh"])
    assert out.timeout_s == 1.0


def test_kein_budget_wenn_ollama_letzter_kandidat() -> None:
    """Ohne Fallback lohnt Warten (Kaltstart des 14B-Modells)."""
    r, _ = _registry(_settings())
    assert r._ctx_for_candidate(_ctx(), "ollama", ["ovh", "ollama"]).timeout_s is None
    assert r._ctx_for_candidate(_ctx(), "ollama", ["ollama"]).timeout_s is None


def test_kein_budget_fuer_andere_provider() -> None:
    r, _ = _registry(_settings())
    assert r._ctx_for_candidate(_ctx(), "ovh", ["ovh", "ollama"]).timeout_s is None


def test_budget_null_schaltet_ab() -> None:
    r, _ = _registry(_settings(ollama_fallback_timeout_seconds=0))
    assert r._ctx_for_candidate(_ctx(), "ollama", ["ollama", "ovh"]).timeout_s is None


def test_original_ctx_bleibt_unveraendert() -> None:
    r, _ = _registry(_settings())
    ctx = _ctx()
    r._ctx_for_candidate(ctx, "ollama", ["ollama", "ovh"])
    assert ctx.timeout_s is None


# ── Ende-zu-Ende gegen einen echt haengenden Server ────────────────────────


@pytest.mark.asyncio
async def test_haengendes_ollama_faellt_schnell_auf_ovh() -> None:
    async with _HangingServer() as srv:
        registry, ovh = _registry(_settings(srv.port))
        t0 = time.monotonic()
        provider, _model, data, _ = await registry.chat_completions("classify", _PAYLOAD, _ctx())
        dauer = time.monotonic() - t0

    assert provider == "ovh"
    assert data["choices"][0]["message"]["content"] == "ok von ovh"
    assert ovh.calls, "OVH wurde nie gefragt"
    # Ein Versuch (1 s Budget), KEIN Retry-Dreifach — vorher 3 x 300 s.
    assert srv.connections == 1
    assert dauer < 5, f"Fallback dauerte {dauer:.1f}s"


@pytest.mark.asyncio
async def test_zweiter_aufruf_ueberspringt_haengendes_ollama_per_cooldown() -> None:
    async with _HangingServer() as srv:
        registry, _ovh = _registry(_settings(srv.port))
        await registry.chat_completions("classify", _PAYLOAD, _ctx())
        assert registry._is_cooling_down("ollama", scope="classify")
        t0 = time.monotonic()
        provider, _, _, _ = await registry.chat_completions("classify", _PAYLOAD, _ctx())
        dauer = time.monotonic() - t0

    assert provider == "ovh"
    assert srv.connections == 1, "Ollama wurde trotz Cooldown erneut angefragt"
    assert dauer < 0.5


@pytest.mark.asyncio
async def test_cooldown_nach_ollama_timeout_ist_laenger_als_default() -> None:
    async with _HangingServer() as srv:
        registry, _ = _registry(_settings(srv.port, ollama_cooldown_seconds=60))
        await registry.chat_completions("classify", _PAYLOAD, _ctx())
        state = registry._state["ollama:classify"]
    rest = state.cooldown_until - time.time()
    assert 50 < rest <= 60


@pytest.mark.asyncio
async def test_haengendes_ollama_im_stream_faellt_auf_ovh() -> None:
    async with _HangingServer() as srv:
        registry, _ovh = _registry(_settings(srv.port))
        t0 = time.monotonic()
        provider, _, stream, _ = await registry.chat_completions_stream(
            "classify", _PAYLOAD, _ctx()
        )
        chunks = [c async for c in stream]
        dauer = time.monotonic() - t0

    assert provider == "ovh"
    assert b"ok von ovh" in b"".join(chunks)
    assert srv.connections == 1
    assert dauer < 5, f"Stream-Fallback dauerte {dauer:.1f}s"


@pytest.mark.asyncio
async def test_ohne_budget_bleibt_altes_verhalten_timeout_des_providers() -> None:
    """Budget 0 = altes Verhalten: das Provider-Timeout (hier 1 s) gilt unveraendert."""
    async with _HangingServer() as srv:
        registry, _ = _registry(
            _settings(
                srv.port,
                ollama_fallback_timeout_seconds=0,
                ollama_timeout_seconds=1,
                provider_max_retries=0,
            )
        )
        provider, _, _, _ = await registry.chat_completions("classify", _PAYLOAD, _ctx())
    assert provider == "ovh"
    assert srv.connections == 1


@pytest.mark.asyncio
async def test_haengt_ollama_fuer_einen_alias_wird_er_fuer_alle_uebersprungen() -> None:
    """Ein lokaler Host: nach dem Haenger bei ``classify`` zahlt ``draft`` nicht erneut das Budget."""
    async with _HangingServer() as srv:
        registry, _ = _registry(_settings(srv.port))
        await registry.chat_completions("classify", _PAYLOAD, _ctx())
        t0 = time.monotonic()
        provider, _, _, _ = await registry.chat_completions(
            "draft", {**_PAYLOAD, "model": "draft"}, _ctx()
        )
        dauer = time.monotonic() - t0

    assert provider == "ovh"
    assert srv.connections == 1
    assert dauer < 0.5
