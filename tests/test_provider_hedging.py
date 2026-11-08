# AUDITED-2026-11-08 (orkoprox-befund-buendel-1107): Tiefen-Audit, Datei vollstaendig gelesen.
"""Hedging gegen OVH-Haenger (Befund orkoprox-ovh-haenger-timeout-retry-1107).

Gemessen (48 h, n=10000): p50 445 ms, aber p95 16,2 s, p99 50,9 s, max 267 s;
380 Anfragen > 20 s, alle ``provider=ovh`` und trotzdem 200. Ein haengender
Request wartete bis zum Provider-Timeout (Default 120 s) und wurde erst danach
wiederholt. Erwartung: haengt der erste Request, geht nach kurzer Wartezeit ein
zweiter raus und die erste Antwort gewinnt.

Die End-zu-Ende-Tests laufen gegen einen ECHTEN TCP-Server, dessen ERSTE
Verbindung haengt (nimmt an, antwortet nie) und dessen weitere Verbindungen
normal antworten — damit liegt der echte httpx-Pfad des
``OpenAICompatibleProvider`` im Test, nicht ein Fake.
"""

from __future__ import annotations

import asyncio
import json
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
from app.providers.hedging import hedge_delay_seconds, hedged
from app.providers.ollama import OllamaProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.router import ProviderRegistry, _ProviderState

# ── Unit: Wartezeit ────────────────────────────────────────────────────────


def _delay(payload: dict[str, Any], **kw: Any) -> float:
    base = {"floor_s": 15.0, "min_tokens_per_second": 40.0, "default_output_tokens": 1024}
    base.update(kw)
    return hedge_delay_seconds(payload, **base)


def test_wartezeit_untergrenze_gilt_bei_kleinem_max_tokens() -> None:
    assert _delay({"max_tokens": 100}) == 15.0  # 100/40 = 2,5 s < Floor


def test_wartezeit_waechst_mit_max_tokens() -> None:
    """Lange Antwort darf natuerlich lange laufen: 4000 Tokens / 40 tok/s = 100 s."""
    assert _delay({"max_tokens": 4000}) == 100.0
    assert _delay({"max_completion_tokens": 4000}) == 100.0


def test_reasoning_floor_wird_praktisch_nie_gehedgt() -> None:
    """Reasoning-Floor max_tokens=8000 -> 200 s > Provider-Timeout: kein Zwilling."""
    assert _delay({"max_tokens": 8000}) == 200.0


def test_ohne_max_tokens_gilt_der_default() -> None:
    assert _delay({}) == 1024 / 40.0
    assert _delay({"max_tokens": None}) == 1024 / 40.0
    assert _delay({"max_tokens": 0}) == 1024 / 40.0
    assert _delay({"max_tokens": True}) == 1024 / 40.0  # bool ist kein Wert


def test_floor_null_schaltet_ab() -> None:
    assert _delay({"max_tokens": 4000}, floor_s=0) == 0.0


# ── Unit: hedged() ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_schneller_erster_versuch_startet_keinen_zweiten() -> None:
    starts = 0

    async def start() -> str:
        nonlocal starts
        starts += 1
        return "ok"

    assert await hedged(start, 0.2) == "ok"
    assert starts == 1


@pytest.mark.asyncio
async def test_haengender_erster_versuch_zweiter_gewinnt_und_erster_wird_abgebrochen() -> None:
    starts = 0
    cancelled = asyncio.Event()
    hedges: list[bool] = []

    async def start() -> str:
        nonlocal starts
        starts += 1
        if starts == 1:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return "zweiter"

    t0 = time.monotonic()
    result = await hedged(start, 0.05, on_hedge=lambda: hedges.append(True))
    assert result == "zweiter"
    assert time.monotonic() - t0 < 1
    assert starts == 2
    assert hedges == [True]
    assert cancelled.is_set(), "der haengende Erstversuch lief weiter"


@pytest.mark.asyncio
async def test_schneller_fehler_des_ersten_wird_sofort_geworfen_ohne_zwilling() -> None:
    starts = 0

    async def start() -> str:
        nonlocal starts
        starts += 1
        raise ProviderError("kaputt", retryable=True)

    with pytest.raises(ProviderError, match="kaputt"):
        await hedged(start, 5.0)
    assert starts == 1


@pytest.mark.asyncio
async def test_scheitern_beide_kommt_der_fehler_des_ersten() -> None:
    starts = 0

    async def start() -> str:
        nonlocal starts
        starts += 1
        n = starts
        await asyncio.sleep(0.15 if n == 1 else 0.01)
        raise ProviderError(f"fehler-{n}")

    with pytest.raises(ProviderError, match="fehler-1"):
        await hedged(start, 0.05)
    assert starts == 2


@pytest.mark.asyncio
async def test_gescheiterter_zwilling_stoert_den_spaeten_ersten_nicht() -> None:
    starts = 0

    async def start() -> str:
        nonlocal starts
        starts += 1
        if starts == 1:
            await asyncio.sleep(0.15)
            return "erster"
        raise ProviderError("zwilling kaputt")

    assert await hedged(start, 0.05) == "erster"


@pytest.mark.asyncio
async def test_hedge_null_ist_einfacher_aufruf() -> None:
    starts = 0

    async def start() -> str:
        nonlocal starts
        starts += 1
        await asyncio.sleep(0.05)
        return "ok"

    assert await hedged(start, 0) == "ok"
    assert starts == 1


@pytest.mark.asyncio
async def test_aeusserer_abbruch_bricht_beide_versuche_ab() -> None:
    cancelled = 0

    async def start() -> str:
        nonlocal cancelled
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled += 1
            raise
        return "nie"

    task = asyncio.ensure_future(hedged(start, 0.05))
    await asyncio.sleep(0.2)  # Hedge ist raus
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled == 2


# ── Echter Server: erste Verbindung haengt, weitere antworten ──────────────


class _FlakyOvh:
    """TCP-Server, dessen ersten ``hang_first`` Verbindungen haengen (kein Byte zurueck)."""

    def __init__(self, hang_first: int = 1) -> None:
        self.hang_first = hang_first
        self.connections = 0
        self.port = 0
        self._server: asyncio.AbstractServer | None = None
        self._writers: list[asyncio.StreamWriter] = []

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        number = self.connections
        self._writers.append(writer)
        try:
            request = await reader.read(65536)
            if number <= self.hang_first:
                await asyncio.sleep(3600)
                return
            stream = b'"stream": true' in request or b'"stream":true' in request
            if stream:
                body = (
                    b'data: {"choices":[{"delta":{"content":"ok von ovh"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                head = (
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                    b"connection: close\r\n\r\n"
                )
            else:
                body = json.dumps(
                    {
                        "id": "x",
                        "object": "chat.completion",
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok von ovh"},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                ).encode()
                head = (
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                    + f"content-length: {len(body)}\r\nconnection: close\r\n\r\n".encode()
                )
            writer.write(head + body)
            await writer.drain()
            writer.close()
        except (asyncio.CancelledError, ConnectionError):
            pass

    async def __aenter__(self) -> _FlakyOvh:  # noqa: PYI034
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        for w in self._writers:
            w.close()
        assert self._server is not None
        self._server.close()


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "proxy_api_keys": "",
        "primary_provider": "ovh",
        "default_provider": "ovh",
        "request_timeout_seconds": 30,
        "provider_max_retries": 2,
        "provider_retry_backoff_seconds": 0.0,
        # Wartezeit = Floor: kein max_tokens-Zuschlag im Test.
        "provider_hedge_after_seconds": 0.2,
        "provider_hedge_default_output_tokens": 0,
        "provider_stream_hedge_after_seconds": 0.2,
    }
    values.update(overrides)
    return Settings(**values)


def _registry(srv: _FlakyOvh, settings: Settings) -> ProviderRegistry:
    registry = ProviderRegistry(settings)
    registry._providers["ovh"] = OpenAICompatibleProvider(
        name="ovh",
        base_url=f"http://127.0.0.1:{srv.port}/v1",
        api_key="x",
        default_model="m",
        timeout_s=settings.request_timeout_seconds,
    )
    registry._state.setdefault("ovh", _ProviderState())
    return registry


def _ctx() -> ProviderRequestContext:
    return ProviderRequestContext(request_id="t", forward_headers={})


_PAYLOAD = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.asyncio
async def test_haengender_ovh_request_wird_durch_zwilling_beantwortet() -> None:
    """Kern des Befunds: erste Verbindung haengt, Antwort kommt trotzdem in < 3 s (vorher 120 s)."""
    async with _FlakyOvh(hang_first=1) as srv:
        registry = _registry(srv, _settings())
        t0 = time.monotonic()
        provider, _model, data, _ = await registry.chat_completions("chat", _PAYLOAD, _ctx())
        dauer = time.monotonic() - t0

    assert provider == "ovh"
    assert data["choices"][0]["message"]["content"] == "ok von ovh"
    assert srv.connections == 2, "genau ein Zwilling erwartet"
    assert dauer < 3, f"Antwort dauerte {dauer:.1f}s"


@pytest.mark.asyncio
async def test_sabotage_ohne_hedging_haengt_der_request() -> None:
    """Sabotage-Probe: Hedging aus -> derselbe Aufruf kommt im Zeitfenster NICHT zurueck."""
    async with _FlakyOvh(hang_first=1) as srv:
        registry = _registry(srv, _settings(provider_hedge_after_seconds=0))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(registry.chat_completions("chat", _PAYLOAD, _ctx()), timeout=1.5)
        assert srv.connections == 1


@pytest.mark.asyncio
async def test_gesunder_request_bekommt_keinen_zwilling() -> None:
    async with _FlakyOvh(hang_first=0) as srv:
        registry = _registry(srv, _settings())
        await registry.chat_completions("chat", _PAYLOAD, _ctx())
    assert srv.connections == 1


@pytest.mark.asyncio
async def test_reasoning_request_mit_grossem_max_tokens_wird_nicht_gehedgt() -> None:
    """max_tokens=8000 (Reasoning-Floor) -> Wartezeit 200 s: der haengende Erstversuch bleibt allein."""
    async with _FlakyOvh(hang_first=1) as srv:
        registry = _registry(srv, _settings())
        payload = {**_PAYLOAD, "max_tokens": 8000}
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(registry.chat_completions("chat", payload, _ctx()), timeout=1.0)
        assert srv.connections == 1


@pytest.mark.asyncio
async def test_haengender_stream_wird_durch_zweiten_stream_beantwortet() -> None:
    async with _FlakyOvh(hang_first=1) as srv:
        registry = _registry(srv, _settings())
        t0 = time.monotonic()
        provider, _model, stream, _ = await registry.chat_completions_stream(
            "chat", _PAYLOAD, _ctx()
        )
        chunks = [c async for c in stream]
        dauer = time.monotonic() - t0

    assert provider == "ovh"
    assert b"ok von ovh" in b"".join(chunks)
    assert srv.connections == 2
    assert dauer < 3, f"Stream-Start dauerte {dauer:.1f}s"


@pytest.mark.asyncio
async def test_sabotage_stream_ohne_hedging_haengt() -> None:
    async with _FlakyOvh(hang_first=1) as srv:
        registry = _registry(srv, _settings(provider_stream_hedge_after_seconds=0))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                registry.chat_completions_stream("chat", _PAYLOAD, _ctx()), timeout=1.5
            )
        assert srv.connections == 1


@pytest.mark.asyncio
async def test_gesunder_stream_bekommt_keinen_zwilling() -> None:
    async with _FlakyOvh(hang_first=0) as srv:
        registry = _registry(srv, _settings())
        _p, _m, stream, _ = await registry.chat_completions_stream("chat", _PAYLOAD, _ctx())
        _ = [c async for c in stream]
    assert srv.connections == 1


# ── Provider-Flag ──────────────────────────────────────────────────────────


def test_hedgeable_remote_ja_ollama_nein() -> None:
    assert OpenAICompatibleProvider.hedgeable is True
    assert OllamaProvider.hedgeable is False
    assert BaseProvider.hedgeable is False


# ── Timeout, der das ganze Budget gekostet hat, wird nicht wiederholt ──────


class _TimeoutProvider(BaseProvider):
    hedgeable = False

    def __init__(self, dauer_s: float, timeout_s: float) -> None:
        self.name = "zeitprovider"
        self.capabilities = ProviderCapabilities()
        self.timeout_s = timeout_s
        self.dauer_s = dauer_s
        self.calls = 0

    async def chat_completions(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        self.calls += 1
        await asyncio.sleep(self.dauer_s)
        raise ProviderError("timeout", status_code=504, code="upstream_timeout", retryable=True)

    async def chat_completions_stream(  # type: ignore[override]
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> AsyncIterator[bytes]:
        raise NotImplementedError
        yield b""

    async def embeddings(self, payload, ctx):  # type: ignore[override]
        raise NotImplementedError


@pytest.mark.asyncio
async def test_timeout_mit_vollem_budget_wird_nicht_wiederholt() -> None:
    """Vorher: 3 x 120 s. Jetzt: ein Versuch, wenn er das ganze Provider-Timeout gekostet hat."""
    registry = ProviderRegistry(_settings(provider_max_retries=2))
    provider = _TimeoutProvider(dauer_s=0.2, timeout_s=0.2)
    with pytest.raises(ProviderError) as info:
        await registry._run_with_retry(provider, "chat_completions", {"model": "x"}, _ctx())
    assert info.value.code == "upstream_timeout"
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_schneller_timeout_fehler_bleibt_retrybar() -> None:
    """Ein Timeout-Fehler, der VIEL frueher kam als das Budget (z.B. Connect), wird wiederholt."""
    registry = ProviderRegistry(_settings(provider_max_retries=2))
    provider = _TimeoutProvider(dauer_s=0.0, timeout_s=120)
    with pytest.raises(ProviderError):
        await registry._run_with_retry(provider, "chat_completions", {"model": "x"}, _ctx())
    assert provider.calls == 3
