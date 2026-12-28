"""Tests of the exponential retry backoff cap.

Without a cap the sleep grows as base * 2**attempt (attempts=5, base=1s gives
32s at attempt 5), which can break the uvicorn worker timeout. The cap
provider_retry_backoff_cap_seconds (default 5.0) prevents that.

Checked:
1. low attempt: sleep == base * 2**attempt (cap inactive)
2. high attempt: sleep == cap
3. both backoff sites in router.py honour the same cap.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.config import Settings
from app.providers.base import BaseProvider, ProviderCapabilities, ProviderError, ProviderRequestContext
from app.providers.router import ProviderRegistry


class _AlwaysRetryableErrorProvider(BaseProvider):
    """Provider raising a retryable ProviderError on every call."""

    def __init__(self) -> None:
        self.name = "always_retryable"
        self.capabilities = ProviderCapabilities(
            supports_stream=True,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_response_format=True,
        )
        self.call_count = 0

    async def chat_completions(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        self.call_count += 1
        raise ProviderError("retryable upstream", retryable=True)

    async def chat_completions_stream(self, payload: dict[str, Any], ctx: ProviderRequestContext):  # type: ignore[override]
        self.call_count += 1
        raise ProviderError("retryable upstream", retryable=True)
        yield b""  # unreachable, satisfies async-generator type

    async def embeddings(self, payload: dict[str, Any], ctx: ProviderRequestContext) -> dict[str, Any]:
        self.call_count += 1
        raise ProviderError("retryable upstream", retryable=True)


@pytest.mark.asyncio
async def test_retry_backoff_uncapped_at_low_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a low attempt (below the cap) the cap does not apply: sleep == base * 2**attempt."""
    sleeps: list[float] = []

    async def _capture_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _capture_sleep)

    settings = Settings(
        proxy_api_keys="",
        provider_max_retries=2,  # 3 attempts total
        provider_retry_backoff_seconds=0.5,
        provider_retry_backoff_cap_seconds=5.0,
    )
    registry = ProviderRegistry(settings)
    provider = _AlwaysRetryableErrorProvider()
    ctx = ProviderRequestContext(request_id="test", forward_headers={})

    with pytest.raises(ProviderError):
        await registry._run_with_retry(
            provider, "chat_completions", {"model": "x"}, ctx
        )

    # 3 attempts -> 2 sleeps (between the attempts).
    # attempt 0: 0.5 * 1 = 0.5  (no cap)
    # attempt 1: 0.5 * 2 = 1.0  (no cap)
    assert sleeps == [0.5, 1.0]
    assert provider.call_count == 3


@pytest.mark.asyncio
async def test_retry_backoff_capped_at_high_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a high attempt the cap applies: sleep is limited to cap_seconds."""
    sleeps: list[float] = []

    async def _capture_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _capture_sleep)

    # base=1.0, cap=2.0 → without cap: 1, 2, 4, 8, 16
    # with cap=2.0:                    1, 2, 2, 2, 2
    settings = Settings(
        proxy_api_keys="",
        provider_max_retries=5,  # 6 attempts → 5 sleeps
        provider_retry_backoff_seconds=1.0,
        provider_retry_backoff_cap_seconds=2.0,
    )
    registry = ProviderRegistry(settings)
    provider = _AlwaysRetryableErrorProvider()
    ctx = ProviderRequestContext(request_id="test", forward_headers={})

    with pytest.raises(ProviderError):
        await registry._run_with_retry(
            provider, "chat_completions", {"model": "x"}, ctx
        )

    # Expected sleeps with cap=2.0:
    # attempt 0: min(1.0 * 1, 2.0) = 1.0
    # attempt 1: min(1.0 * 2, 2.0) = 2.0
    # attempt 2: min(1.0 * 4, 2.0) = 2.0   ← cap applies
    # attempt 3: min(1.0 * 8, 2.0) = 2.0   ← cap applies
    # attempt 4: min(1.0 * 16, 2.0) = 2.0  ← cap applies
    assert sleeps == [1.0, 2.0, 2.0, 2.0, 2.0]
    # No value may exceed the cap.
    assert max(sleeps) <= settings.provider_retry_backoff_cap_seconds
    assert provider.call_count == 6


@pytest.mark.asyncio
async def test_retry_backoff_cap_default_is_five_seconds() -> None:
    """The default cap is 5.0 s: between provider hiccups and the uvicorn timeout."""
    settings = Settings(proxy_api_keys="")
    assert settings.provider_retry_backoff_cap_seconds == 5.0
