"""Guard-Timeouts sind sichtbar (Zaehler + Warnung), fail-open bleibt, Post-Limit am p99.

Befund orkoprox-guard-post-timeout-fail-open-haelfte-1214: Mit 3.0 s liefen auf
oekotopia 57 % der Post-Guard-Checks in ReadTimeout und damit fail-open durch —
sichtbar nur als freie Log-Zeile, ohne Zaehler. Diese Tests waren vor dem Fix rot.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from app.services import content_moderation as cm


def _delta(before: dict, stage: str, model: str, outcome: str) -> int:
    after = cm.guard_outcome_counts()
    key = (stage, model, outcome)
    return after.get(key, 0) - before.get(key, 0)


async def _raise_read_timeout(*_a: Any, **_kw: Any) -> Any:
    raise httpx.ReadTimeout("simulated")


async def _raise_connect_error(*_a: Any, **_kw: Any) -> Any:
    raise httpx.ConnectError("simulated")


def _ok_response(text: str) -> Any:
    async def _post(*_a: Any, **_kw: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": text}}]},
            request=httpx.Request("POST", "http://guard.test/chat/completions"),
        )

    return _post


# ── Default am gemessenen p99 ────────────────────────────────────────────────


def test_post_timeout_default_follows_measured_p99():
    """Gemessenes p99 Qwen3Guard-Gen-8B (2026-12-14): 39.2 s. 3.0 s war zu knapp."""
    from app.config import Settings

    s = Settings(proxy_api_keys="", proxy_auth_required=False)
    assert s.guard_post_timeout_s == cm.GUARD_POST_TIMEOUT_DEFAULT_S
    assert s.guard_post_timeout_s >= 39.2
    assert s.guard_pre_timeout_s == cm.GUARD_PRE_TIMEOUT_DEFAULT_S == 2.0


def test_post_timeout_can_be_overridden():
    from app.config import Settings

    s = Settings(proxy_api_keys="", proxy_auth_required=False, guard_post_timeout_s=5.0)
    assert s.guard_post_timeout_s == 5.0


# ── Timeout: Zaehler + Warnung, fail-open bleibt ────────────────────────────


@pytest.mark.asyncio
async def test_post_timeout_counted_and_warned_fail_open(caplog: pytest.LogCaptureFixture):
    before = cm.guard_outcome_counts()
    with patch.object(httpx.AsyncClient, "post", _raise_read_timeout):
        with caplog.at_level(logging.WARNING, logger=cm.logger.name):
            decision = await cm.check_safety_post(
                "frage",
                "antwort",
                base_url="http://guard.test",
                api_key="k",
                model="Qwen3Guard-Gen-8B",
                timeout_s=0.5,
                fail_open=True,
            )
    assert decision.safety == "Unknown"
    assert decision.is_blocked is False
    assert decision.reason == "guard_unavailable"
    assert _delta(before, "post", "Qwen3Guard-Gen-8B", "timeout") == 1
    assert _delta(before, "post", "Qwen3Guard-Gen-8B", "error") == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("TIMEOUT" in m and "Guard-Post" in m and "Limit 0.5 s" in m for m in warnings)


@pytest.mark.asyncio
async def test_post_timeout_fail_closed_still_blocks():
    with patch.object(httpx.AsyncClient, "post", _raise_read_timeout):
        decision = await cm.check_safety_post(
            "frage",
            "antwort",
            base_url="http://guard.test",
            api_key="k",
            timeout_s=0.5,
            fail_open=False,
        )
    assert decision.is_blocked is True


@pytest.mark.asyncio
async def test_pre_timeout_counted_and_warned(caplog: pytest.LogCaptureFixture):
    before = cm.guard_outcome_counts()
    with patch.object(httpx.AsyncClient, "post", _raise_read_timeout):
        with caplog.at_level(logging.WARNING, logger=cm.logger.name):
            decision = await cm.check_safety_pre(
                "frage",
                base_url="http://guard.test",
                api_key="k",
                model="Qwen3Guard-Gen-0.6B",
                timeout_s=0.5,
            )
    assert decision.is_blocked is False
    assert _delta(before, "pre", "Qwen3Guard-Gen-0.6B", "timeout") == 1
    assert any(
        "TIMEOUT" in r.getMessage() and "Guard-Pre" in r.getMessage() for r in caplog.records
    )


@pytest.mark.asyncio
async def test_non_timeout_error_counted_as_error():
    before = cm.guard_outcome_counts()
    with patch.object(httpx.AsyncClient, "post", _raise_connect_error):
        await cm.check_safety_post(
            "frage",
            "antwort",
            base_url="http://guard.test",
            api_key="k",
            model="Qwen3Guard-Gen-8B",
            timeout_s=0.5,
        )
    assert _delta(before, "post", "Qwen3Guard-Gen-8B", "error") == 1
    assert _delta(before, "post", "Qwen3Guard-Gen-8B", "timeout") == 0


@pytest.mark.asyncio
async def test_success_counted_as_ok():
    before = cm.guard_outcome_counts()
    with patch.object(httpx.AsyncClient, "post", _ok_response("Safety: Safe\nCategories: None")):
        decision = await cm.check_safety_post(
            "frage",
            "antwort",
            base_url="http://guard.test",
            api_key="k",
            model="Qwen3Guard-Gen-8B",
        )
    assert decision.safety == "Safe"
    assert _delta(before, "post", "Qwen3Guard-Gen-8B", "ok") == 1


# ── Prometheus ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_render_guard_metrics_contains_counter_and_histogram():
    with patch.object(httpx.AsyncClient, "post", _raise_read_timeout):
        await cm.check_safety_post(
            "frage",
            "antwort",
            base_url="http://guard.test",
            api_key="k",
            model="Qwen3Guard-Gen-8B",
            timeout_s=0.5,
        )
    text = cm.render_guard_metrics()
    assert "# TYPE llm_proxy_guard_checks_total counter" in text
    assert (
        'llm_proxy_guard_checks_total{stage="post",model="Qwen3Guard-Gen-8B",outcome="timeout"}'
        in text
    )
    assert "# TYPE llm_proxy_guard_latency_ms histogram" in text
    assert (
        'llm_proxy_guard_latency_ms_bucket{stage="post",model="Qwen3Guard-Gen-8B",le="+Inf"}'
        in text
    )


def test_metrics_endpoint_exposes_guard_timeouts(client):
    import asyncio

    async def _one_timeout() -> None:
        with patch.object(httpx.AsyncClient, "post", _raise_read_timeout):
            await cm.check_safety_post(
                "frage",
                "antwort",
                base_url="http://guard.test",
                api_key="k",
                model="Qwen3Guard-Gen-8B",
                timeout_s=0.5,
            )

    asyncio.run(_one_timeout())
    resp = client.get("/metrics", headers={"x-api-key": "test-key"})
    assert resp.status_code == 200
    assert (
        'llm_proxy_guard_checks_total{stage="post",model="Qwen3Guard-Gen-8B",outcome="timeout"}'
        in resp.text
    )
