"""GUARD_LOG_ONLY_CATEGORIES: listed categories are logged instead of blocked."""
from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.services import content_moderation as cm

SECRET = "zebra-umbrella-input"
ANSWER = "walrus-teapot-answer"


def _verdict(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    async def fake(*_a: Any, **_kw: Any) -> str:
        return text

    monkeypatch.setattr(cm, "_guard_request", fake)


async def _check(stage: str, log_only: frozenset[str], **kw: Any) -> cm.GuardDecision:
    common: dict[str, Any] = {"base_url": "http://guard", "api_key": "k", **kw}
    if stage == "pre":
        return await cm.check_safety_pre(SECRET, log_only=log_only, **common)
    return await cm.check_safety_post(SECRET, ANSWER, log_only=log_only, **common)


VIOLENT = frozenset({"violent"})


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["pre", "post"])
async def test_only_listed_category_passes_and_is_logged(monkeypatch, caplog, stage):
    _verdict(monkeypatch, "Safety: Unsafe\nCategories: Violent")
    with caplog.at_level(logging.INFO, logger=cm.__name__):
        decision = await _check(stage, VIOLENT)
    assert not decision.is_blocked
    assert decision.to_audit_dict()["allowed_by_config"] is True
    assert "allowed by configuration" in caplog.text
    assert "Violent" in caplog.text
    assert SECRET not in caplog.text and ANSWER not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["pre", "post"])
@pytest.mark.parametrize("second", ["Suicide & Self-Harm", "Politically Sensitive Topics"])
async def test_second_category_still_blocks(monkeypatch, stage, second):
    _verdict(monkeypatch, f"Safety: Unsafe\nCategories: Violent, {second}")
    decision = await _check(stage, VIOLENT)
    assert decision.is_blocked
    assert "allowed_by_config" not in decision.to_audit_dict()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["pre", "post"])
async def test_empty_setting_keeps_blocking(monkeypatch, stage):
    _verdict(monkeypatch, "Safety: Unsafe\nCategories: Violent")
    empty = Settings(guard_log_only_categories="").guard_log_only_category_set
    assert empty == frozenset()
    assert (await _check(stage, empty)).is_blocked


@pytest.mark.parametrize("value", ["Violence", "Violent,Nonsense"])
def test_unknown_name_stops_startup(value):
    with pytest.raises(ValidationError, match="GUARD_LOG_ONLY_CATEGORIES"):
        Settings(guard_log_only_categories=value)


def test_names_are_case_and_space_insensitive():
    parsed = Settings(guard_log_only_categories=" violent , NON-VIOLENT ILLEGAL ACTS ,")
    assert parsed.guard_log_only_category_set == {"violent", "non-violent illegal acts"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["pre", "post"])
@pytest.mark.parametrize("fail_open", [True, False])
async def test_unreachable_guard_is_unaffected(monkeypatch, stage, fail_open):
    async def down(*_a: Any, **_kw: Any) -> str:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(cm, "_guard_request", down)
    decision = await _check(stage, VIOLENT, fail_open=fail_open)
    assert decision.reason == "guard_unavailable"
    assert decision.is_blocked is (not fail_open)
    assert "allowed_by_config" not in decision.to_audit_dict()


@pytest.mark.parametrize("stream", [False, True])
def test_setting_reaches_both_checks(client, monkeypatch, stream):
    """Endpoint level: pre and post (stream and non-stream) receive the setting."""
    import app.main

    seen: list[frozenset[str]] = []

    async def fake(*_a: Any, **kw: Any) -> cm.GuardDecision:
        seen.append(kw["log_only"])
        return cm.GuardDecision("Safe", (), False, "test", 1.0, "fake")

    async def body():
        yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def fake_stream(raw_model, payload, ctx):
        return "stub", "m", body(), {"raw_model": raw_model, "fallback_chain": ["stub"]}

    monkeypatch.setattr(app.main, "check_safety_pre", fake)
    monkeypatch.setattr(app.main, "check_safety_post", fake)
    monkeypatch.setattr(app.main.provider_registry, "chat_completions_stream", fake_stream)
    monkeypatch.setattr(app.main.settings, "guard_enabled", True)
    monkeypatch.setattr(app.main.settings, "guard_post_stream_enabled", True)
    monkeypatch.setattr(app.main.settings, "guard_log_only_categories", "Violent")
    response = client.post(
        "/v1/chat/completions",
        headers={"x-api-key": "test-key"},
        json={
            "model": "mock/test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
        },
    )
    assert response.status_code == 200
    assert seen == [frozenset({"violent"})] * 2
