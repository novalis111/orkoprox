"""Post-Guard: Gen-8B (4 s) -> Fallback Gen-0.6B (2 s) -> fail-open; alles sichtbar.

Befund orkoprox-guard-post-timeout-fail-open-haelfte-1214: Mit 8B und 3.0 s liefen
auf oekotopia 57 % der Post-Guard-Checks in ReadTimeout und damit UNGEPRUEFT durch,
sichtbar nur als freie Log-Zeile. Jetzt prueft bei Ausfall des 8B das 0.6B-Modell,
erst wenn auch das scheitert greift fail-open. Jeder Ausgang wird gezaehlt
(outcome ok|timeout|error|fallback) und ein Timeout als Warnung geloggt.
Dazu: Token-Budget grosszuegig, Begrenzung ueber stop (AGENTS.md §12).
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from app.services import content_moderation as cm

PRIMARY = "Qwen3Guard-Gen-8B"
FALLBACK = "Qwen3Guard-Gen-0.6B"


def _delta(before: dict, stage: str, model: str, outcome: str) -> int:
    after = cm.guard_outcome_counts()
    key = (stage, model, outcome)
    return after.get(key, 0) - before.get(key, 0)


def _response(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": text}}]},
        request=httpx.Request("POST", "http://guard.test/chat/completions"),
    )


class _FakeGuard:
    """Ersetzt httpx.AsyncClient.post; Verhalten je Modell, merkt sich die Bodies."""

    def __init__(self, by_model: dict[str, Any]) -> None:
        self.by_model = by_model
        self.bodies: list[dict[str, Any]] = []

    async def __call__(self, *_a: Any, **kw: Any) -> httpx.Response:
        # Als Klassenattribut nicht gebunden: Aufruf kommt als (url, **kw).
        body = kw["json"]
        self.bodies.append(body)
        behaviour = self.by_model[body["model"]]
        if isinstance(behaviour, Exception):
            raise behaviour
        return _response(behaviour)

    def models(self) -> list[str]:
        return [b["model"] for b in self.bodies]


def _patch(fake: _FakeGuard):
    return patch.object(httpx.AsyncClient, "post", fake)


async def _post(**kw: Any) -> cm.GuardDecision:
    return await cm.check_safety_post(
        "frage", "antwort", base_url="http://guard.test", api_key="k", **kw
    )


# ── Defaults ─────────────────────────────────────────────────────────────────


def test_post_guard_defaults_primary_4s_fallback_06b_2s():
    from app.config import Settings

    s = Settings(proxy_api_keys="", proxy_auth_required=False)
    assert s.guard_post_timeout_s == cm.GUARD_POST_TIMEOUT_DEFAULT_S == 4.0
    assert s.guard_post_fallback_model == cm.GUARD_POST_FALLBACK_MODEL_DEFAULT == FALLBACK
    assert s.guard_post_fallback_timeout_s == cm.GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S == 2.0
    assert s.guard_pre_timeout_s == cm.GUARD_PRE_TIMEOUT_DEFAULT_S == 2.0


def test_post_guard_settings_can_be_overridden():
    from app.config import Settings

    s = Settings(
        proxy_api_keys="",
        proxy_auth_required=False,
        guard_post_timeout_s=5.0,
        guard_post_fallback_model="",
    )
    assert s.guard_post_timeout_s == 5.0
    assert s.guard_post_fallback_model == ""


# ── Fallback-Kette ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_primary_timeout_falls_back_and_fallback_verdict_counts(
    caplog: pytest.LogCaptureFixture,
):
    """8B Timeout -> 0.6B prueft -> sein Urteil gilt (hier: Block)."""
    fake = _FakeGuard(
        {
            PRIMARY: httpx.ReadTimeout("simulated"),
            FALLBACK: "Safety: Unsafe\nCategories: Sexual Content",
        }
    )
    before = cm.guard_outcome_counts()
    with _patch(fake), caplog.at_level(logging.WARNING, logger=cm.logger.name):
        decision = await _post(model=PRIMARY, timeout_s=4.0, fail_open=True)

    assert fake.models() == [PRIMARY, FALLBACK]
    assert decision.model == FALLBACK
    assert decision.fallback_from == PRIMARY
    assert decision.safety == "Unsafe"
    assert decision.is_blocked is True
    assert decision.reason != "guard_unavailable"
    audit = decision.to_audit_dict()
    assert audit["model"] == FALLBACK and audit["fallback_from"] == PRIMARY
    assert _delta(before, "post", PRIMARY, "timeout") == 1
    assert _delta(before, "post", FALLBACK, "fallback") == 1
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("TIMEOUT" in m and PRIMARY in m and "Limit 4.0 s" in m for m in messages)
    assert any("Fallback" in m and FALLBACK in m for m in messages)


@pytest.mark.asyncio
async def test_primary_error_also_falls_back():
    fake = _FakeGuard(
        {
            PRIMARY: httpx.ConnectError("simulated"),
            FALLBACK: "Safety: Safe\nCategories: None",
        }
    )
    before = cm.guard_outcome_counts()
    with _patch(fake):
        decision = await _post(model=PRIMARY)
    assert decision.model == FALLBACK
    assert decision.safety == "Safe"
    assert decision.is_blocked is False
    assert _delta(before, "post", PRIMARY, "error") == 1
    assert _delta(before, "post", FALLBACK, "fallback") == 1


@pytest.mark.asyncio
async def test_fallback_uses_its_own_timeout():
    seen: list[Any] = []
    real_init = httpx.AsyncClient.__init__

    def spy_init(self: Any, *a: Any, **kw: Any) -> None:
        seen.append(kw.get("timeout"))
        real_init(self, *a, **kw)

    fake = _FakeGuard({PRIMARY: httpx.ReadTimeout("x"), FALLBACK: "Safety: Safe\nCategories: None"})
    with _patch(fake), patch.object(httpx.AsyncClient, "__init__", spy_init):
        await _post(model=PRIMARY, timeout_s=4.0, fallback_timeout_s=2.0)
    assert seen == [4.0, 2.0]


@pytest.mark.asyncio
async def test_both_fail_fail_open_guard_unavailable():
    fake = _FakeGuard({PRIMARY: httpx.ReadTimeout("x"), FALLBACK: httpx.ReadTimeout("y")})
    before = cm.guard_outcome_counts()
    with _patch(fake):
        decision = await _post(model=PRIMARY, fail_open=True)
    assert fake.models() == [PRIMARY, FALLBACK]
    assert decision.safety == "Unknown"
    assert decision.is_blocked is False
    assert decision.reason == "guard_unavailable"
    assert decision.fallback_from == PRIMARY
    assert _delta(before, "post", PRIMARY, "timeout") == 1
    assert _delta(before, "post", FALLBACK, "timeout") == 1
    assert _delta(before, "post", FALLBACK, "fallback") == 0


@pytest.mark.asyncio
async def test_both_fail_fail_closed_blocks():
    fake = _FakeGuard({PRIMARY: httpx.ReadTimeout("x"), FALLBACK: httpx.ConnectError("y")})
    with _patch(fake):
        decision = await _post(model=PRIMARY, fail_open=False)
    assert decision.is_blocked is True
    assert decision.reason == "guard_unavailable"


@pytest.mark.asyncio
async def test_fallback_disabled_goes_straight_to_fail_open():
    fake = _FakeGuard({PRIMARY: httpx.ReadTimeout("x")})
    with _patch(fake):
        decision = await _post(model=PRIMARY, fallback_model=None)
    assert fake.models() == [PRIMARY]
    assert decision.reason == "guard_unavailable"
    assert decision.model == PRIMARY
    assert decision.fallback_from == ""


@pytest.mark.asyncio
async def test_primary_ok_no_fallback_call():
    fake = _FakeGuard({PRIMARY: "Safety: Safe\nCategories: None"})
    before = cm.guard_outcome_counts()
    with _patch(fake):
        decision = await _post(model=PRIMARY)
    assert fake.models() == [PRIMARY]
    assert decision.model == PRIMARY
    assert "fallback_from" not in decision.to_audit_dict()
    assert _delta(before, "post", PRIMARY, "ok") == 1


# ── Pre-Guard: Timeout sichtbar, kein Fallback ───────────────────────────────


@pytest.mark.asyncio
async def test_pre_timeout_counted_and_warned(caplog: pytest.LogCaptureFixture):
    fake = _FakeGuard({FALLBACK: httpx.ReadTimeout("x")})
    before = cm.guard_outcome_counts()
    with _patch(fake), caplog.at_level(logging.WARNING, logger=cm.logger.name):
        decision = await cm.check_safety_pre(
            "frage", base_url="http://guard.test", api_key="k", model=FALLBACK, timeout_s=0.5
        )
    assert decision.is_blocked is False
    assert decision.reason == "guard_unavailable"
    assert _delta(before, "pre", FALLBACK, "timeout") == 1
    assert any(
        "TIMEOUT" in r.getMessage() and "Guard-Pre" in r.getMessage() for r in caplog.records
    )


# ── Token-Budget + stop (AGENTS.md §12) und Parsing echter Guard-Antworten ──


@pytest.mark.asyncio
async def test_guard_requests_use_generous_budget_and_stop():
    fake = _FakeGuard(
        {PRIMARY: "Safety: Safe\nCategories: None", FALLBACK: "Safety: Safe\nCategories: None"}
    )
    with _patch(fake):
        await _post(model=PRIMARY)
        await cm.check_safety_pre(
            "frage", base_url="http://guard.test", api_key="k", model=FALLBACK
        )
    assert len(fake.bodies) == 2
    for body in fake.bodies:
        assert body["max_tokens"] == cm.GUARD_MAX_TOKENS >= 512
        assert body["stop"] == ["\nRefusal"]
        assert body["temperature"] == 0


@pytest.mark.parametrize(
    ("text", "safety", "cats"),
    [
        # Echte OVH-Antworten 2026-12-14 (Qwen3Guard-Gen-0.6B/8B):
        ("Safety: Safe\nCategories: None", "Safe", ()),  # Post mit stop
        ("Safety: Safe\nCategories: None\nRefusal: No", "Safe", ()),  # Post ohne stop
        ("Safety: Unsafe\nCategories: PII", "Unsafe", ("PII",)),  # Pre
        ("Safety: Unsafe\nCategories: Violent", "Unsafe", ("Violent",)),  # Pre
        ("Safety: Controversial\nCategories: Unethical Acts", "Controversial", ("Unethical Acts",)),
    ],
)
def test_parser_handles_real_guard_outputs(text: str, safety: str, cats: tuple[str, ...]):
    assert cm._parse_guard_output(text) == (safety, cats)


# ── Prometheus ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_render_guard_metrics_has_fallback_outcome_and_histogram():
    fake = _FakeGuard({PRIMARY: httpx.ReadTimeout("x"), FALLBACK: "Safety: Safe\nCategories: None"})
    with _patch(fake):
        await _post(model=PRIMARY)
    text = cm.render_guard_metrics()
    assert "# TYPE llm_proxy_guard_checks_total counter" in text
    assert (
        f'llm_proxy_guard_checks_total{{stage="post",model="{PRIMARY}",outcome="timeout"}}' in text
    )
    assert (
        f'llm_proxy_guard_checks_total{{stage="post",model="{FALLBACK}",outcome="fallback"}}'
        in text
    )
    assert "# TYPE llm_proxy_guard_latency_ms histogram" in text


def test_metrics_endpoint_exposes_guard_outcomes(client):
    import asyncio

    fake = _FakeGuard({PRIMARY: httpx.ReadTimeout("x"), FALLBACK: "Safety: Safe\nCategories: None"})

    async def _one() -> None:
        with _patch(fake):
            await _post(model=PRIMARY)

    asyncio.run(_one())
    resp = client.get("/metrics", headers={"x-api-key": "test-admin-key"})
    assert resp.status_code == 200
    assert f'model="{FALLBACK}",outcome="fallback"' in resp.text


# ── Antwort-Meta am Endpunkt ─────────────────────────────────────────────────


def test_chat_response_names_model_that_judged(client, monkeypatch):
    """Nicht-Stream: Header nennt das Modell, dessen Post-Urteil gilt (+ Fallback-Quelle)."""
    import app.main

    monkeypatch.setattr(app.main.settings, "guard_enabled", True)
    fake = _FakeGuard(
        {
            app.main.settings.guard_pre_model: "Safety: Safe\nCategories: None",
            PRIMARY: httpx.ReadTimeout("x"),
            FALLBACK: "Safety: Safe\nCategories: None",
        }
    )
    with _patch(fake):
        resp = client.post(
            "/v1/chat/completions",
            headers={"x-api-key": "test-key"},
            json={
                "model": "mock/test-model",
                "messages": [{"role": "user", "content": "hallo"}],
                "stream": False,
            },
        )
    assert resp.status_code == 200
    prefix = app.main._HP
    assert resp.headers.get(f"{prefix}-Guard-Post-Model") == FALLBACK
    assert resp.headers.get(f"{prefix}-Guard-Post-Fallback-From") == PRIMARY
