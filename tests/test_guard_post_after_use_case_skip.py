"""Post-Guard laeuft weiter, wenn der Use-Case-Bypass nur den Pre-Guard skippt.

G-GUARD-LAYER: `X-Use-Case` aus `guard_pre_skip_use_cases` (z. B. `avi_chat`)
darf NUR den Eingabe-Filter (Pre-Guard) ueberspringen. Der Ausgabe-Filter
(Post-Guard) muss den Model-Output weiter pruefen — nicht-stream UND stream.

Bis 0.3.0 skippte ein einziges `skip_guard` beide Filter; diese Tests waren
fuer den Use-Case-Fall rot. Kontrollen: Guard global aus und Key-Bypass
skippen weiterhin beide Filter, ohne Header laufen beide.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest


def _safe_decision(model: str) -> Any:
    from app.services.content_moderation import GuardDecision

    return GuardDecision(
        safety="Safe",
        categories=(),
        is_blocked=False,
        reason="test",
        latency_ms=1.0,
        model=model,
    )


@pytest.fixture()
def guard_calls(client, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[tuple[str, ...]]]:
    """Ersetzt Pre-/Post-Guard durch Zaehler; Guard an, Stream-Post-Guard an."""
    import app.main

    calls: dict[str, list[tuple[str, ...]]] = {"pre": [], "post": []}

    async def fake_pre(user_text: str, **_kw: Any) -> Any:
        calls["pre"].append((user_text,))
        return _safe_decision("fake-pre")

    async def fake_post(user_text: str, output: str, **_kw: Any) -> Any:
        calls["post"].append((user_text, output))
        return _safe_decision("fake-post")

    monkeypatch.setattr(app.main, "check_safety_pre", fake_pre)
    monkeypatch.setattr(app.main, "check_safety_post", fake_post)
    monkeypatch.setattr(app.main.settings, "guard_enabled", True)
    monkeypatch.setattr(app.main.settings, "guard_post_stream_enabled", True)
    monkeypatch.setattr(app.main.settings, "guard_bypass_keys", "")
    return calls


def _post_non_stream(client, headers: dict[str, str]):
    return client.post(
        "/v1/chat/completions",
        headers={"x-api-key": "test-key", **headers},
        json={
            "model": "mock/test-model",
            "messages": [{"role": "user", "content": "Zeig mir die Rechnungen"}],
            "stream": False,
        },
    )


def _patch_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.main

    async def body() -> AsyncIterator[bytes]:
        yield b'data: {"choices":[{"delta":{"content":"Hier sind die Rechnungen"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def fake_stream(raw_model, payload, ctx):
        return (
            "stub",
            "test-model",
            body(),
            {
                "raw_model": raw_model,
                "resolved_provider": "stub",
                "resolved_model": "test-model",
                "fallback_chain": ["stub"],
            },
        )

    monkeypatch.setattr(app.main.provider_registry, "chat_completions_stream", fake_stream)


def _post_stream(client, headers: dict[str, str]) -> str:
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"x-api-key": "test-key", **headers},
        json={
            "model": "mock/test-model",
            "messages": [{"role": "user", "content": "Zeig mir die Rechnungen"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        return "".join(response.iter_text())


# ── Kern: Use-Case-Bypass skippt NUR den Pre-Guard ───────────────────────────


@pytest.mark.parametrize("use_case", ["avi_chat", "avi_intent_classify", "mode_classify"])
def test_use_case_skip_runs_post_guard_non_stream(client, guard_calls, use_case):
    resp = _post_non_stream(client, {"X-Use-Case": use_case})
    assert resp.status_code == 200
    assert guard_calls["pre"] == []
    assert len(guard_calls["post"]) == 1
    user_text, output = guard_calls["post"][0]
    assert user_text == "Zeig mir die Rechnungen"
    assert output


def test_use_case_skip_runs_post_guard_stream(client, guard_calls, monkeypatch):
    _patch_stream(monkeypatch)
    text = _post_stream(client, {"X-Use-Case": "avi_chat"})
    assert "Hier sind die Rechnungen" in text
    assert guard_calls["pre"] == []
    assert len(guard_calls["post"]) == 1
    user_text, tail = guard_calls["post"][0]
    assert user_text == "Zeig mir die Rechnungen"
    assert "Hier sind die Rechnungen" in tail


def test_use_case_skip_stream_post_guard_respects_stream_flag(client, guard_calls, monkeypatch):
    """guard_post_stream_enabled=False schaltet nur den Stream-Post-Guard ab."""
    import app.main

    monkeypatch.setattr(app.main.settings, "guard_post_stream_enabled", False)
    _patch_stream(monkeypatch)
    _post_stream(client, {"X-Use-Case": "avi_chat"})
    assert guard_calls["pre"] == []
    assert guard_calls["post"] == []


# ── Kontrollen ───────────────────────────────────────────────────────────────


def test_no_bypass_runs_pre_and_post(client, guard_calls):
    resp = _post_non_stream(client, {})
    assert resp.status_code == 200
    assert len(guard_calls["pre"]) == 1
    assert len(guard_calls["post"]) == 1


def test_guard_disabled_skips_both(client, guard_calls, monkeypatch):
    import app.main

    monkeypatch.setattr(app.main.settings, "guard_enabled", False)
    resp = _post_non_stream(client, {"X-Use-Case": "avi_chat"})
    assert resp.status_code == 200
    assert guard_calls["pre"] == []
    assert guard_calls["post"] == []


def test_key_bypass_skips_both(client, guard_calls, monkeypatch):
    import app.main

    monkeypatch.setattr(app.main.settings, "guard_bypass_keys", "test-key")
    resp = _post_non_stream(client, {"X-Skip-Content-Guard": "true"})
    assert resp.status_code == 200
    assert guard_calls["pre"] == []
    assert guard_calls["post"] == []


def test_skip_header_without_whitelisted_key_runs_both(client, guard_calls):
    resp = _post_non_stream(client, {"X-Skip-Content-Guard": "true"})
    assert resp.status_code == 200
    assert len(guard_calls["pre"]) == 1
    assert len(guard_calls["post"]) == 1


# ── Einheit: _should_skip_post_guard ─────────────────────────────────────────


def _req(headers: dict[str, str]) -> Any:
    class _Headers:
        def __init__(self, h: dict[str, str]) -> None:
            self._h = {k.lower(): v for k, v in h.items()}

        def get(self, key: str, default: str = "") -> str:
            return self._h.get(key.lower(), default)

    return SimpleNamespace(headers=_Headers(headers))


def test_should_skip_post_guard_matrix(monkeypatch: pytest.MonkeyPatch):
    import app.main

    monkeypatch.setattr(app.main.settings, "guard_enabled", True)
    monkeypatch.setattr(app.main.settings, "guard_bypass_keys", "trusted")
    skip_post = app.main._should_skip_post_guard

    assert skip_post("k", _req({"X-Use-Case": "avi_chat"})) is False
    assert skip_post("k", _req({})) is False
    assert skip_post("k", _req({"X-Skip-Content-Guard": "true"})) is False
    assert skip_post("trusted", _req({"X-Skip-Content-Guard": "true"})) is True

    monkeypatch.setattr(app.main.settings, "guard_enabled", False)
    assert skip_post("k", _req({})) is True
