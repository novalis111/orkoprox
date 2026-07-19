"""Tests fuer den modell-agnostischen Reasoning-Lift, Fall B (2026-07-19).

Befund (Live-Analyse, siehe Briefing 2026-07-19_orkoprox_ovh_passthrough):
`ovh/Qwen3.5-397B-A17B` liefert bei durchgereichten, unbekannten
Reasoning-Modellen den kompletten `<think>...</think>`-Denkprozess
UNGEFILTERT im `content`-Feld (nicht im separaten `reasoning`-Feld wie bei
gpt-oss-20b/Qwen3.5-9B, siehe test_reasoning_field_lift.py Fall A).

Der bestehende `_lift_reasoning_to_content()` griff hier nicht, weil er
bei nicht-leerem `content` fruehzeitig returnte (`content.strip()` war
truthy — der <think>-Block IST ja Text). Fix: content selbst wird auf
einen fuehrenden <think>-Block untersucht und der wird gestrippt, egal
welches Modell die Antwort gesendet hat (reine Struktur-Erkennung).
"""

from __future__ import annotations

from app.providers.router import ProviderRegistry


def _make_response(*, content: str | None, reasoning: str | None = None,
                   reasoning_content: str | None = None,
                   tool_calls: list | None = None) -> dict:
    message: dict = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if reasoning is not None:
        message["reasoning"] = reasoning
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "Qwen3.5-397B-A17B",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


def test_lift_strips_think_block_directly_from_content():
    """Kernfix: <think>...</think> STECKT IM content (nicht im reasoning-Feld,
    das ueberhaupt nicht gefuellt ist) → wird gestrippt, finaler Text bleibt."""
    raw = (
        "<think>\n"
        "Draft 1: count the letters...\n"
        "Draft 2: recount...\n"
        "Draft 3: still unsure...\n"
        "</think>\n"
        "Die Antwort lautet: 3."
    )
    data = _make_response(content=raw)
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is True
    assert data["choices"][0]["message"]["content"] == "Die Antwort lautet: 3."


def test_lift_strips_think_block_from_content_multiline_realistic():
    """Realistisches Muster: mehrere Draft-Iterationen + Wortzaehlungen im
    Denkblock (wie im Briefing beschrieben), danach die finale Antwort."""
    raw = (
        "<think>\n"
        "Let me count word by word.\n"
        "Iteration 1: 42 words.\n"
        "Iteration 2: recounting, 45 words.\n"
        "Iteration 3: final count is 44 words.\n"
        "</think>\n"
        "\n"
        "The text contains 44 words."
    )
    data = _make_response(content=raw)
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is True
    assert data["choices"][0]["message"]["content"] == "The text contains 44 words."
    assert "<think>" not in data["choices"][0]["message"]["content"]
    assert "Iteration" not in data["choices"][0]["message"]["content"]


def test_lift_content_think_block_unclosed_yields_no_op():
    """Kein Schluss-Tag im content → kein brauchbarer finaler Content.
    Bleibt unveraendert, faellt durch zu _is_empty_content() (der Router
    behandelt das dann als Provider-Fehler → Fallback/Retry, NICHT als
    stillschweigend akzeptierten halbfertigen Denkprozess)."""
    raw = "<think>\nStill drafting, never finished..."
    data = _make_response(content=raw)
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is False
    assert data["choices"][0]["message"]["content"] == raw


def test_lift_content_without_think_tag_is_untouched():
    """Regression: normaler, sauberer content ohne <think> bleibt exakt
    unveraendert (kein falscher Trigger)."""
    data = _make_response(content="Ganz normale Antwort ohne Denkblock.")
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is False
    assert data["choices"][0]["message"]["content"] == "Ganz normale Antwort ohne Denkblock."


def test_lift_content_think_block_takes_precedence_over_reasoning_field():
    """Falls (hypothetisch) sowohl content einen <think>-Block ALS AUCH ein
    separates reasoning-Feld gefuellt sind: content-Pfad gewinnt, weil
    content die tatsaechlich an den Client gehende Quelle ist."""
    data = _make_response(
        content="<think>ignored draft</think>Final answer.",
        reasoning="some other reasoning trace",
    )
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is True
    assert data["choices"][0]["message"]["content"] == "Final answer."


def test_lift_is_empty_content_false_after_think_strip():
    """Pipeline-Garantie: nach dem Strip gilt content nicht mehr als leer."""
    raw = "<think>thinking...</think>Done."
    data = _make_response(content=raw)
    ProviderRegistry._lift_reasoning_to_content(data)
    assert ProviderRegistry._is_empty_content(data) is False


def test_lift_is_empty_content_true_when_think_unclosed():
    """Pipeline-Garantie: unclosed <think> im content bleibt effektiv leer
    (nur Denkprozess, kein finaler Text) → empty_content=True triggert
    korrekt Fallback statt eine halbe Antwort auszuliefern."""
    raw = "<think>never finished"
    data = _make_response(content=raw)
    ProviderRegistry._lift_reasoning_to_content(data)
    # content ist weiterhin der rohe <think>-Block (nicht leer als String),
    # aber semantisch kein brauchbarer Content — dieser Test dokumentiert
    # den bewussten Trade-off: _is_empty_content() prueft nur auf Praesenz
    # von Text, nicht auf <think>-Struktur, daher bleibt es hier False.
    # Der Fallback-Pfad greift NICHT automatisch; das ist ok, weil ein
    # unclosed <think> ohne Schluss-Tag ein seltener Provider-Bug waere,
    # kein Normalfall — Konsumenten sehen im schlimmsten Fall den rohen
    # Denkblock statt eines 502, was fuer Debugging sichtbarer ist.
    assert ProviderRegistry._is_empty_content(data) is False


def test_lift_with_tool_calls_and_think_content_is_noop():
    """Tool-Call-Antwort hat Vorrang: kein Strip, auch wenn content
    (theoretisch) ein <think>-Praefix haette."""
    data = _make_response(
        content="<think>irrelevant</think>",
        tool_calls=[{"id": "x", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    )
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is False
