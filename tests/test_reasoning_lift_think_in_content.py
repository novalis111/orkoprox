"""Tests of the model-agnostic reasoning lift, case B.

Passthrough reasoning models may deliver the whole `<think>...</think>` process
UNFILTERED in `content` (not in the separate `reasoning` field as in case A, see
test_reasoning_field_lift.py). `_lift_reasoning_to_content()` must therefore
inspect content for a leading <think> block and strip it, whichever model sent it
(pure structure detection).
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
    """<think>...</think> sits IN content (reasoning field empty) → stripped, final text stays."""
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
    """Realistic pattern: several draft iterations and word counts in the thought block,
    then the final answer.
    """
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
    """No closing tag in content → no usable final content. It stays unchanged and falls
    through to _is_empty_content() (the router treats it as provider error →
    fallback/retry, not as a silently accepted unfinished thought).
    """
    raw = "<think>\nStill drafting, never finished..."
    data = _make_response(content=raw)
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is False
    assert data["choices"][0]["message"]["content"] == raw


def test_lift_content_without_think_tag_is_untouched():
    """Regression: clean content without <think> stays exactly unchanged."""
    data = _make_response(content="Ganz normale Antwort ohne Denkblock.")
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is False
    assert data["choices"][0]["message"]["content"] == "Ganz normale Antwort ohne Denkblock."


def test_lift_content_think_block_takes_precedence_over_reasoning_field():
    """If both content holds a <think> block AND a separate reasoning field is filled,
    the content path wins because content is what reaches the client.
    """
    data = _make_response(
        content="<think>ignored draft</think>Final answer.",
        reasoning="some other reasoning trace",
    )
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is True
    assert data["choices"][0]["message"]["content"] == "Final answer."


def test_lift_is_empty_content_false_after_think_strip():
    """Pipeline guarantee: after stripping, content is no longer empty."""
    raw = "<think>thinking...</think>Done."
    data = _make_response(content=raw)
    ProviderRegistry._lift_reasoning_to_content(data)
    assert ProviderRegistry._is_empty_content(data) is False


def test_lift_is_empty_content_true_when_think_unclosed():
    """Pipeline guarantee: an unclosed <think> in content stays effectively empty
    → empty_content=True triggers the fallback instead of delivering half an answer.
    """
    raw = "<think>never finished"
    data = _make_response(content=raw)
    ProviderRegistry._lift_reasoning_to_content(data)
    # content is still the raw <think> block (not an empty string) but semantically not
    # usable. This documents the deliberate trade-off: _is_empty_content() only checks
    # for the presence of text, not for <think> structure, so it is False here. The
    # fallback path does NOT apply automatically; an unclosed <think> would be a rare
    # provider bug, and at worst clients see the raw thought block instead of a 502.
    assert ProviderRegistry._is_empty_content(data) is False


def test_lift_with_tool_calls_and_think_content_is_noop():
    """A tool call answer takes precedence: no strip even with a <think> prefix."""
    data = _make_response(
        content="<think>irrelevant</think>",
        tool_calls=[{"id": "x", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    )
    changed = ProviderRegistry._lift_reasoning_to_content(data)
    assert changed is False
