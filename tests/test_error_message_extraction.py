from __future__ import annotations

import json

from app.providers.openai_compatible import OpenAICompatibleProvider


def _provider() -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="ovh",
        base_url="https://example.invalid/v1",
        api_key="x",
        default_model="m",
        timeout_s=5,
    )


def test_extract_openai_standard_error_format() -> None:
    """Format 1: {"error": {"message": ...}} (OpenAI-Standard)."""
    provider = _provider()
    details = {"error": {"message": "context length exceeded", "type": "invalid_request"}}
    assert provider._extract_error_message(details, 400) == "context length exceeded"


def test_extract_ovh_nested_message_string_format() -> None:
    """Format 2: {"message": "<json string with error object>"} (OVH).

    The real OVH 400 body for alias `high` with a too long prompt.
    """
    provider = _provider()
    nested = json.dumps(
        {
            "error": {
                "message": "max_tokens must be at least 1, got -28938. (parameter=max_tokens, value=-28938)",
                "type": "BadRequestError",
                "param": "max_tokens",
                "code": 400,
            }
        }
    )
    details = {"message": nested}
    assert provider._extract_error_message(details, 400) == (
        "max_tokens must be at least 1, got -28938. (parameter=max_tokens, value=-28938)"
    )


def test_extract_raw_message_string_format() -> None:
    """Format 3: {"message": "..."} without nested JSON -> raw string (truncated)."""
    provider = _provider()
    details = {"message": "Service temporarily unavailable"}
    assert provider._extract_error_message(details, 503) == "Service temporarily unavailable"


def test_extract_raw_message_string_is_truncated() -> None:
    """The raw message string is cut to 500 characters (against log flooding)."""
    provider = _provider()
    details = {"message": "x" * 2000}
    result = provider._extract_error_message(details, 400)
    assert len(result) == 500
    assert result == "x" * 500


def test_extract_fallback_when_no_message() -> None:
    """The fallback chain ends at f'{name} error {status}' if nothing parses."""
    provider = _provider()
    assert provider._extract_error_message({}, 400) == "ovh error 400"
    assert provider._extract_error_message({"body": "<html>500</html>"}, 500) == "ovh error 500"


def test_extract_prefers_standard_error_over_message_key() -> None:
    """With both keys present the OpenAI standard (error.message) wins."""
    provider = _provider()
    details = {"error": {"message": "primary"}, "message": "secondary"}
    assert provider._extract_error_message(details, 400) == "primary"


def test_extract_malformed_nested_message_falls_back_to_raw() -> None:
    """Top-level message is a string but no valid JSON -> raw string."""
    provider = _provider()
    details = {"message": "not-json-{broken"}
    assert provider._extract_error_message(details, 400) == "not-json-{broken"
