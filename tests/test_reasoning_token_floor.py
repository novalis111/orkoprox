from __future__ import annotations


from app.config import Settings
from app.providers.base import ProviderRequestContext
from app.providers.router import ProviderRegistry, is_reasoning_model


def test_reasoning_floor_raises_small_max_tokens() -> None:
    """A reasoning model with a small max_tokens is raised to the floor."""
    settings = Settings(proxy_api_keys="")
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/gpt-oss-120b",
        "max_tokens": 1400,
        "messages": [{"role": "user", "content": "Hello"}],
    }

    adjusted, policy = registry._apply_model_policy("ovh/gpt-oss-120b", payload)

    assert adjusted["max_tokens"] == 8000
    assert policy["reasoning_floor_applied"] is True
    assert policy["reasoning_floor_from"] == 1400
    assert policy["reasoning_floor_to"] == 8000


def test_reasoning_floor_does_not_cap_large_max_tokens() -> None:
    """The floor only raises, it never caps a large client value."""
    settings = Settings(proxy_api_keys="")
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/gpt-oss-120b",
        "max_tokens": 16000,
        "messages": [{"role": "user", "content": "Hello"}],
    }

    adjusted, policy = registry._apply_model_policy("ovh/gpt-oss-120b", payload)

    assert adjusted["max_tokens"] == 16000
    assert "reasoning_floor_applied" not in policy


def test_reasoning_floor_applies_when_max_tokens_missing() -> None:
    """With max_tokens missing entirely the floor is still set."""
    settings = Settings(proxy_api_keys="")
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/gpt-oss-120b",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    adjusted, policy = registry._apply_model_policy("ovh/gpt-oss-120b", payload)

    assert adjusted["max_tokens"] == 8000
    assert policy["reasoning_floor_applied"] is True
    assert policy["reasoning_floor_from"] is None
    assert policy["reasoning_floor_to"] == 8000


def test_non_reasoning_model_has_no_floor() -> None:
    """A non-reasoning model with a small max_tokens is left alone."""
    settings = Settings(proxy_api_keys="")
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/Mistral-Small-3.2-24B-Instruct-2506",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "Hello"}],
    }

    adjusted, policy = registry._apply_model_policy(
        "ovh/Mistral-Small-3.2-24B-Instruct-2506", payload
    )

    assert adjusted["max_tokens"] == 256
    assert "reasoning_floor_applied" not in policy


def test_reasoning_floor_skips_health_probe() -> None:
    """Health probes are exempt from the floor and stay cheap."""
    settings = Settings(proxy_api_keys="")
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/gpt-oss-120b",
        "max_tokens": 5,
        "messages": [{"role": "user", "content": "ping"}],
    }
    ctx = ProviderRequestContext(request_id="probe", forward_headers={}, is_health_probe=True)

    adjusted, policy = registry._apply_model_policy("ovh/gpt-oss-120b", payload, ctx=ctx)

    assert adjusted["max_tokens"] == 5
    assert "reasoning_floor_applied" not in policy
    assert policy == {"health_probe_bypass": True}


def test_reasoning_floor_configurable_custom_value() -> None:
    """settings.reasoning_min_tokens is configurable (env REASONING_MIN_TOKENS)."""
    settings = Settings(proxy_api_keys="", reasoning_min_tokens=12000)
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/gpt-oss-120b",
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": "Hello"}],
    }

    adjusted, policy = registry._apply_model_policy("ovh/gpt-oss-120b", payload)

    assert adjusted["max_tokens"] == 12000
    assert policy["reasoning_floor_applied"] is True
    assert policy["reasoning_floor_to"] == 12000


def test_reasoning_floor_disabled_when_zero() -> None:
    """reasoning_min_tokens=0 disables the floor."""
    settings = Settings(proxy_api_keys="", reasoning_min_tokens=0)
    registry = ProviderRegistry(settings)
    payload = {
        "model": "ovh/gpt-oss-120b",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "Hello"}],
    }

    adjusted, policy = registry._apply_model_policy("ovh/gpt-oss-120b", payload)

    assert adjusted["max_tokens"] == 100
    assert "reasoning_floor_applied" not in policy


def test_is_reasoning_model_true_cases() -> None:
    """Marker detection: True for known reasoning/thinking models."""
    assert is_reasoning_model("ovh/gpt-oss-120b") is True
    assert is_reasoning_model("gpt-oss-20b") is True
    assert is_reasoning_model("ovh/Qwen3-32B-thinking") is True
    assert is_reasoning_model("deepseek-r1") is True
    assert is_reasoning_model("o3-mini") is True
    assert is_reasoning_model("reason") is True


def test_is_reasoning_model_false_cases() -> None:
    """Marker detection: False for non-reasoning models and empty/None values."""
    assert is_reasoning_model("ovh/Mistral-Small-3.2-24B-Instruct-2506") is False
    assert is_reasoning_model("ovh/Meta-Llama-3_3-70B-Instruct") is False
    assert is_reasoning_model(None) is False
    assert is_reasoning_model("") is False
