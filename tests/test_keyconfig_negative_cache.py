"""Tests of the negative-cache TTL in TokenMeteringService.

A permanently cached negative lookup would mean that a key written by another
process (keyconfig_bootstrap.py) is never seen without a restart. The negative
cache therefore expires after NEGATIVE_CACHE_TTL_S=30s and Redis is asked again.
"""
from __future__ import annotations

import json
import time
from typing import Any

from app.token_metering import (
    NEGATIVE_CACHE_TTL_S,
    KeyConfig,
    TokenMeteringService,
)


class _FakeRedis:
    """Minimal fake with a dict backend, enough for cache tests."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self._store: dict[str, str] = dict(initial or {})

    def get(self, key: str) -> Any:
        return self._store.get(key)

    def set(self, key: str, value: str) -> None:
        self._store[key] = value

    def insert(self, key: str, value: str) -> None:
        """Test-Hilfe: simuliert externen Schreiber (z.B. keyconfig_bootstrap)."""
        self._store[key] = value

    def remove(self, key: str) -> None:
        self._store.pop(key, None)


def _make_config(tenant: str = "t1", daily: int = 1000) -> KeyConfig:
    return KeyConfig(tenant_id=tenant, daily_token_limit=daily)


# ─── Negative-Cache-TTL Verhalten ─────────────────────────────────────


def test_negative_cache_ttl_is_30_seconds():
    """The default TTL is 30 s: balance between dampening bots and seeing bootstrap writes."""
    assert NEGATIVE_CACHE_TTL_S == 30.0


def test_negative_lookup_cached_for_ttl_window(monkeypatch):
    """Within the TTL the negative-cache entry is used, no Redis hit."""
    fake = _FakeRedis()
    svc = TokenMeteringService(redis_client=fake)

    # Erster Lookup: Miss, schreibt in Negative-Cache
    assert svc.get_key_config("nope") is None
    assert "nope" in svc._negative_cache

    # Wir tracken Redis-Calls
    call_count = {"n": 0}
    original_get = fake.get

    def _counting_get(key: str) -> Any:
        call_count["n"] += 1
        return original_get(key)

    fake.get = _counting_get  # type: ignore[method-assign]

    # Second lookup within the TTL: no Redis hit, cache only
    assert svc.get_key_config("nope") is None
    assert call_count["n"] == 0  # Redis NICHT befragt


def test_negative_cache_expires_after_ttl(monkeypatch):
    """After the TTL Redis is asked again."""
    fake = _FakeRedis()
    svc = TokenMeteringService(redis_client=fake)

    # Erste Abfrage: Miss
    assert svc.get_key_config("future_key") is None
    assert "future_key" in svc._negative_cache

    # Monkey-patch monotonic: simulate 31 s in the future
    real_monotonic = time.monotonic
    fake_now = real_monotonic() + 31.0
    monkeypatch.setattr("app.token_metering.time.monotonic", lambda: fake_now)

    # An external process writes the key (simulates keyconfig_bootstrap)
    cfg = _make_config(tenant="future")
    fake.insert("metering:config:future_key", json.dumps(cfg.to_dict()))

    # Lookup after expiry: Redis is asked again and the key is found
    result = svc.get_key_config("future_key")
    assert result is not None
    assert result.tenant_id == "future"

    # Negative-Cache-Eintrag wurde verworfen (durch positiven Hit invalidiert)
    assert "future_key" not in svc._negative_cache


def test_negative_cache_within_ttl_returns_none_even_if_redis_now_has_key(monkeypatch):
    """Cache guarantee: within the TTL there is NO Redis hit.

    If bootstrap writes the key while the negative cache is active, the server sees
    it only after the TTL — by design (hot-path dampening, no bot hammering).
    """
    fake = _FakeRedis()
    svc = TokenMeteringService(redis_client=fake)

    # Negativ-Cache aktivieren
    assert svc.get_key_config("racing_key") is None

    # External writer adds the key within the TTL
    cfg = _make_config(tenant="racing")
    fake.insert("metering:config:racing_key", json.dumps(cfg.to_dict()))

    # Lookup within the TTL returns None (cache applies)
    assert svc.get_key_config("racing_key") is None


def test_register_key_invalidates_negative_cache():
    """If the server process itself writes the key, the negative cache must be
    invalidated at once, without waiting for the TTL.
    """
    fake = _FakeRedis()
    svc = TokenMeteringService(redis_client=fake)

    # Negative-Cache aktivieren
    assert svc.get_key_config("self_written") is None
    assert "self_written" in svc._negative_cache

    # Webserver schreibt selbst
    cfg = _make_config(tenant="self")
    svc.register_key("self_written", cfg)

    # Negative-Cache invalidiert
    assert "self_written" not in svc._negative_cache

    # The next lookup finds the key at once (positive cache)
    result = svc.get_key_config("self_written")
    assert result is not None
    assert result.tenant_id == "self"


def test_revoke_key_clears_both_caches():
    """revoke_key() removes the entry from positive AND negative cache."""
    fake = _FakeRedis()
    svc = TokenMeteringService(redis_client=fake)

    cfg = _make_config(tenant="to_revoke")
    svc.register_key("revoke_key", cfg)
    assert "revoke_key" in svc._config_cache

    svc.revoke_key("revoke_key")
    assert "revoke_key" not in svc._config_cache
    assert "revoke_key" not in svc._negative_cache


def test_positive_cache_unaffected_by_negative_cache_ttl(monkeypatch):
    """The positive cache has NO TTL, only the negative cache."""
    fake = _FakeRedis()
    svc = TokenMeteringService(redis_client=fake)

    cfg = _make_config(tenant="t1")
    fake.insert("metering:config:active_key", json.dumps(cfg.to_dict()))

    # Lookup: Treffer, in Positive-Cache
    result1 = svc.get_key_config("active_key")
    assert result1 is not None

    # Monkey-patch monotonic — 60s in Zukunft (jenseits TTL)
    fake_now = time.monotonic() + 60.0
    monkeypatch.setattr("app.token_metering.time.monotonic", lambda: fake_now)

    # An external writer removes the key
    fake.remove("metering:config:active_key")

    # Lookup: from the positive cache, do NOT ask Redis again
    # (the positive cache is only invalidated via register_key/revoke_key)
    result2 = svc.get_key_config("active_key")
    assert result2 is not None
    assert result2.tenant_id == "t1"
