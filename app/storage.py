# AUDITED-2026-12-29 (orkoprox-befund-buendel-1228-2): Tiefen-Audit, Datei vollstaendig gelesen.
"""Pluggable key-value storage for metering and caches.

The gateway needs a small set of storage operations: store/fetch a JSON blob
(key configs), atomically increment a set of counters with a TTL (usage), read
a counter hash, and scan keys by prefix (admin listing).

Two backends implement this:

- ``RedisStore``  — wraps a Redis client; the production / multi-process choice.
- ``MemoryStore`` — in-process, thread-safe, with lazy TTL expiry. This is the
  Zero-Config default: ``docker run`` works with no Redis, and per-key quotas
  still function. Trade-off: in-memory state resets on restart, which is fine
  for daily/monthly windows in a single-container deployment.

A persistent single-node backend (e.g. SQLite) or a coordinated multi-node
backend (Enterprise) can implement the same protocol without touching callers.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Protocol


class KeyValueStore(Protocol):
    """Storage operations required by the metering service."""

    def get_str(self, key: str) -> str | None: ...

    def set_str(self, key: str, value: str) -> None: ...

    def delete(self, key: str) -> None: ...

    def incr_fields(self, key: str, fields: dict[str, int], ttl_seconds: int) -> dict[str, int]:
        """Atomically add to each counter field, set/refresh TTL, return the
        full resulting field map (all integer counters for the key)."""
        ...

    def get_fields(self, key: str) -> dict[str, int]:
        """Return all integer counter fields for a key (empty dict if absent)."""
        ...

    def scan_prefix(self, prefix: str) -> list[str]:
        """Return all keys starting with ``prefix``."""
        ...


class RedisStore:
    """KeyValueStore backed by a Redis client (decode_responses=False)."""

    def __init__(self, redis_client: Any) -> None:
        self._r = redis_client

    def get_str(self, key: str) -> str | None:
        raw = self._r.get(key)
        if raw is None:
            return None
        return raw.decode() if isinstance(raw, bytes) else raw

    def set_str(self, key: str, value: str) -> None:
        self._r.set(key, value)

    def delete(self, key: str) -> None:
        self._r.delete(key)

    def incr_fields(self, key: str, fields: dict[str, int], ttl_seconds: int) -> dict[str, int]:
        pipe = self._r.pipeline()
        for field, amount in fields.items():
            pipe.hincrby(key, field, amount)
        pipe.expire(key, ttl_seconds)
        pipe.execute()
        return self.get_fields(key)

    def get_fields(self, key: str) -> dict[str, int]:
        raw = self._r.hgetall(key)
        if not raw:
            return {}
        out: dict[str, int] = {}
        for k, v in raw.items():
            kk = k.decode() if isinstance(k, bytes) else k
            try:
                out[kk] = int(v)
            except (TypeError, ValueError):
                continue
        return out

    def scan_prefix(self, prefix: str) -> list[str]:
        keys: list[str] = []
        cursor = 0
        while True:
            cursor, found = self._r.scan(cursor, match=f"{prefix}*", count=100)
            for raw in found:
                keys.append(raw.decode() if isinstance(raw, bytes) else raw)
            if cursor == 0:
                break
        return keys

    def check_persistence(self) -> tuple[bool, str]:
        """Inspect Redis persistence settings (AOF / RDB).

        Returns ``(is_persistent, mode)``:
        - ``(False, "redis_ephemeral")`` when both ``appendonly`` is disabled and
          ``save`` is empty (a Redis restart wipes all counters and quotas).
        - ``(True, "redis_persistent")`` when AOF or RDB snapshotting is enabled.
        - ``(True, "redis_unknown")`` if the server disallows ``CONFIG GET``
          (e.g. managed Redis or test doubles).
        """
        config_get = getattr(self._r, "config_get", None)
        if not callable(config_get):
            return True, "redis_unknown"
        try:
            aof_raw = config_get("appendonly")
            save_raw = config_get("save")
        except Exception:  # noqa: BLE001 — restricted Redis or fake without CONFIG
            return True, "redis_unknown"
        if not isinstance(aof_raw, dict) or not isinstance(save_raw, dict):
            return True, "redis_unknown"
        aof_val = aof_raw.get("appendonly", aof_raw.get(b"appendonly", ""))
        save_val = save_raw.get("save", save_raw.get(b"save", ""))
        aof_str = (
            aof_val.decode() if isinstance(aof_val, bytes) else str(aof_val or "")
        ).strip().lower()
        save_str = (
            save_val.decode() if isinstance(save_val, bytes) else str(save_val or "")
        ).strip()
        if aof_str in {"", "no", "0", "false"} and not save_str:
            return False, "redis_ephemeral"
        return True, "redis_persistent"


class MemoryStore:
    """In-process, thread-safe KeyValueStore with lazy TTL expiry.

    The Zero-Config default. State lives in the process and resets on restart.
    """

    def __init__(self, *, now: "Callable[[], float] | None" = None) -> None:
        self._now = now or time.time
        self._lock = threading.Lock()
        self._str: dict[str, str] = {}
        self._fields: dict[str, dict[str, int]] = {}
        self._expiry: dict[str, float] = {}

    def _expired(self, key: str) -> bool:
        exp = self._expiry.get(key)
        return exp is not None and self._now() >= exp

    def _evict_if_expired(self, key: str) -> None:
        if self._expired(key):
            self._str.pop(key, None)
            self._fields.pop(key, None)
            self._expiry.pop(key, None)

    def get_str(self, key: str) -> str | None:
        with self._lock:
            self._evict_if_expired(key)
            return self._str.get(key)

    def set_str(self, key: str, value: str) -> None:
        with self._lock:
            self._str[key] = value
            self._expiry.pop(key, None)  # string configs do not expire

    def delete(self, key: str) -> None:
        with self._lock:
            self._str.pop(key, None)
            self._fields.pop(key, None)
            self._expiry.pop(key, None)

    def incr_fields(self, key: str, fields: dict[str, int], ttl_seconds: int) -> dict[str, int]:
        with self._lock:
            self._evict_if_expired(key)
            bucket = self._fields.setdefault(key, {})
            for field, amount in fields.items():
                bucket[field] = bucket.get(field, 0) + amount
            self._expiry[key] = self._now() + ttl_seconds
            return dict(bucket)

    def get_fields(self, key: str) -> dict[str, int]:
        with self._lock:
            self._evict_if_expired(key)
            return dict(self._fields.get(key, {}))

    def scan_prefix(self, prefix: str) -> list[str]:
        with self._lock:
            for key in list(self._expiry):
                self._evict_if_expired(key)
            seen = set(self._str) | set(self._fields)
            return [k for k in seen if k.startswith(prefix)]

    def check_persistence(self) -> tuple[bool, str]:
        """In-process memory never survives a restart."""
        return False, "in_memory"
