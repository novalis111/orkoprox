"""OVH model catalog: removed models with successors, and the cached live catalog.

OVH removes models without notice (they then answer `model_not_found`). Two
things catch that:

1. ``OVH_DEPRECATED_MODELS`` — every removed model gets a reasoned successor.
   The router redirects requests to it and says so in a response header (instead
   of a 404 or a silent swap).
2. ``OvhLiveCatalog`` — `GET {ovh_base_url}/models` with a short TTL cache, so
   that orkoprox's model list (`GET /v1/models`) shows only what OVH really
   serves. If OVH is unreachable the last good state applies, with its age; if
   there never was one the status is ``unverified`` — never an empty list that
   looks like "all fine".
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Final, Literal

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeprecatedModel:
    """A model removed at OVH together with a reasoned successor."""

    name: str
    successor: str
    since: str
    reason: str


# Successor choice (prices as of 2026-10-16):
# - gpt-oss-120b: 29/29 in the tier benchmark, no <think> leak, p50 3 s and at
#   $0.09/$0.47 per M cheaper than any Qwen3.x successor ($0.47/$3.19).
#   The Qwen3.x family is not evaluated for structured tasks, so it does not
#   replace alias targets without a manual comparison.
# - Mistral-Nemo-Instruct-2407: fastest model in the field (p50 1.0 s), 24/29,
#   classifies better than Mistral-7B (90% vs. 70%) at about the same price.
_DEPRECATED: Final[tuple[DeprecatedModel, ...]] = (
    DeprecatedModel(
        name="Qwen3-32B",
        successor="gpt-oss-120b",
        since="2026-10-16",
        reason="bei OVH entfernt; Reasoner mit 30 % <think>-Leak im Benchmark",
    ),
    DeprecatedModel(
        name="Llama-3.1-8B-Instruct",
        successor="Mistral-Small-3.2-24B-Instruct-2506",
        since="2026-07-17",
        reason="bei OVH entfernt (model_not_found); kleines Tier",
    ),
    DeprecatedModel(
        name="Mistral-7B-Instruct-v0.3",
        successor="Mistral-Small-3.2-24B-Instruct-2506",
        since="2026-10-16",
        reason="bei OVH entfernt; Nemo ist 6x schneller und klassifiziert besser",
    ),
    DeprecatedModel(
        name="Mistral-Nemo-Instruct-2407",
        successor="Mistral-Small-3.2-24B-Instruct-2506",
        since="2026-12-14",
        reason="bei OVH entfernt (Live-Katalog 14.12., Alias low lieferte HTTP 502); Neuzugaenge nicht evaluiert",
    ),
    DeprecatedModel(
        name="Qwen3-Coder-30B-A3B-Instruct",
        successor="gpt-oss-120b",
        since="2026-10-16",
        reason="bei OVH entfernt; kein Coder-Modell mehr im Angebot",
    ),
)

# Key: lowercase model name without provider prefix.
OVH_DEPRECATED_MODELS: Final[dict[str, DeprecatedModel]] = {
    entry.name.lower(): entry for entry in _DEPRECATED
}


def find_deprecated_model(model: str | None) -> DeprecatedModel | None:
    """Return the removal entry for `model` (case-insensitive, `ovh/` prefix ignored)."""
    if not model:
        return None
    normalized = model.strip()
    if "/" in normalized:
        prefix, rest = normalized.split("/", 1)
        if prefix.lower() in {"ovh", "ovh_ai_endpoints"}:
            normalized = rest
    return OVH_DEPRECATED_MODELS.get(normalized.lower())


@dataclass(frozen=True)
class AnnouncedEol:
    """End of life announced by OVH WITHOUT a successor on offer.

    Unlike ``DeprecatedModel`` (model already gone, successor exists) the router
    does NOT redirect here: there is nowhere to redirect to. The entry only makes
    the end visible (Sunset header, honest error, drift check) so that it does not
    become a silent 502 on the date.
    """

    name: str
    eol: date
    source: str
    note: str


# Replacement for the image end of life: backend chain in
# app/providers/image_backends.py (IMAGE_BACKEND_CHAIN). This entry only makes the
# OVH end visible; the router still does not redirect. As of 2026-11-27 the live
# catalog has no image model besides SDXL and no successor is announced. Once OVH
# offers one the drift check reports it as new; then switch alias ``image`` and
# move this entry to ``_DEPRECATED`` (with successor).
_ANNOUNCED_EOL: Final[tuple[AnnouncedEol, ...]] = (
    AnnouncedEol(
        name="stable-diffusion-xl-base-v10",
        eol=date(2027, 2, 10),
        source="OVH announcement of 2026-11-10",
        note="kein Bild-Nachfolger im OVH-Live-Katalog (gemessen 2026-11-27)",
    ),
)

OVH_ANNOUNCED_EOL: Final[dict[str, AnnouncedEol]] = {e.name.lower(): e for e in _ANNOUNCED_EOL}


def _normalize_ovh_name(model: str | None) -> str:
    normalized = (model or "").strip()
    if "/" in normalized:
        prefix, rest = normalized.split("/", 1)
        if prefix.lower() in {"ovh", "ovh_ai_endpoints"}:
            normalized = rest
    return normalized.lower()


def find_announced_eol(model: str | None) -> AnnouncedEol | None:
    """Return the end-of-life announcement for `model` (case-insensitive, `ovh/` prefix ignored)."""
    return OVH_ANNOUNCED_EOL.get(_normalize_ovh_name(model))


def eol_reached(entry: AnnouncedEol, on: date | None = None) -> bool:
    """True from the end-of-life day on (inclusive). Default reference date: today, UTC."""
    return (on or datetime.now(timezone.utc).date()) >= entry.eol


CatalogStatus = Literal["live", "stale", "unverified"]


@dataclass(frozen=True)
class CatalogSnapshot:
    """State of the OVH catalog.

    - ``live``: freshly read from OVH (within the TTL).
    - ``stale``: OVH currently unreachable, the last good state applies
      (``age_seconds`` says how old) — ``error`` names the reason.
    - ``unverified``: there never was a good state (or fetching is off) —
      ``model_ids`` is empty and does NOT mean "no models".
    """

    status: CatalogStatus
    model_ids: frozenset[str]
    fetched_at: float | None
    age_seconds: float | None
    error: str | None

    @property
    def verified(self) -> bool:
        return self.status != "unverified"

    def has(self, model: str) -> bool:
        """True if `model` is in the catalog. Only meaningful when ``verified``."""
        return model in self.model_ids

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "source": "ovh_live" if self.verified else "static",
            "models": len(self.model_ids),
            "fetched_at": (
                None
                if self.fetched_at is None
                else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.fetched_at))
            ),
            "age_seconds": None if self.age_seconds is None else round(self.age_seconds, 1),
            "error": self.error,
        }


def _unverified(error: str) -> CatalogSnapshot:
    return CatalogSnapshot("unverified", frozenset(), None, None, error)


class OvhLiveCatalog:
    """Cached fetch of ``GET {base_url}/models`` (OVH, OpenAI compatible)."""

    # After a failure do not knock again on every request.
    _RETRY_AFTER_FAILURE_S: Final[float] = 15.0

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        *,
        enabled: bool = True,
        ttl_seconds: float = 300.0,
        timeout_seconds: float = 4.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/models"
        self._api_key = api_key
        self._enabled = enabled and bool(base_url.strip())
        self._ttl = max(0.0, float(ttl_seconds))
        self._timeout = float(timeout_seconds)
        self._transport = transport
        self._lock = asyncio.Lock()
        self._ids: frozenset[str] = frozenset()
        self._fetched_at: float | None = None
        self._failed_at: float | None = None
        self._last_error: str | None = None

    def _snapshot(self, now: float) -> CatalogSnapshot:
        if self._fetched_at is None:
            return _unverified(self._last_error or "noch kein erfolgreicher Abruf")
        age = max(0.0, now - self._fetched_at)
        if self._last_error is None and age <= self._ttl:
            return CatalogSnapshot("live", self._ids, self._fetched_at, age, None)
        return CatalogSnapshot(
            "stale", self._ids, self._fetched_at, age, self._last_error or "TTL abgelaufen"
        )

    def peek(self) -> CatalogSnapshot:
        """Last known state WITHOUT a network call (for the synchronous routing path)."""
        if not self._enabled:
            return _unverified("Live-Katalog abgeschaltet (OVH_CATALOG_LIVE_ENABLED=false)")
        return self._snapshot(time.time())

    def _fresh(self, now: float) -> bool:
        """The last fetch succeeded and is within the TTL."""
        return (
            self._fetched_at is not None
            and self._last_error is None
            and now - self._fetched_at <= self._ttl
        )

    async def snapshot(self, *, force: bool = False) -> CatalogSnapshot:
        if not self._enabled:
            return _unverified("Live-Katalog abgeschaltet (OVH_CATALOG_LIVE_ENABLED=false)")
        now = time.time()
        if not force and self._fresh(now):
            return self._snapshot(now)
        async with self._lock:
            now = time.time()
            if not force:
                if self._fresh(now):
                    return self._snapshot(now)
                if (
                    self._failed_at is not None
                    and now - self._failed_at < self._RETRY_AFTER_FAILURE_S
                ):
                    return self._snapshot(now)
            await self._refresh()
            return self._snapshot(time.time())

    async def _refresh(self) -> None:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.get(self._url, headers=headers)
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("data") if isinstance(payload, dict) else None
            ids = frozenset(
                str(row["id"]).strip()
                for row in (rows or [])
                if isinstance(row, dict) and str(row.get("id") or "").strip()
            )
            if not ids:
                # An empty answer is an error, not "OVH has nothing".
                raise ValueError("OVH /models lieferte keine Modell-IDs")
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            self._failed_at = time.time()
            self._last_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("OVH-Live-Katalog nicht abrufbar: %s", self._last_error)
            return
        self._ids = ids
        self._fetched_at = time.time()
        self._failed_at = None
        self._last_error = None


__all__ = [
    "OVH_ANNOUNCED_EOL",
    "OVH_DEPRECATED_MODELS",
    "AnnouncedEol",
    "CatalogSnapshot",
    "CatalogStatus",
    "DeprecatedModel",
    "OvhLiveCatalog",
    "eol_reached",
    "find_announced_eol",
    "find_deprecated_model",
]
