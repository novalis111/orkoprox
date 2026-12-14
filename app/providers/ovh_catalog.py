# AUDITED-2026-11-27 (orkoprox-befund-buendel-1127): Tiefen-Audit, Datei vollstaendig gelesen.
"""OVH-Modellkatalog: Abgaenge mit Nachfolger und der gecachte Live-Katalog.

OVH nimmt Modelle ohne Vorwarnung aus dem Angebot (Live-Messung 2026-10-16:
Qwen3-32B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 und
Qwen3-Coder-30B-A3B-Instruct liefern `model_not_found`, obwohl orkoprox sie
noch listete). Zwei Dinge fangen das ab:

1. ``OVH_DEPRECATED_MODELS`` — jedes bei OVH entfernte Modell bekommt einen
   begruendeten Nachfolger. Der Router leitet Anfragen auf den Nachfolger um
   und meldet das im Antwort-Header (statt 404 oder stiller Umleitung).
2. ``OvhLiveCatalog`` — `GET {ovh_base_url}/models` mit kurzem TTL-Cache. Die
   Modellliste von orkoprox (`GET /v1/models`) zeigt damit nur, was OVH
   wirklich liefert. Ist OVH nicht erreichbar, gilt der letzte gute Stand mit
   Alter; gab es nie einen, ist der Status ``unverified`` — niemals eine leere
   Liste, die wie „alles in Ordnung" aussieht (G-TOOL-HONESTY).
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
    """Ein bei OVH entferntes Modell samt begruendetem Nachfolger."""

    name: str
    successor: str
    since: str
    reason: str


# Nachfolger-Wahl (Benchmarks: orko docs/reference/LLM_BENCHMARK_RESULTS.md,
# Cheatsheet OVH_MODEL_CHEATSHEET.md; Preise live 2026-10-16):
# - gpt-oss-120b: 29/29 im Tier-Benchmark, kein <think>-Leak, p50 3 s und mit
#   $0.09/$0.47 je M billiger als jeder Qwen3.x-Nachfolger ($0.47/$3.19).
#   Die Qwen3.x-Familie ist fuer strukturierte Aufgaben nicht evaluiert (Leak-
#   Pathologie), deshalb ersetzt sie keine Alias-Ziele ohne Handvergleich.
# - Mistral-Nemo-Instruct-2407: schnellstes Modell im Feld (p50 1,0 s), 24/29,
#   klassifiziert besser als Mistral-7B (90 % vs. 70 %) bei fast gleichem Preis.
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

# Schluessel: kleingeschriebener Modellname ohne Provider-Praefix.
OVH_DEPRECATED_MODELS: Final[dict[str, DeprecatedModel]] = {
    entry.name.lower(): entry for entry in _DEPRECATED
}


def find_deprecated_model(model: str | None) -> DeprecatedModel | None:
    """Liefert den Abgangs-Eintrag zu `model` (case-insensitiv, `ovh/`-Praefix egal)."""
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
    """Von OVH angekuendigtes Laufzeitende OHNE Nachfolger im Angebot.

    Anders als ``DeprecatedModel`` (Modell ist schon weg, Nachfolger steht) leitet der
    Router hier NICHT um: es gibt nichts, wohin man umleiten koennte. Der Eintrag
    macht das Ende nur sichtbar (Sunset-Header, ehrliche Fehlerantwort, Drift-Wache),
    damit es kein stiller 502 am Stichtag wird.
    """

    name: str
    eol: date
    source: str
    note: str


# Ersatz fuer das Bild-EOL: Backend-Kette in app/providers/image_backends.py (IMAGE_BACKEND_CHAIN);
# dieser Eintrag macht nur das OVH-Ende sichtbar, der Router leitet weiterhin nicht um.
# Stand 2026-11-27: Live-Katalog hat KEIN Bildmodell ausser SDXL; ein Nachfolger
# (z. B. FLUX/SD3) ist nicht angekuendigt. Sobald OVH eines liefert, meldet die
# Drift-Wache es als Neuzugang — dann Alias ``image`` umstellen und den Eintrag
# nach ``_DEPRECATED`` (mit Nachfolger) ueberfuehren.
_ANNOUNCED_EOL: Final[tuple[AnnouncedEol, ...]] = (
    AnnouncedEol(
        name="stable-diffusion-xl-base-v10",
        eol=date(2027, 2, 10),
        source="OVH-Ankuendigung (Mail vom 10.11.2026), Welle orkoprox-ovh-eol-vision-x-migration-1121",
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
    """Liefert die EOL-Ankuendigung zu `model` (case-insensitiv, `ovh/`-Praefix egal)."""
    return OVH_ANNOUNCED_EOL.get(_normalize_ovh_name(model))


def eol_reached(entry: AnnouncedEol, on: date | None = None) -> bool:
    """True ab dem EOL-Tag (inklusive). Default-Stichtag: heute, UTC."""
    return (on or datetime.now(timezone.utc).date()) >= entry.eol


CatalogStatus = Literal["live", "stale", "unverified"]


@dataclass(frozen=True)
class CatalogSnapshot:
    """Stand des OVH-Katalogs.

    - ``live``: frisch (innerhalb des TTL) von OVH gelesen.
    - ``stale``: OVH aktuell nicht erreichbar, es gilt der letzte gute Stand
      (``age_seconds`` sagt wie alt) — ``error`` nennt den Grund.
    - ``unverified``: es gab nie einen guten Stand (oder der Abruf ist
      abgeschaltet) — ``model_ids`` ist leer und bedeutet NICHT „keine Modelle".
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
        """True, wenn `model` im Katalog steht. Nur sinnvoll bei ``verified``."""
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
    """Gecachter Abruf von ``GET {base_url}/models`` (OVH, OpenAI-kompatibel)."""

    # Nach einem Fehlschlag nicht bei jedem Request neu anklopfen.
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
        """Letzter bekannter Stand OHNE Netzabruf (fuer den synchronen Routing-Pfad)."""
        if not self._enabled:
            return _unverified("Live-Katalog abgeschaltet (OVH_CATALOG_LIVE_ENABLED=false)")
        return self._snapshot(time.time())

    def _fresh(self, now: float) -> bool:
        """Letzter Abruf war erfolgreich und liegt innerhalb des TTL."""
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
                # Eine leere Antwort ist ein Fehler, kein „OVH hat nichts".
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
