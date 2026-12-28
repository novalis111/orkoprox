"""Health probing for all backends.

- Parallel probes with a short timeout (1-2 s per backend).
- Cached in Redis (10 s TTL) to avoid check storms from many polling clients.
- Status per backend: ok / degraded / unavailable / disabled.
- Overall status: ok (all required backends ok) / degraded (a fallback is broken)
  / critical (everything is broken).

This endpoint is the single source of truth for clients: ping /v1/healthz
instead of /v1/chat/completions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Cache-Key
_CACHE_KEY = "llm_proxy:healthz:status"
_CACHE_TTL_SECONDS = 10


@dataclass(frozen=True)
class BackendProbe:
    name: str
    url: str
    method: str = "GET"
    headers: dict[str, str] | None = None
    timeout_s: float = 2.0
    critical: bool = False  # True: a failure makes the overall status critical
    disabled: bool = False
    disabled_reason: str = ""


def _build_probes(settings: Any) -> list[BackendProbe]:
    """Build the probe list from settings. Only configured backends are probed."""
    probes: list[BackendProbe] = []
    if settings.ovh_api_key:
        probes.append(
            BackendProbe(
                name="ovh",
                url=f"{settings.ovh_base_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {settings.ovh_api_key}"},
                timeout_s=6.0,
                critical=True,
            )
        )
    else:
        probes.append(
            BackendProbe(
                name="ovh",
                url="",
                disabled=True,
                disabled_reason="OVH_API_KEY nicht gesetzt",
            )
        )
    return probes


async def _probe_one(client: httpx.AsyncClient, probe: BackendProbe) -> dict[str, Any]:
    """Single probe. Always returns a result, never raises."""
    if probe.disabled:
        return {
            "name": probe.name,
            "status": "disabled",
            "detail": probe.disabled_reason,
        }
    start = time.monotonic()
    try:
        resp = await client.request(
            probe.method,
            probe.url,
            headers=probe.headers or {},
            timeout=probe.timeout_s,
        )
        latency_ms = round((time.monotonic() - start) * 1000)
        # Accept any 2xx/4xx (wrong auth still means the upstream is reachable).
        # 401 means an invalid key -> marked separately.
        if resp.status_code == 401:
            return {
                "name": probe.name,
                "status": "error",
                "detail": "API-Key ungueltig (HTTP 401)",
                "latency_ms": latency_ms,
            }
        if 200 <= resp.status_code < 500:
            return {
                "name": probe.name,
                "status": "ok",
                "http_status": resp.status_code,
                "latency_ms": latency_ms,
            }
        return {
            "name": probe.name,
            "status": "degraded",
            "detail": f"HTTP {resp.status_code}",
            "latency_ms": latency_ms,
        }
    except httpx.TimeoutException:
        return {
            "name": probe.name,
            "status": "unavailable",
            "detail": f"Timeout nach {probe.timeout_s}s",
            "latency_ms": round((time.monotonic() - start) * 1000),
        }
    except httpx.RequestError as exc:
        return {
            "name": probe.name,
            "status": "unavailable",
            "detail": f"Request-Fehler: {type(exc).__name__}",
            "latency_ms": round((time.monotonic() - start) * 1000),
        }
    except Exception as exc:  # defensive: never kill the endpoint
        logger.exception("Unerwarteter Fehler in Backend-Probe %s", probe.name)
        return {
            "name": probe.name,
            "status": "unavailable",
            "detail": f"Interner Fehler: {type(exc).__name__}",
            "latency_ms": round((time.monotonic() - start) * 1000),
        }


def _compute_overall(backends: list[dict[str, Any]]) -> str:
    """Derive the overall status from the individual checks.

    ok: all critical checks are ok, otherwise at least one non-critical is ok
    degraded: at least one critical is degraded/unavailable while another critical
              is ok, OR a non-critical is degraded
    critical: all critical checks fail -> the proxy cannot serve
    """
    critical_statuses = [b for b in backends if b.get("_critical")]
    critical_ok = [b for b in critical_statuses if b["status"] == "ok"]

    if not critical_statuses:
        # No critical backend configured -> ok if at least one non-critical is ok.
        if any(b["status"] == "ok" for b in backends):
            return "ok"
        return "degraded"

    if not critical_ok:
        return "critical"
    if len(critical_ok) < len(critical_statuses):
        return "degraded"
    # Alle critical ok. Non-critical pruefen:
    non_critical = [b for b in backends if not b.get("_critical") and b["status"] not in ("ok", "disabled")]
    if non_critical:
        return "degraded"
    return "ok"


async def probe_all_backends(settings: Any) -> dict[str, Any]:
    """Probiere alle Backends parallel. Kein Cache."""
    probes = _build_probes(settings)
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(
            *[_probe_one(client, p) for p in probes],
            return_exceptions=False,
        )
    # Mark critical entries for the overall status
    for probe, result in zip(probes, results, strict=True):
        result["_critical"] = probe.critical
    overall = _compute_overall(list(results))
    # _critical is internal, do not expose it
    public_backends = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    return {
        "status": overall,
        "backends": public_backends,
        "cache": "miss",
    }


async def get_healthz(settings: Any, redis_client: Any | None = None) -> dict[str, Any]:
    """Cached variant: returns health from the cache or probes again."""
    if redis_client is not None:
        try:
            cached = await redis_client.get(_CACHE_KEY)
            if cached:
                data = json.loads(cached) if isinstance(cached, (str, bytes)) else cached
                if isinstance(data, dict):
                    data["cache"] = "hit"
                    return data
        except Exception as exc:
            # A cache error must not kill healthz
            logger.warning("Healthz-Cache-Read fehlgeschlagen: %s", exc)

    result = await probe_all_backends(settings)

    if redis_client is not None:
        try:
            await redis_client.setex(_CACHE_KEY, _CACHE_TTL_SECONDS, json.dumps(result))
        except Exception as exc:
            logger.warning("Healthz-Cache-Write fehlgeschlagen: %s", exc)

    return result
