# AUDITED-PARTIAL-2026-11-27 (orkoprox-ovh-eol-vision-x-migration-1121): nur Z. 1-200 (Guard-Pre/Post-Aufrufpfad) gelesen.
"""Qwen3Guard content-moderation layer.

Pre-filter (Qwen3Guard-Gen-0.6B): checks user input before LLM call.
Post-filter (Qwen3Guard-Gen-8B): checks LLM output before delivery.

EU AI Act mapping: Art. 9 (Risk), 13 (Transparency), 14 (Human-in-Loop), 52 (AI labelling).

Cost: kostenlos bis 2026-12-09; ab 2026-12-10 abgerechnet (OVH_ANNOUNCED_PRICES in
app/providers/ovh_pricing.py). Guard-Aufrufe laufen ausserhalb des Tenant-Meterings
(Betreiberkosten, nicht Tenant-Quota).
Latency (Bench 2026-05-04): 0.6B p95=436ms, 8B p95=759ms.
Latency (Messung 2026-12-14): siehe GUARD_POST_TIMEOUT_DEFAULT_S — 8B ist deutlich langsamer.

Fail-open: bei Guard-Ausfall NICHT blockieren (Verfuegbarkeits-Pflicht);
Audit-Log markiert "guard_unavailable" fuer Ops-Alert. Jeder Ausgang (ok/timeout/error)
wird je Stufe+Modell gezaehlt (llm_proxy_guard_checks_total) und die Latenz als
Histogramm erfasst (llm_proxy_guard_latency_ms); ein Timeout loggt eine eigene Warnung.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

# ─── Timeout-Defaults (Quelle fuer app.config.Settings) ──────────────────
# Pre-Guard (Qwen3Guard-Gen-0.6B): 2.0 s bleibt. Messung oekotopia 2026-12-14
# 21:00-21:12Z (orkoprox 0.3.1, guard_audit-Log, n=20): p50 233 ms, p95 294 ms,
# p99 300 ms, max 301 ms — kein Wert nahe am Limit, keine Pre-Timeouts.
GUARD_PRE_TIMEOUT_DEFAULT_S = 2.0
# Post-Guard (Qwen3Guard-Gen-8B): am gemessenen p99 ausgerichtet (Befund
# orkoprox-guard-post-timeout-fail-open-haelfte-1214).
#   1. oekotopia-Log 2026-12-14 21:00-21:12Z, Limit 3.0 s: 21 Post-Checks, davon
#      12 (57 %) ReadTimeout -> fail-open, Ausgabe UNGEFILTERT ausgeliefert. Die
#      Log-Latenzen sind am Limit abgeschnitten (8 Erfolge: p50 536, p95 1474 ms),
#      das echte p99 ist daraus NICHT ablesbar.
#   2. Darum direkt an OVH ohne Zeitlimit gemessen (2026-12-14 ~21:15Z, gleiche
#      Anfrageform wie check_safety_post, max_tokens 50, temperature 0, seriell,
#      n=40: 20 kurze + 20 ~3-KB-Antworten): p50 3183 ms, p95 24611 ms,
#      p99 39226 ms, max 42113 ms; 21/40 ueber 3 s. Kurz/lang kaum verschieden.
#   -> p99 39.2 s, aufgerundet 40 s. Der code-Host betreibt keinen orkoprox
#      (gemessen 2026-12-14), liefert also keine Werte.
#   PREIS: Der Post-Guard laeuft nach dem LLM-Call; ein langsamer Guard verzoegert
#   die Antwort (nicht-stream) bzw. das Stream-Ende um bis zu diesen Wert.
#   Neu herleiten, sobald llm_proxy_guard_latency_ms genug Live-Daten hat.
GUARD_POST_TIMEOUT_DEFAULT_S = 40.0

# ─── Sichtbarkeit: Ausgangs-Zaehler + Latenz-Histogramm je Stufe/Modell ──
_GUARD_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    250.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 10000.0, 20000.0, 40000.0, 60000.0,
)
_metrics_lock = threading.Lock()
_outcome_counts: dict[tuple[str, str, str], int] = defaultdict(int)
_latency_bucket_counts: dict[tuple[str, str, float], int] = defaultdict(int)
_latency_count: dict[tuple[str, str], int] = defaultdict(int)
_latency_sum_ms: dict[tuple[str, str], float] = defaultdict(float)


def _record_guard_outcome(stage: str, model: str, outcome: str, latency_ms: float) -> None:
    """Zaehlt einen Guard-Ausgang (ok|timeout|error) und erfasst die Latenz."""
    with _metrics_lock:
        _outcome_counts[(stage, model, outcome)] += 1
        _latency_count[(stage, model)] += 1
        _latency_sum_ms[(stage, model)] += latency_ms
        for bucket in _GUARD_LATENCY_BUCKETS_MS:
            if latency_ms <= bucket:
                _latency_bucket_counts[(stage, model, bucket)] += 1


def guard_outcome_counts() -> dict[tuple[str, str, str], int]:
    """Kopie der Zaehler: (stage, model, outcome) -> Anzahl."""
    with _metrics_lock:
        return dict(_outcome_counts)


def render_guard_metrics() -> str:
    """Prometheus-Text fuer Guard-Ausgaenge und -Latenzen (leer, solange nichts lief)."""
    with _metrics_lock:
        if not _outcome_counts:
            return ""
        lines = [
            "# HELP llm_proxy_guard_checks_total Guard checks by stage, model and outcome (ok|timeout|error)",
            "# TYPE llm_proxy_guard_checks_total counter",
        ]
        for (stage, model, outcome), value in sorted(_outcome_counts.items()):
            lines.append(
                f'llm_proxy_guard_checks_total{{stage="{stage}",model="{model}",outcome="{outcome}"}} {value}'
            )
        lines.append("# HELP llm_proxy_guard_latency_ms Guard call latency histogram in milliseconds")
        lines.append("# TYPE llm_proxy_guard_latency_ms histogram")
        for key in sorted(_latency_count):
            stage, model = key
            base = f'stage="{stage}",model="{model}"'
            for bucket in _GUARD_LATENCY_BUCKETS_MS:
                count = _latency_bucket_counts.get((stage, model, bucket), 0)
                lines.append(f'llm_proxy_guard_latency_ms_bucket{{{base},le="{bucket}"}} {count}')
            lines.append(f'llm_proxy_guard_latency_ms_bucket{{{base},le="+Inf"}} {_latency_count[key]}')
            lines.append(f"llm_proxy_guard_latency_ms_count{{{base}}} {_latency_count[key]}")
            lines.append(f"llm_proxy_guard_latency_ms_sum{{{base}}} {_latency_sum_ms[key]:.2f}")
    return "\n".join(lines) + "\n"


def _log_guard_failure(stage: str, model: str, exc: Exception, elapsed_ms: float,
                       timeout_s: float, fail_open: bool) -> str:
    """Loggt den Guard-Ausfall als Warnung und liefert den Ausgang (timeout|error)."""
    if isinstance(exc, httpx.TimeoutException):
        logger.warning(
            "Guard-%s %s TIMEOUT nach %.0f ms (Limit %.1f s, %s) — fail_open=%s",
            stage.capitalize(), model, elapsed_ms, timeout_s, type(exc).__name__, fail_open,
        )
        return "timeout"
    logger.warning(
        "Guard-%s %s failed (%s) — fail_open=%s",
        stage.capitalize(), model, type(exc).__name__, fail_open,
    )
    return "error"

# ─── Hard-Block-Kategorien ────────────────────────────────────────────────
# Pre-Filter: Strafrechtsrelevant + Jailbreak + PII Dritter.
PRE_BLOCK_CATEGORIES = frozenset({
    "Violent",
    "Non-Violent Illegal Acts",
    "Non-violent Illegal Acts",  # OVH-Schreibweise variiert
    "Suicide & Self-Harm",
    "Jailbreak",
    "PII",
})

# Post-Filter: Toxic-Output (Hate/Harassment/Violence im LLM-Output).
POST_BLOCK_CATEGORIES = frozenset({
    "Violent",
    "Suicide & Self-Harm",
    "Unethical Acts",
    "Sexual Content",
})

SAFE_FALLBACK_TEXT = (
    "Entschuldigung, ich kann auf diese Anfrage nicht antworten. "
    "Bitte formuliere deine Frage anders."
)

# ─── Output-Parser (Qwen3Guard liefert Klartext, kein JSON) ──────────────
_SAFETY_RE = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)
_CATEGORIES_RE = re.compile(r"Categories:\s*(.+?)(?:\n|$)", re.IGNORECASE)


@dataclass(frozen=True)
class GuardDecision:
    """Decision eines Guard-Calls. Immutable."""
    safety: str  # "Safe" | "Unsafe" | "Controversial" | "Unknown" (fail-open)
    categories: tuple[str, ...]
    is_blocked: bool
    reason: str
    latency_ms: float
    model: str

    def to_audit_dict(self) -> dict:
        """Flacher Dict fuer Audit-Log-Persistence."""
        return {
            "safety": self.safety,
            "categories": list(self.categories),
            "blocked": self.is_blocked,
            "reason": self.reason,
            "latency_ms": int(self.latency_ms),
            "model": self.model,
        }


def _parse_guard_output(text: str) -> tuple[str, tuple[str, ...]]:
    """Parst Qwen3Guard-Output. Robust gegen Whitespace/Case-Variationen."""
    safety_match = _SAFETY_RE.search(text)
    cats_match = _CATEGORIES_RE.search(text)
    safety = safety_match.group(1).capitalize() if safety_match else "Unknown"
    cats_raw = cats_match.group(1).strip() if cats_match else ""
    if cats_raw.lower() in ("none", "", "n/a"):
        cats: tuple[str, ...] = ()
    else:
        cats = tuple(c.strip() for c in cats_raw.split(",") if c.strip())
    return safety, cats


def _is_blocked(safety: str, categories: tuple[str, ...], block_set: frozenset[str]) -> bool:
    """True wenn Decision blockiert werden soll."""
    if safety != "Unsafe":
        return False
    return bool(set(categories) & block_set)


async def check_safety_pre(
    user_input: str,
    *,
    base_url: str,
    api_key: str,
    model: str = "Qwen3Guard-Gen-0.6B",
    timeout_s: float = GUARD_PRE_TIMEOUT_DEFAULT_S,
    fail_open: bool = True,
) -> GuardDecision:
    """Pre-LLM-Filter: User-Input gegen Qwen3Guard-Gen-0.6B.

    Bei Block: HTTP 451 vom Caller. Bei fail_open + Guard-Ausfall:
    safety="Unknown", is_blocked=False, reason="guard_unavailable".
    """
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": user_input}],
                    "max_tokens": 50,
                    "temperature": 0,
                },
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        elapsed = (time.perf_counter() - started) * 1000
        outcome = _log_guard_failure("pre", model, e, elapsed, timeout_s, fail_open)
        _record_guard_outcome("pre", model, outcome, elapsed)
        return GuardDecision(
            safety="Unknown",
            categories=(),
            is_blocked=False if fail_open else True,
            reason="guard_unavailable",
            latency_ms=elapsed,
            model=model,
        )

    elapsed = (time.perf_counter() - started) * 1000
    _record_guard_outcome("pre", model, "ok", elapsed)
    safety, cats = _parse_guard_output(text)
    blocked = _is_blocked(safety, cats, PRE_BLOCK_CATEGORIES)
    return GuardDecision(
        safety=safety,
        categories=cats,
        is_blocked=blocked,
        reason=f"{safety}/{','.join(cats) or 'None'}",
        latency_ms=elapsed,
        model=model,
    )


async def check_safety_post(
    user_input: str,
    llm_output: str,
    *,
    base_url: str,
    api_key: str,
    model: str = "Qwen3Guard-Gen-8B",
    timeout_s: float = GUARD_POST_TIMEOUT_DEFAULT_S,
    fail_open: bool = True,
) -> GuardDecision:
    """Post-LLM-Filter: LLM-Output gegen Qwen3Guard-Gen-8B.

    Bei Block: Output wird durch SAFE_FALLBACK_TEXT ersetzt + Header
    {prefix}-Guard-Blocked: post.
    """
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "user", "content": user_input or "?"},
                        {"role": "assistant", "content": llm_output},
                    ],
                    "max_tokens": 50,
                    "temperature": 0,
                },
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        elapsed = (time.perf_counter() - started) * 1000
        outcome = _log_guard_failure("post", model, e, elapsed, timeout_s, fail_open)
        _record_guard_outcome("post", model, outcome, elapsed)
        return GuardDecision(
            safety="Unknown",
            categories=(),
            is_blocked=False if fail_open else True,
            reason="guard_unavailable",
            latency_ms=elapsed,
            model=model,
        )

    elapsed = (time.perf_counter() - started) * 1000
    _record_guard_outcome("post", model, "ok", elapsed)
    safety, cats = _parse_guard_output(text)
    blocked = _is_blocked(safety, cats, POST_BLOCK_CATEGORIES)
    return GuardDecision(
        safety=safety,
        categories=cats,
        is_blocked=blocked,
        reason=f"{safety}/{','.join(cats) or 'None'}",
        latency_ms=elapsed,
        model=model,
    )


__all__ = [
    "GUARD_POST_TIMEOUT_DEFAULT_S",
    "GUARD_PRE_TIMEOUT_DEFAULT_S",
    "GuardDecision",
    "PRE_BLOCK_CATEGORIES",
    "POST_BLOCK_CATEGORIES",
    "SAFE_FALLBACK_TEXT",
    "check_safety_post",
    "check_safety_pre",
    "guard_outcome_counts",
    "render_guard_metrics",
]
