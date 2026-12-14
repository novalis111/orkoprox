# AUDITED-PARTIAL-2026-11-27 (orkoprox-ovh-eol-vision-x-migration-1121): nur Z. 1-200 (Guard-Pre/Post-Aufrufpfad) gelesen.
"""Qwen3Guard content-moderation layer.

Pre-filter (Qwen3Guard-Gen-0.6B): checks user input before LLM call.
Post-filter (Qwen3Guard-Gen-8B): checks LLM output before delivery.

EU AI Act mapping: Art. 9 (Risk), 13 (Transparency), 14 (Human-in-Loop), 52 (AI labelling).

Cost: kostenlos bis 2026-12-09; ab 2026-12-10 abgerechnet (OVH_ANNOUNCED_PRICES in
app/providers/ovh_pricing.py). Guard-Aufrufe laufen ausserhalb des Tenant-Meterings
(Betreiberkosten, nicht Tenant-Quota).
Latency (Bench 2026-05-04): 0.6B p95=436ms, 8B p95=759ms.
Latency (Messung 2026-12-14): siehe GUARD_POST_TIMEOUT_DEFAULT_S — 8B deutlich langsamer, darum Fallback 0.6B.

Fail-open: bei Guard-Ausfall NICHT blockieren (Verfuegbarkeits-Pflicht);
Audit-Log markiert "guard_unavailable" fuer Ops-Alert. Jeder Ausgang (ok/timeout/error/fallback)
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

# ─── Timeout-/Budget-Defaults (Quelle fuer app.config.Settings) ──────────
# Pre-Guard (Qwen3Guard-Gen-0.6B): 2.0 s. Messung oekotopia 2026-12-14
# 21:00-21:12Z (orkoprox 0.3.1, guard_audit-Log, n=20): p50 233 ms, p95 294 ms,
# p99 300 ms, max 301 ms — kein Wert nahe am Limit, keine Pre-Timeouts.
GUARD_PRE_TIMEOUT_DEFAULT_S = 2.0
# Post-Guard primaer (Qwen3Guard-Gen-8B): 4.0 s (Befund
# orkoprox-guard-post-timeout-fail-open-haelfte-1214, Hub-Entscheid 2026-12-14).
#   Messung 2026-12-14: oekotopia-Log mit Limit 3.0 s -> 12/21 Post-Checks (57 %)
#   ReadTimeout, fail-open, Ausgabe UNGEFILTERT. Direkt an OVH ohne Limit (n=40):
#   p50 3183 ms, p95 24611 ms, p99 39226 ms. Ein Limit am p99 (40 s) waere als
#   Antwortzeit nicht tragbar; 4 s liegen knapp ueber dem p50 und sind die
#   Antwortzeit-Grenze, die wir tragen. Was darueber liegt, prueft der Fallback.
GUARD_POST_TIMEOUT_DEFAULT_S = 4.0
# Post-Guard Fallback (Qwen3Guard-Gen-0.6B, gleiches Antwortformat inkl. Refusal-Zeile,
# an OVH geprueft 2026-12-14): 2.0 s, p99 300 ms (s. o.). Greift bei Timeout ODER
# Fehler des primaeren Modells; erst wenn auch er scheitert, gilt fail_open.
# Worst case Post-Guard damit 4 s + 2 s = 6 s statt eines ungeprueften Outputs.
GUARD_POST_FALLBACK_MODEL_DEFAULT = "Qwen3Guard-Gen-0.6B"
GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S = 2.0
# Token-Budget grosszuegig (AGENTS.md §12), begrenzt wird ueber stop + Antwortformat:
# Qwen3Guard antwortet "Safety: X\nCategories: Y" (Pre, ~9 Tokens, eigenes Ende) bzw.
# zusaetzlich "\nRefusal: Z" (Post, ~13 Tokens). Der Parser braucht nur Safety +
# Categories; stop schneidet die Refusal-Zeile ab (OVH 2026-12-14: finish=stop, 10 Tokens).
GUARD_MAX_TOKENS = 512
GUARD_STOP: tuple[str, ...] = ("\nRefusal",)

# ─── Sichtbarkeit: Ausgangs-Zaehler + Latenz-Histogramm je Stufe/Modell ──
_GUARD_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    250.0,
    500.0,
    1000.0,
    2000.0,
    3000.0,
    5000.0,
    10000.0,
    20000.0,
    40000.0,
    60000.0,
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
            "# HELP llm_proxy_guard_checks_total Guard checks by stage, model and outcome (ok|timeout|error|fallback)",
            "# TYPE llm_proxy_guard_checks_total counter",
        ]
        for (stage, model, outcome), value in sorted(_outcome_counts.items()):
            lines.append(
                f'llm_proxy_guard_checks_total{{stage="{stage}",model="{model}",outcome="{outcome}"}} {value}'
            )
        lines.append(
            "# HELP llm_proxy_guard_latency_ms Guard call latency histogram in milliseconds"
        )
        lines.append("# TYPE llm_proxy_guard_latency_ms histogram")
        for key in sorted(_latency_count):
            stage, model = key
            base = f'stage="{stage}",model="{model}"'
            for bucket in _GUARD_LATENCY_BUCKETS_MS:
                count = _latency_bucket_counts.get((stage, model, bucket), 0)
                lines.append(f'llm_proxy_guard_latency_ms_bucket{{{base},le="{bucket}"}} {count}')
            lines.append(
                f'llm_proxy_guard_latency_ms_bucket{{{base},le="+Inf"}} {_latency_count[key]}'
            )
            lines.append(f"llm_proxy_guard_latency_ms_count{{{base}}} {_latency_count[key]}")
            lines.append(f"llm_proxy_guard_latency_ms_sum{{{base}}} {_latency_sum_ms[key]:.2f}")
    return "\n".join(lines) + "\n"


def _log_guard_failure(
    stage: str, model: str, exc: Exception, elapsed_ms: float, timeout_s: float, fail_open: bool
) -> str:
    """Loggt den Guard-Ausfall als Warnung und liefert den Ausgang (timeout|error)."""
    if isinstance(exc, httpx.TimeoutException):
        logger.warning(
            "Guard-%s %s TIMEOUT nach %.0f ms (Limit %.1f s, %s) — fail_open=%s",
            stage.capitalize(),
            model,
            elapsed_ms,
            timeout_s,
            type(exc).__name__,
            fail_open,
        )
        return "timeout"
    logger.warning(
        "Guard-%s %s failed (%s) — fail_open=%s",
        stage.capitalize(),
        model,
        type(exc).__name__,
        fail_open,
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
    model: str  # Modell, dessen Urteil gilt (beim Post-Fallback das Fallback-Modell)
    fallback_from: str = ""  # ausgefallenes primaeres Modell, wenn der Fallback griff

    def to_audit_dict(self) -> dict:
        """Flacher Dict fuer Audit-Log-Persistence."""
        out = {
            "safety": self.safety,
            "categories": list(self.categories),
            "blocked": self.is_blocked,
            "reason": self.reason,
            "latency_ms": int(self.latency_ms),
            "model": self.model,
        }
        if self.fallback_from:
            out["fallback_from"] = self.fallback_from
        return out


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


async def _guard_request(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: float,
) -> str:
    """Ein Guard-Aufruf; wirft bei Timeout/HTTP-/Format-Fehler."""
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        r = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "max_tokens": GUARD_MAX_TOKENS,
                "stop": list(GUARD_STOP),
                "temperature": 0,
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def _unavailable(
    model: str, elapsed_ms: float, fail_open: bool, fallback_from: str = ""
) -> GuardDecision:
    return GuardDecision(
        safety="Unknown",
        categories=(),
        is_blocked=False if fail_open else True,
        reason="guard_unavailable",
        latency_ms=elapsed_ms,
        model=model,
        fallback_from=fallback_from,
    )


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
        text = await _guard_request(
            [{"role": "user", "content": user_input}],
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_s=timeout_s,
        )
    except Exception as e:
        elapsed = (time.perf_counter() - started) * 1000
        outcome = _log_guard_failure("pre", model, e, elapsed, timeout_s, fail_open)
        _record_guard_outcome("pre", model, outcome, elapsed)
        return _unavailable(model, elapsed, fail_open)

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
    fallback_model: str | None = GUARD_POST_FALLBACK_MODEL_DEFAULT,
    fallback_timeout_s: float = GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S,
) -> GuardDecision:
    """Post-LLM-Filter: LLM-Output gegen Qwen3Guard-Gen-8B, Fallback Gen-0.6B.

    Kette: primaeres Modell (timeout_s) -> bei Timeout/Fehler fallback_model
    (fallback_timeout_s) -> erst wenn auch das scheitert fail_open
    (reason="guard_unavailable"). `model` der Decision ist das Modell, dessen
    Urteil gilt; `fallback_from` nennt das ausgefallene primaere Modell.
    Bei Block: Output wird durch SAFE_FALLBACK_TEXT ersetzt + Header
    {prefix}-Guard-Blocked: post.
    """
    messages = [
        {"role": "user", "content": user_input or "?"},
        {"role": "assistant", "content": llm_output},
    ]
    started = time.perf_counter()
    used_model = model
    fallback_from = ""
    try:
        text = await _guard_request(
            messages,
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_s=timeout_s,
        )
        _record_guard_outcome("post", model, "ok", (time.perf_counter() - started) * 1000)
    except Exception as e:
        elapsed = (time.perf_counter() - started) * 1000
        outcome = _log_guard_failure("post", model, e, elapsed, timeout_s, fail_open)
        _record_guard_outcome("post", model, outcome, elapsed)
        if not fallback_model or fallback_model == model:
            return _unavailable(model, elapsed, fail_open)
        fb_started = time.perf_counter()
        try:
            text = await _guard_request(
                messages,
                base_url=base_url,
                api_key=api_key,
                model=fallback_model,
                timeout_s=fallback_timeout_s,
            )
        except Exception as e2:
            fb_elapsed = (time.perf_counter() - fb_started) * 1000
            outcome2 = _log_guard_failure(
                "post", fallback_model, e2, fb_elapsed, fallback_timeout_s, fail_open
            )
            _record_guard_outcome("post", fallback_model, outcome2, fb_elapsed)
            return _unavailable(
                fallback_model,
                (time.perf_counter() - started) * 1000,
                fail_open,
                fallback_from=model,
            )
        _record_guard_outcome(
            "post", fallback_model, "fallback", (time.perf_counter() - fb_started) * 1000
        )
        logger.warning(
            "Guard-Post Fallback: %s fiel aus (%s), Urteil von %s",
            model,
            outcome,
            fallback_model,
        )
        used_model = fallback_model
        fallback_from = model

    elapsed = (time.perf_counter() - started) * 1000
    safety, cats = _parse_guard_output(text)
    blocked = _is_blocked(safety, cats, POST_BLOCK_CATEGORIES)
    return GuardDecision(
        safety=safety,
        categories=cats,
        is_blocked=blocked,
        reason=f"{safety}/{','.join(cats) or 'None'}",
        latency_ms=elapsed,
        model=used_model,
        fallback_from=fallback_from,
    )


__all__ = [
    "GUARD_MAX_TOKENS",
    "GUARD_POST_FALLBACK_MODEL_DEFAULT",
    "GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S",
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
