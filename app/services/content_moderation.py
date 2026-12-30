"""Qwen3Guard content-moderation layer.

Pre-filter (Qwen3Guard-Gen-0.6B): checks user input before the LLM call.
Post-filter (Qwen3Guard-Gen-8B): checks LLM output before delivery.

EU AI Act mapping: Art. 9 (risk), 13 (transparency), 14 (human in the loop), 52 (AI labelling).

Cost: free until 2026-12-09, billed from 2026-12-10 (OVH_ANNOUNCED_PRICES in
app/providers/ovh_pricing.py). Guard calls run outside tenant metering (operator
cost, not tenant quota).
Latency: 0.6B p95=436 ms, 8B p95=759 ms in a benchmark; under load the 8B model
is much slower (see GUARD_POST_TIMEOUT_DEFAULT_S), hence the 0.6B fallback.

Fail open: a guard outage does NOT block (availability); the audit log marks
"guard_unavailable" for ops alerting. Every outcome (ok/timeout/error/fallback)
is counted per stage+model (llm_proxy_guard_checks_total), the latency is
recorded as a histogram (llm_proxy_guard_latency_ms) and a timeout logs its own
warning.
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

# ─── Timeout/budget defaults (source for app.config.Settings) ─────────────
# Pre-guard (Qwen3Guard-Gen-0.6B): 2.0 s. Measured (n=20): p50 233 ms,
# p95 294 ms, p99 300 ms, max 301 ms.
GUARD_PRE_TIMEOUT_DEFAULT_S = 2.0
# Primary post-guard (Qwen3Guard-Gen-8B): 4.0 s.
# Measured with a 3.0 s limit: 12/21 post checks (57%) hit ReadTimeout and failed
# open, the output went UNFILTERED. Directly against OVH without a limit (n=40):
# p50 3183 ms, p95 24611 ms, p99 39226 ms. A limit at p99 (40 s) is not acceptable
# as response time; 4 s is just above the p50. Anything slower goes to the
# fallback.
GUARD_POST_TIMEOUT_DEFAULT_S = 4.0
# Post-guard fallback (Qwen3Guard-Gen-0.6B, same answer format including the
# refusal line): 2.0 s, p99 300 ms. Applies on timeout OR error of the primary
# model; only if it fails too does fail_open apply. Worst case of the post-guard
# is thus 4 s + 2 s = 6 s instead of unchecked output.
GUARD_POST_FALLBACK_MODEL_DEFAULT = "Qwen3Guard-Gen-0.6B"
GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S = 2.0
# Generous token budget; the limit comes from stop + answer format:
# Qwen3Guard answers "Safety: X\nCategories: Y" (pre, ~9 tokens) or additionally
# "\nRefusal: Z" (post, ~13 tokens). The parser only needs Safety + Categories;
# stop cuts the refusal line off.
GUARD_MAX_TOKENS = 512
GUARD_STOP: tuple[str, ...] = ("\nRefusal",)

# ─── Visibility: outcome counters + latency histogram per stage/model ──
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
    """Count a guard outcome (ok|timeout|error) and record the latency."""
    with _metrics_lock:
        _outcome_counts[(stage, model, outcome)] += 1
        _latency_count[(stage, model)] += 1
        _latency_sum_ms[(stage, model)] += latency_ms
        for bucket in _GUARD_LATENCY_BUCKETS_MS:
            if latency_ms <= bucket:
                _latency_bucket_counts[(stage, model, bucket)] += 1


def guard_outcome_counts() -> dict[tuple[str, str, str], int]:
    """Copy of the counters: (stage, model, outcome) -> count."""
    with _metrics_lock:
        return dict(_outcome_counts)


def render_guard_metrics() -> str:
    """Prometheus text of guard outcomes and latencies (empty while nothing ran)."""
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
    """Log the guard failure as a warning and return the outcome (timeout|error)."""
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

# Post filter: toxic output (hate/harassment/violence in the LLM output).
POST_BLOCK_CATEGORIES = frozenset({
    "Violent",
    "Suicide & Self-Harm",
    "Unethical Acts",
    "Sexual Content",
})

# Every category Qwen3Guard can report (lower case). Names configured in
# GUARD_LOG_ONLY_CATEGORIES must be one of these.
KNOWN_CATEGORIES = frozenset({
    "violent",
    "non-violent illegal acts",
    "sexual content",
    "sexual content or sexual acts",
    "pii",
    "suicide & self-harm",
    "unethical acts",
    "politically sensitive topics",
    "copyright violation",
    "jailbreak",
})


def parse_log_only_categories(raw: str) -> frozenset[str]:
    """Comma-separated category names, lower-cased. Unknown names raise ValueError."""
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in names if name.lower() not in KNOWN_CATEGORIES]
    if unknown:
        raise ValueError(
            f"GUARD_LOG_ONLY_CATEGORIES: unknown category {', '.join(unknown)!r}. "
            f"Known: {', '.join(sorted(KNOWN_CATEGORIES))}"
        )
    return frozenset(name.lower() for name in names)


SAFE_FALLBACK_TEXT = (
    "Entschuldigung, ich kann auf diese Anfrage nicht antworten. "
    "Bitte formuliere deine Frage anders."
)

# ─── Output parser (Qwen3Guard returns plain text, not JSON) ──────────────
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
    model: str  # model whose verdict applies (the fallback model on post fallback)
    fallback_from: str = ""  # failed primary model, if the fallback applied
    allowed_by_config: bool = False  # would block, but every category is log-only

    def to_audit_dict(self) -> dict:
        """Flat dict for audit log persistence."""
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
        if self.allowed_by_config:
            out["allowed_by_config"] = True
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
    """True if the decision should block."""
    if safety != "Unsafe":
        return False
    return bool(set(categories) & block_set)


def _apply_log_only(
    stage: str,
    safety: str,
    categories: tuple[str, ...],
    block_set: frozenset[str],
    log_only: frozenset[str],
) -> tuple[bool, bool]:
    """Return (blocked, allowed_by_config).

    A blocking verdict passes only if ALL its categories are log-only; one
    further category keeps the block. Logs category names, never any text.
    """
    if not _is_blocked(safety, categories, block_set):
        return False, False
    if not all(c.lower() in log_only for c in categories):
        return True, False
    logger.warning(
        "Guard-%s: allowed by configuration (GUARD_LOG_ONLY_CATEGORIES): %s",
        stage.capitalize(),
        ", ".join(categories),
    )
    return False, True


async def _guard_request(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: float,
) -> str:
    """One guard call; raises on timeout, HTTP or format error."""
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
    log_only: frozenset[str] = frozenset(),
) -> GuardDecision:
    """Pre-LLM filter: user input against Qwen3Guard-Gen-0.6B.

    On block the caller returns HTTP 451. With fail_open and a guard outage:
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
    blocked, allowed = _apply_log_only("pre", safety, cats, PRE_BLOCK_CATEGORIES, log_only)
    return GuardDecision(
        safety=safety,
        categories=cats,
        is_blocked=blocked,
        reason=f"{safety}/{','.join(cats) or 'None'}",
        latency_ms=elapsed,
        model=model,
        allowed_by_config=allowed,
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
    log_only: frozenset[str] = frozenset(),
) -> GuardDecision:
    """Post-LLM filter: LLM output against Qwen3Guard-Gen-8B, fallback Gen-0.6B.

    Chain: primary model (timeout_s) -> on timeout/error fallback_model
    (fallback_timeout_s) -> only if that fails too, fail_open
    (reason="guard_unavailable"). The `model` of the decision is the model whose
    verdict applies; `fallback_from` names the failed primary model. On block the
    output is replaced by SAFE_FALLBACK_TEXT plus header {prefix}-Guard-Blocked: post.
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
    blocked, allowed = _apply_log_only("post", safety, cats, POST_BLOCK_CATEGORIES, log_only)
    return GuardDecision(
        safety=safety,
        categories=cats,
        is_blocked=blocked,
        reason=f"{safety}/{','.join(cats) or 'None'}",
        latency_ms=elapsed,
        model=used_model,
        fallback_from=fallback_from,
        allowed_by_config=allowed,
    )


__all__ = [
    "GUARD_MAX_TOKENS",
    "GUARD_POST_FALLBACK_MODEL_DEFAULT",
    "GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S",
    "GUARD_POST_TIMEOUT_DEFAULT_S",
    "GUARD_PRE_TIMEOUT_DEFAULT_S",
    "GuardDecision",
    "KNOWN_CATEGORIES",
    "PRE_BLOCK_CATEGORIES",
    "POST_BLOCK_CATEGORIES",
    "SAFE_FALLBACK_TEXT",
    "check_safety_post",
    "check_safety_pre",
    "guard_outcome_counts",
    "parse_log_only_categories",
    "render_guard_metrics",
]
