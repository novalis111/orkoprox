"""Hedging against the latency tail of an upstream.

The upstream typically answers in well under a second but a few percent of
requests hang for a minute or more. A hanging request waits for the provider
timeout and is only then retried, long after the client gave up. Hedging sends
the same request a second time after ``hedge_s``; the first successful answer
wins and the other is cancelled. It costs a duplicate request only in the tail.

Pure async helpers independent of router and provider code so they can be tested on
their own. The embedding hedging of the reranker
(``reranker._embed_chunk_hedged``) is separate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")

# Lower bound of the assumed minimum token rate so a bogus 0 never divides by zero.
_MIN_TPS = 1.0


def hedge_delay_seconds(
    payload: dict[str, Any],
    *,
    floor_s: float,
    min_tokens_per_second: float,
    default_output_tokens: int,
) -> float:
    """Delay before the second request; 0 = hedging off.

    A request must never be hedged while it can still be running NATURALLY:
    ``max_tokens / min_tokens_per_second`` is the longest plausible runtime of a
    non-stream answer (which only arrives complete). Below that ``floor_s`` applies.
    A reasoning request with max_tokens=8000 at 40 tok/s is hedged only after 200 s,
    practically never: a long but healthy request gets no twin.
    """
    if floor_s <= 0:
        return 0.0
    raw = payload.get("max_completion_tokens") or payload.get("max_tokens")
    tokens = raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None
    if tokens is None:
        tokens = max(0, int(default_output_tokens))
    tps = max(float(min_tokens_per_second), _MIN_TPS)
    return max(float(floor_s), tokens / tps)


async def hedged(
    start: Callable[[], Awaitable[T]],
    hedge_s: float,
    *,
    on_hedge: Callable[[], None] | None = None,
    discard: Callable[[T], Awaitable[None]] | None = None,
) -> T:
    """Run ``start()``; if not done after ``hedge_s``, start it a second time.

    * ``hedge_s <= 0``: plain call, no hedging.
    * If the first attempt fails BEFORE ``hedge_s``, its error is raised at once
      (no twin for 4xx/5xx — retries handle that).
    * After the hedge the first SUCCESSFUL answer wins; if both fail, the error of
      the first is raised.
    * Losers are cancelled. If a loser already has a result at that moment (e.g. an
      opened stream), ``discard`` cleans it up.
    """
    if hedge_s <= 0:
        return await start()

    first = asyncio.ensure_future(start())
    tasks: list[asyncio.Future[T]] = [first]
    winner: asyncio.Future[T] | None = None
    try:
        done, _ = await asyncio.wait(tasks, timeout=hedge_s)
        if done:
            winner = first
            return first.result()

        if on_hedge is not None:
            on_hedge()
        tasks.append(asyncio.ensure_future(start()))
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled() and task.exception() is None:
                    winner = task
                    return task.result()
        return first.result()  # both failed → error of the first
    finally:
        losers = [task for task in tasks if task is not winner]
        for task in losers:
            if not task.done():
                task.cancel()
        # Collect losers so no "Task exception was never retrieved" shows up in the log;
        # gather(return_exceptions=True) swallows only their errors, not a cancellation of
        # the outer task.
        await asyncio.gather(*losers, return_exceptions=True)
        if discard is not None:
            for task in losers:
                if not task.cancelled() and task.exception() is None:
                    await discard(task.result())
