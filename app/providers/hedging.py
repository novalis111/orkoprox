# AUDITED-2026-11-08 (orkoprox-befund-buendel-1107): Tiefen-Audit, Datei vollstaendig gelesen.
"""Hedging gegen den Latenz-Tail eines Upstreams (OVH).

Befund ``orkoprox-ovh-haenger-timeout-retry-1107``: der Upstream antwortet
typisch in ~0,4 s (p50 445 ms), haengt aber bei ~4 % der Anfragen 16-68 s (max 267 s).
Ein haengender Request wartet bis zum Provider-Timeout (120 s) und wird erst
danach wiederholt — der Client ist dann laengst weg. Hedging schickt stattdessen
nach ``hedge_s`` denselben Request ein zweites Mal raus; die erste erfolgreiche
Antwort gewinnt, der Rest wird abgebrochen. Kostet nur im Tail einen doppelten
Request, nie im Normalfall.

Reine Async-Helfer ohne Router-/Provider-Wissen, damit sie einzeln testbar
sind. Das Embedding-Hedging des Rerankers (``reranker._embed_chunk_hedged``)
bleibt davon unberuehrt.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")

# Untergrenze fuer die angenommene Mindest-Token-Rate, damit ein Fehlwert 0 nicht
# durch Null teilt.
_MIN_TPS = 1.0


def hedge_delay_seconds(
    payload: dict[str, Any],
    *,
    floor_s: float,
    min_tokens_per_second: float,
    default_output_tokens: int,
) -> float:
    """Wartezeit bis zum zweiten Request; 0 = Hedging aus.

    Ein Request darf nie gehedgt werden, solange er noch NATUERLICH laufen kann:
    ``max_tokens / min_tokens_per_second`` ist die laengste plausible Laufzeit
    einer Nicht-Stream-Antwort (die kommt erst am Ende komplett). Darunter
    gilt ``floor_s``. Ein Reasoning-Request mit max_tokens=8000 wird so bei
    40 tok/s erst nach 200 s gehedgt, also praktisch nie — ein langer, aber
    gesunder Request bekommt keinen Zwilling.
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
    """``start()`` ausfuehren; ist es nach ``hedge_s`` nicht fertig, ein zweites Mal starten.

    * ``hedge_s <= 0``: einfacher Aufruf, kein Hedging.
    * Scheitert der erste Versuch VOR ``hedge_s``, wird sein Fehler sofort
      geworfen (kein Zwilling fuer 4xx/5xx — dafuer ist der Retry zustaendig).
    * Nach dem Hedge gewinnt die erste ERFOLGREICHE Antwort; scheitern beide,
      kommt der Fehler des ersten.
    * Verlierer werden abgebrochen. Hat der Verlierer im selben Moment schon
      ein Ergebnis (z.B. einen geoeffneten Stream), raeumt ``discard`` es auf.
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
        return first.result()  # beide gescheitert → Fehler des ersten
    finally:
        losers = [task for task in tasks if task is not winner]
        for task in losers:
            if not task.done():
                task.cancel()
        # Verlierer einsammeln, damit kein "Task exception was never retrieved"
        # im Log landet; gather(return_exceptions=True) schluckt nur deren
        # Fehler, nicht die Abbrechung des aeusseren Tasks.
        await asyncio.gather(*losers, return_exceptions=True)
        if discard is not None:
            for task in losers:
                if not task.cancelled() and task.exception() is None:
                    await discard(task.result())
