"""Reranking: Strategie-Kette mit Latenzbudget, Score-Cache und Kennzeichnung.

`/v1/rerank` ist KEIN einzelner Provider-Call mehr, sondern eine Kette von
Strategien (`cross_encoder`, `embedding`, `llm`, `embedding_llm`). Jede
Strategie bekommt Query + Dokumente und liefert pro Dokument einen auf [0,1]
normierten Score (groesser = relevanter). Der `RerankEngine` probiert die Kette
der Reihe nach unter einem Gesamt-Latenzbudget, kuerzt Dokumente, nutzt einen
Score-Cache und kennzeichnet die Antwort (Strategie, Provider, degraded,
partial_fallback, attempts).

Hintergrund: der CPU-TEI-Sidecar braucht 0,45-0,9 s/Dokument — ein Konsument
mit 30 Dokumenten und 4 s Client-Timeout bekam 100 % Ausfall. OVH hat keinen
Rerank-Endpoint, aber Embeddings (bge-m3, ~0,4 s fuer 20 Dokumente) und
Chat-Modelle. Daher die Strategien `embedding` / `llm` / `embedding_llm`.

# VERIFY: TEI /rerank-Vertrag (cpu-1.5).
#   Request : {"query": str, "texts": [str], "raw_scores": bool,
#              "return_text": bool, "truncate": bool}
#   Response: [{"index": int, "score": float, "text": str?}, ...]
#   Quelle: HuggingFace TEI OpenAPI-Doku. Konnte zur Implementierungszeit
#   nicht 1:1 aus der gerenderten Doku verifiziert werden — bei einem
#   Sidecar-Upgrade gegen die TEI-OpenAPI-Spec gegenpruefen.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import operator
import re
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from app.logging_utils import log_event
from app.providers.base import (
    BaseProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderRequestContext,
)

logger = logging.getLogger("llm-unified-proxy")


# ─── Fehler-Helfer (einheitliche rerank_*-Codes) ──────────────────────────────


def _timeout_error(message: str) -> ProviderError:
    return ProviderError(message, status_code=504, code="rerank_timeout", retryable=True)


def _unavailable_error(message: str, *, details: dict[str, Any] | None = None) -> ProviderError:
    return ProviderError(
        message, status_code=503, code="rerank_unavailable", retryable=False, details=details
    )


def _upstream_error(message: str, *, details: dict[str, Any] | None = None) -> ProviderError:
    return ProviderError(
        message, status_code=502, code="rerank_upstream_error", retryable=False, details=details
    )


def map_provider_error(exc: ProviderError) -> ProviderError:
    """Uebersetzt einen OVH-ProviderError in die rerank_*-Codes.

    Timeout -> 504 rerank_timeout, Upstream down/Netzwerk -> 503
    rerank_unavailable, sonst 502 rerank_upstream_error. ``provider_status``
    bleibt in den details erhalten (der Cooldown-Helfer wertet es aus).
    """
    if exc.code.startswith("rerank_"):
        return exc
    details = dict(exc.details) if isinstance(exc.details, dict) else {}
    provider_status = details.get("provider_status")
    if exc.status_code == 504 or exc.code == "upstream_timeout":
        mapped = _timeout_error(str(exc))
    elif exc.code in {"upstream_network_error", "provider_misconfigured"} or (
        provider_status in {502, 503, 504}
    ):
        mapped = _unavailable_error(str(exc), details=details or None)
    else:
        mapped = _upstream_error(str(exc), details=details or None)
    mapped.__cause__ = exc
    return mapped


# ─── Text-Helfer ──────────────────────────────────────────────────────────────


def estimate_tokens(text: str) -> int:
    """Grobe Token-Schaetzung (Zeichen/4) — wie bisher beim Sidecar."""
    return len(text) // 4


_QUERY_TERM = re.compile(r"[\w-]{4,}", re.UNICODE)
_MAX_TERM_POSITIONS = 200


def _head_cut(text: str, limit: int) -> str:
    """Schnitt auf ``limit`` Zeichen an der Wortgrenze (wenn sie <= Haelfte kostet)."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if not text[limit].isspace():
        boundary = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind("\t"))
        if boundary > limit // 2:
            cut = cut[:boundary]
    return cut.rstrip()


def _best_window_start(lowered: str, terms: set[str], floor: int, window: int) -> int | None:
    """Start des Fensters (ab ``floor``) mit den meisten verschiedenen Frage-Termen."""
    positions = sorted({m.start() for t in terms for m in re.finditer(re.escape(t), lowered)})
    best_start: int | None = None
    best_hits = 0
    for pos in positions[:_MAX_TERM_POSITIONS]:
        if pos < floor:
            continue
        start = max(floor, pos - window // 4)
        span = lowered[start : start + window]
        hits = sum(1 for t in terms if t in span)
        if hits > best_hits:
            best_hits, best_start = hits, start
    return best_start


def truncate_text(
    text: str, max_tokens: int, *, query: str = "", ellipsis: bool = False
) -> tuple[str, bool]:
    """Kuerzt ``text`` auf ``max_tokens`` Tokens (Zeichen = Tokens*4).

    Ohne ``query``: Kopfschnitt an der Wortgrenze. Mit ``query``
    (query-zentriert, wie lc ``fit_passage``): ein Viertel des Budgets fuer den
    Kopf (Titel/Einleitung), der Rest fuer das Fenster mit den meisten
    Frage-Termen (>= 4 Zeichen) hinter dem Kopf — ein Treffer tief im Chunk
    geht so nicht beim Kuerzen verloren. Findet sich kein Term hinter dem Kopf,
    bleibt es beim Kopfschnitt. Optional mit "…". Rueckgabe:
    ``(text, wurde_gekuerzt)``.
    """
    limit = max(1, int(max_tokens)) * 4
    if len(text) <= limit:
        return text, False
    marker = "…" if ellipsis else ""
    terms = {m.group(0).lower() for m in _QUERY_TERM.finditer(query)} if query else set()
    head_chars = limit // 4
    window_chars = limit - head_chars - 3
    start = (
        _best_window_start(text.lower(), terms, head_chars, window_chars)
        if terms and window_chars > 0
        else None
    )
    if start is None:
        return _head_cut(text, limit) + marker, True
    start = min(start, max(head_chars, len(text) - window_chars))
    head = text[:head_chars].rstrip()
    window = text[start : start + window_chars].strip()
    tail = marker if start + window_chars < len(text) else ""
    return f"{head} … {window}{tail}", True


def _sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(map(operator.mul, a, b))
    na = math.sqrt(sum(map(operator.mul, a, a)))
    nb = math.sqrt(sum(map(operator.mul, b, b)))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _usage_tokens(data: dict[str, Any], fallback_chars: int = 0) -> tuple[int, int]:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return fallback_chars // 4, 0
    prompt = usage.get("prompt_tokens")
    if not isinstance(prompt, int):
        prompt = usage.get("total_tokens")
    if not isinstance(prompt, int):
        prompt = fallback_chars // 4
    completion = usage.get("completion_tokens")
    return int(prompt), int(completion) if isinstance(completion, int) else 0


# ─── Score-Cache ──────────────────────────────────────────────────────────────


class RerankScoreCache:
    """Prozess-lokaler Score-Cache mit TTL und LRU-Deckel.

    Schluessel -> normierter Score. Kein Lock noetig: alle Zugriffe laufen im
    asyncio-Eventloop ohne ``await`` zwischen Lesen und Schreiben. ``ttl_s``
    oder ``max_entries`` <= 0 schaltet den Cache aus. ``_clock`` ist
    austauschbar (Tests).
    """

    def __init__(self, ttl_s: float, max_entries: int) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock: Callable[[], float] = time.monotonic
        self._data: OrderedDict[str, tuple[float, float]] = OrderedDict()

    @staticmethod
    def make_key(tag: str, query: str, document: str, scope: str = "") -> str:
        raw = f"{tag}\x1f{scope}\x1f{query}\x1f{document}"
        return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()

    @property
    def enabled(self) -> bool:
        return self.ttl_s > 0 and self.max_entries > 0

    def get(self, key: str) -> float | None:
        if not self.enabled:
            return None
        entry = self._data.get(key)
        if entry is None:
            return None
        expires_at, score = entry
        if expires_at <= self._clock():
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return score

    def put(self, key: str, score: float) -> None:
        if not self.enabled:
            return
        self._data[key] = (self._clock() + self.ttl_s, score)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


# ─── Strategie-Interface ──────────────────────────────────────────────────────


@dataclass
class StrategyResult:
    """Ergebnis einer Strategie.

    ``scores`` hat dieselbe Reihenfolge/Laenge wie die eingegebenen Dokumente,
    normiert auf [0,1] (monoton: groesser = relevanter). ``prompt_tokens`` /
    ``completion_tokens`` sind auf ``model`` (Preisbasis) bezogen;
    ``embedding_tokens`` sind zusaetzliche, fast kostenlose Embedding-Tokens
    einer zweistufigen Strategie. ``partial_fallback`` ist gesetzt, wenn nur
    ein Teil der Strategie lief (z. B. "embedding").
    """

    scores: list[float]
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    partial_fallback: str | None = None
    embedding_tokens: int = 0


class RerankStrategy(ABC):
    """Gemeinsames Interface aller Rerank-Strategien."""

    name: str = ""
    # True: der Score eines Dokuments haengt nicht von den uebrigen Dokumenten ab
    # (echte Cache-Teiltreffer moeglich). False: listwise — Cache nur bei Vollhit.
    partial_cache: bool = False

    def __init__(self, registry: Any) -> None:
        self._registry = registry

    @property
    def settings(self) -> Any:
        return self._registry.settings

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def cache_tag(self) -> str:
        """Alles, was die Scores dieser Strategie bestimmt (Cache-Schluessel)."""

    @abstractmethod
    async def score(
        self,
        query: str,
        documents: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> StrategyResult: ...


# ─── Strategie 1: Cross-Encoder (TEI-Sidecar) ─────────────────────────────────


class RerankerProvider(BaseProvider):
    """Dedizierter Reranking-Provider fuer den TEI-Sidecar.

    Spricht den `reranker`-Docker-Sidecar an (HuggingFace Text-Embeddings-
    Inference, Modell BAAI/bge-reranker-v2-m3). TEI bietet einen dedizierten
    `POST /rerank`-Endpoint, der KEIN OpenAI-kompatibler Endpoint ist.
    Chat/Embeddings/Streaming sind bewusst nicht unterstuetzt — dieser
    Provider taucht ausschliesslich im Rerank-Routing auf.
    """

    capabilities = ProviderCapabilities(
        supports_stream=False,
        supports_tools=False,
        supports_parallel_tool_calls=False,
        supports_response_format=False,
        supports_vision=False,
    )

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        timeout_s: float,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.supports_stream = False

    async def chat_completions(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        raise ProviderError(
            f"{self.name} is a rerank-only provider",
            status_code=501,
            code="chat_unsupported",
        )

    async def chat_completions_stream(self, payload: dict[str, Any], ctx: ProviderRequestContext):  # type: ignore[override]
        raise ProviderError(
            f"{self.name} is a rerank-only provider",
            status_code=501,
            code="chat_unsupported",
        )
        yield b""  # unreachable — keeps this an async generator

    async def embeddings(
        self, payload: dict[str, Any], ctx: ProviderRequestContext
    ) -> dict[str, Any]:
        raise ProviderError(
            f"{self.name} is a rerank-only provider",
            status_code=501,
            code="embeddings_unsupported",
        )

    async def score_batch(
        self,
        query: str,
        texts: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> list[float]:
        """Ein TEI-Request: Score je Text (Reihenfolge wie ``texts``, [0,1])."""
        # TEI-Rerank-Request — siehe # VERIFY oben.
        tei_body: dict[str, Any] = {
            "query": query,
            "texts": list(texts),
            "return_text": False,
            "raw_scores": False,
            "truncate": True,
        }
        url = f"{self.base_url}/rerank"
        timeout = httpx.Timeout(max(0.1, min(self.timeout_s, timeout_s)), connect=10.0)

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-request-id": ctx.request_id,
                    },
                    json=tei_body,
                )
        except httpx.TimeoutException as exc:
            raise _timeout_error(f"{self.name} timeout") from exc
        except httpx.TransportError as exc:
            # Sidecar down / Netzwerk weg — klare, eindeutige Fehlersignatur.
            raise _unavailable_error(f"{self.name} unavailable: {exc}") from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"{self.name} error {resp.status_code}",
                status_code=502,
                code="rerank_upstream_error",
                retryable=resp.status_code in {500, 502, 503, 504},
                details={"provider_status": resp.status_code},
            )

        try:
            tei_results = resp.json()
        except ValueError as exc:
            raise _upstream_error(f"{self.name}: invalid JSON response") from exc

        if not isinstance(tei_results, list):
            raise _upstream_error(f"{self.name}: unexpected response shape")

        scores: list[float | None] = [None] * len(texts)
        for item in tei_results:
            try:
                idx = int(item.get("index", -1))
                value = float(item.get("score", 0.0))
            except (AttributeError, TypeError, ValueError) as exc:
                raise _upstream_error(f"{self.name}: malformed result item") from exc
            if 0 <= idx < len(texts):
                scores[idx] = max(0.0, min(1.0, value))
        if any(s is None for s in scores):
            raise _upstream_error(f"{self.name}: response misses documents")
        return [float(s) for s in scores if s is not None]


class CrossEncoderStrategy(RerankStrategy):
    """TEI-Sidecar (bge-reranker-v2-m3). Praezise, auf CPU aber langsam."""

    name = "cross_encoder"
    partial_cache = True

    @property
    def provider_name(self) -> str:
        return "reranker"

    @property
    def model_name(self) -> str:
        return str(self.settings.reranker_model)

    def cache_tag(self) -> str:
        return f"cross_encoder|{self.model_name}"

    async def score(
        self,
        query: str,
        documents: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> StrategyResult:
        provider = self._registry.get_provider("reranker")
        batch = max(1, int(self.settings.reranker_max_client_batch))
        deadline = time.perf_counter() + min(timeout_s, float(self.settings.reranker_timeout_s))
        scores: list[float] = []
        for start in range(0, len(documents), batch):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise _timeout_error("reranker budget exhausted between batches")
            scores.extend(
                await provider.score_batch(query, documents[start : start + batch], ctx, remaining)
            )
        # TEI liefert kein usage-Feld → Zeichen/4 als Heuristik.
        approx_tokens = estimate_tokens(query) + sum(estimate_tokens(d) for d in documents)
        return StrategyResult(
            scores=scores,
            model=self.model_name,
            provider="reranker",
            prompt_tokens=approx_tokens,
        )


# ─── Strategie 2: Embedding-Kosinus (OVH) ─────────────────────────────────────


class EmbeddingStrategy(RerankStrategy):
    """Kosinus zwischen Query- und Dokument-Embeddings (OVH, bge-m3)."""

    name = "embedding"
    partial_cache = True

    @property
    def provider_name(self) -> str:
        return "ovh"

    @property
    def model_name(self) -> str:
        return str(self.settings.rerank_embedding_model)

    def cache_tag(self) -> str:
        s = self.settings
        return (
            f"embedding|{self.model_name}|{s.rerank_embedding_query_prefix}"
            f"|{s.rerank_embedding_calib_center}|{s.rerank_embedding_calib_scale}"
        )

    async def score(
        self,
        query: str,
        documents: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> StrategyResult:
        s = self.settings
        provider = self._registry.get_provider("ovh")
        model = self.model_name
        batch = max(1, int(s.rerank_embedding_batch))
        # Query steht an Position 0 und damit im ersten Batch.
        inputs = [f"{s.rerank_embedding_query_prefix}{query}", *documents]
        chunks = [inputs[i : i + batch] for i in range(0, len(inputs), batch)]

        async def embed(chunk: list[str]) -> tuple[list[list[float]], int]:
            try:
                data = await provider.embeddings({"model": model, "input": chunk}, ctx)
            except ProviderError as exc:
                raise map_provider_error(exc) from exc
            rows = data.get("data") if isinstance(data, dict) else None
            if not isinstance(rows, list) or len(rows) != len(chunk):
                raise _upstream_error("embedding response does not match request size")
            try:
                ordered = sorted(rows, key=lambda r: int(r.get("index", 0)))
                vectors = [[float(x) for x in r["embedding"]] for r in ordered]
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise _upstream_error("malformed embedding response") from exc
            prompt_tokens, _ = _usage_tokens(data, fallback_chars=sum(len(c) for c in chunk))
            return vectors, prompt_tokens

        tasks = [asyncio.ensure_future(embed(chunk)) for chunk in chunks]
        try:
            parts = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise

        vectors = [vec for part_vectors, _ in parts for vec in part_vectors]
        tokens = sum(part_tokens for _, part_tokens in parts)
        query_vec, doc_vecs = vectors[0], vectors[1:]
        center = float(s.rerank_embedding_calib_center)
        scale = max(1e-6, float(s.rerank_embedding_calib_scale))
        scores = [_sigmoid((_cosine(query_vec, v) - center) / scale) for v in doc_vecs]
        return StrategyResult(
            scores=scores,
            model=model,
            provider="ovh",
            prompt_tokens=tokens,
        )


# ─── Strategie 3: LLM listwise-graded (OVH-Chat) ──────────────────────────────

_LLM_SYSTEM_PROMPT = (
    "Du bewertest Suchtreffer. Für jede nummerierte Passage gib an, wie gut sie die "
    "Frage beantwortet: 3 = beantwortet direkt, 2 = enthält wesentliche Teile, "
    "1 = thematisch verwandt, 0 = irrelevant. Antworte NUR mit einer Zeile pro Passage "
    "im Format <nummer>:<note>, ohne weiteren Text."
)
_GRADE_RE = re.compile(r"(?<!\d)(\d+)\s*:\s*([0-3])(?!\d)")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_DEFAULT_GRADE_SCORES = (0.02, 0.25, 0.6, 0.95)


def _grade_scores(raw: str) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(x) for x in raw.split(",") if x.strip())
    except ValueError:
        return _DEFAULT_GRADE_SCORES
    if len(values) != 4:
        return _DEFAULT_GRADE_SCORES
    return values[0], values[1], values[2], values[3]


def parse_llm_grades(content: str, n: int) -> dict[int, int]:
    """Parst "<nummer>:<note>"-Zeilen. Nur Nummern in [0, n); erste Nennung gewinnt."""
    text = _THINK_BLOCK_RE.sub("", content or "")
    text = _THINK_OPEN_RE.sub("", text)
    grades: dict[int, int] = {}
    for match in _GRADE_RE.finditer(text):
        idx = int(match.group(1))
        if 0 <= idx < n and idx not in grades:
            grades[idx] = int(match.group(2))
    return grades


class LlmStrategy(RerankStrategy):
    """Listwise-Bewertung (Note 0-3) durch ein OVH-Chat-Modell."""

    name = "llm"
    partial_cache = False

    @property
    def provider_name(self) -> str:
        return "ovh"

    @property
    def model_name(self) -> str:
        return str(self.settings.rerank_llm_model)

    def cache_tag(self) -> str:
        s = self.settings
        return (
            f"llm|{self.model_name}|{s.rerank_llm_max_documents}|{s.rerank_llm_doc_tokens}"
            f"|{s.rerank_llm_grade_scores}"
        )

    def build_payload(self, query: str, pool: list[str]) -> dict[str, Any]:
        s = self.settings
        model = self.model_name
        lowered = model.lower()
        lines = []
        for i, doc in enumerate(pool):
            # Eine Passage = eine Zeile, damit das "[i] …"-Format eindeutig bleibt.
            flat = " ".join(doc.split())
            text, _ = truncate_text(
                flat, int(s.rerank_llm_doc_tokens), query=query, ellipsis=True
            )
            lines.append(f"[{i}] {text}")
        user = f"Frage: {query}\n\nPassagen:\n" + "\n".join(lines)
        max_tokens = 8 * len(pool) + 32
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "stop": ["\n\n\n"],
        }
        if "qwen3" in lowered:
            user += " /no_think"
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if "gpt-oss" in lowered:
            payload["reasoning_effort"] = "low"
            max_tokens = 1500
        payload["max_tokens"] = max_tokens
        payload["messages"] = [
            {"role": "system", "content": _LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        return payload

    async def score(
        self,
        query: str,
        documents: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> StrategyResult:
        s = self.settings
        # Direkt am OVH-Provider (NICHT registry.chat_completions): dessen
        # Reasoning-Floor wuerde max_tokens auf 8000 anheben.
        provider = self._registry.get_provider("ovh")
        pool = documents[: max(1, int(s.rerank_llm_max_documents))]
        payload = self.build_payload(query, pool)
        try:
            data = await provider.chat_completions(payload, ctx)
        except ProviderError as exc:
            raise map_provider_error(exc) from exc

        content = ""
        try:
            raw_content = data["choices"][0]["message"].get("content")
            content = raw_content if isinstance(raw_content, str) else ""
        except (KeyError, IndexError, TypeError, AttributeError):
            content = ""
        grades = parse_llm_grades(content, len(pool))
        if not grades:
            raise ProviderError(
                "LLM rerank response not parseable",
                status_code=502,
                code="rerank_llm_unparseable",
                details={"excerpt": content[:200]},
            )
        mapping = _grade_scores(str(s.rerank_llm_grade_scores))
        scores = [mapping[grades.get(i, 0)] for i in range(len(pool))]
        scores.extend(0.0 for _ in range(len(documents) - len(pool)))
        prompt_tokens, completion_tokens = _usage_tokens(
            data, fallback_chars=len(payload["messages"][1]["content"])
        )
        return StrategyResult(
            scores=scores,
            model=self.model_name,
            provider="ovh",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


# ─── Strategie 4: Embedding + LLM (zweistufig) ────────────────────────────────

_STAGE_RESERVE_S = 0.030
_STAGE_MIN_S = 0.150


class EmbeddingLlmStrategy(RerankStrategy):
    """Stufe 1: Embedding ueber ALLE Dokumente. Stufe 2: LLM auf den Top-K.

    Endscore der LLM-bewerteten Dokumente = 0.5*llm + 0.5*embedding (das
    Embedding bricht LLM-Gleichstaende). Der Rest bleibt hinter jedem
    LLM-Dokument. Scheitert die LLM-Stufe (Fehler oder Budget), kommt das reine
    Embedding-Ergebnis mit ``partial_fallback="embedding"``.
    """

    name = "embedding_llm"
    partial_cache = False

    def __init__(self, registry: Any) -> None:
        super().__init__(registry)
        self._embedding = EmbeddingStrategy(registry)
        self._llm = LlmStrategy(registry)

    @property
    def provider_name(self) -> str:
        return "ovh"

    @property
    def model_name(self) -> str:
        return self._llm.model_name

    def cache_tag(self) -> str:
        return f"embedding_llm|{self._embedding.cache_tag()}|{self._llm.cache_tag()}"

    async def score(
        self,
        query: str,
        documents: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> StrategyResult:
        started = time.perf_counter()
        emb = await self._embedding.score(query, documents, ctx, timeout_s)
        emb_scores = emb.scores
        k = max(1, int(self.settings.rerank_llm_max_documents))
        order = sorted(range(len(documents)), key=lambda i: (-emb_scores[i], i))
        pool_idx = order[:k]

        # Das LLM bekommt nur das Restbudget (und kehrt vor dem aeusseren
        # Timeout zurueck, damit der Fallback noch greifen kann).
        remaining = timeout_s - (time.perf_counter() - started) - _STAGE_RESERVE_S
        failure: str | None = None
        llm: StrategyResult | None = None
        if remaining < _STAGE_MIN_S:
            failure = "budget"
        else:
            try:
                llm = await asyncio.wait_for(
                    self._llm.score(query, [documents[i] for i in pool_idx], ctx, remaining),
                    timeout=remaining,
                )
            except TimeoutError:
                failure = "rerank_timeout"
            except ProviderError as exc:
                failure = exc.code

        if llm is None:
            log_event(
                logger,
                "rerank_llm_stage_failed",
                request_id=ctx.request_id,
                reason=failure,
                n_docs=len(documents),
            )
            return StrategyResult(
                scores=list(emb_scores),
                model=emb.model,
                provider=emb.provider,
                prompt_tokens=emb.prompt_tokens,
                partial_fallback="embedding",
            )

        final: list[float | None] = [None] * len(documents)
        for pos, i in enumerate(pool_idx):
            final[i] = 0.5 * llm.scores[pos] + 0.5 * emb_scores[i]
        floor = min(v for v in final if v is not None) - 1e-6
        scores = [
            v if v is not None else max(0.0, min(emb_scores[i], floor)) for i, v in enumerate(final)
        ]
        return StrategyResult(
            scores=scores,
            model=llm.model,
            provider="ovh",
            prompt_tokens=llm.prompt_tokens,
            completion_tokens=llm.completion_tokens,
            embedding_tokens=emb.prompt_tokens,
        )


STRATEGY_REGISTRY: dict[str, type[RerankStrategy]] = {
    CrossEncoderStrategy.name: CrossEncoderStrategy,
    EmbeddingStrategy.name: EmbeddingStrategy,
    LlmStrategy.name: LlmStrategy,
    EmbeddingLlmStrategy.name: EmbeddingLlmStrategy,
}

# Modellnamen, die die konfigurierte Kette auswaehlen ("bge-reranker-v2-m3" =
# Altname, Kompatibilitaet fuer Bestandskonsumenten).
_CHAIN_MODEL_NAMES = frozenset({"", "rerank", "default", "bge-reranker-v2-m3"})
_STRATEGY_PREFIX = "rerank:"
_SAFETY_RESERVE_S = 0.030
_MIN_STRATEGY_S = 0.150
# Anteil des Restbudgets fuer eine Strategie, hinter der noch Fallbacks liegen.
_NON_LAST_BUDGET_SHARE = 0.6


# ─── Engine: Kette, Budget, Cache ─────────────────────────────────────────────


class RerankEngine:
    """Fuehrt die Rerank-Kette aus. Eine Instanz je ``ProviderRegistry``."""

    def __init__(self, registry: Any) -> None:
        self.registry = registry
        s = registry.settings
        self.cache = RerankScoreCache(s.rerank_cache_ttl_s, s.rerank_cache_max_entries)
        self._strategies: dict[str, RerankStrategy] = {}
        self._warned_unknown: set[str] = set()

    # -- Auswahl -------------------------------------------------------------

    def _strategy(self, name: str) -> RerankStrategy:
        if name not in self._strategies:
            self._strategies[name] = STRATEGY_REGISTRY[name](self.registry)
        return self._strategies[name]

    def resolve_chain(self, raw_model: str) -> list[str]:
        """Strategienamen fuer ``model``. Leere Liste = nichts verfuegbar."""
        s = self.registry.settings
        model = (raw_model or "").strip().lower()
        # Jeder Name ohne "rerank:"-Praefix (Altname bge-reranker-v2-m3, Cohere-/
        # Jina-Modellnamen) waehlt die Kette — Konsumenten muessen ihren
        # Modellnamen nicht anpassen; das tatsaechliche Modell steht in der
        # Antwort (model/strategy). Nur ein expliziter "rerank:<x>" ist strikt.
        if model in _CHAIN_MODEL_NAMES or not model.startswith(_STRATEGY_PREFIX):
            chain: list[str] = []
            for name in s.rerank_chain_list:
                if name not in STRATEGY_REGISTRY:
                    if name not in self._warned_unknown:
                        self._warned_unknown.add(name)
                        log_event(
                            logger,
                            "rerank_chain_unknown_strategy",
                            level="warn",
                            strategy=name,
                            known=sorted(STRATEGY_REGISTRY),
                        )
                    continue
                if name == "cross_encoder" and not s.reranker_enabled:
                    continue
                chain.append(name)
            return chain
        if model.startswith(_STRATEGY_PREFIX):
            name = model[len(_STRATEGY_PREFIX) :]
            if name in STRATEGY_REGISTRY:
                if name == "cross_encoder" and not s.reranker_enabled:
                    return []
                return [name]
        raise ProviderError(
            f"unknown rerank model/strategy {raw_model!r}; use 'rerank' or "
            f"'rerank:<{'|'.join(sorted(STRATEGY_REGISTRY))}>'",
            status_code=400,
            code="rerank_unknown_strategy",
        )

    # -- Cache + Strategie-Aufruf --------------------------------------------

    async def _score_cached(
        self,
        strategy: RerankStrategy,
        query: str,
        texts: list[str],
        ctx: ProviderRequestContext,
        timeout_s: float,
    ) -> tuple[list[float], StrategyResult | None, int]:
        """Scores fuer ``texts`` (ggf. aus dem Cache).

        Rueckgabe: ``(scores, strategy_result_or_None, cached_count)``. Ohne
        Strategie-Aufruf (Vollhit) ist das Ergebnis ``None``.
        """
        cache = self.cache
        tag = strategy.cache_tag()
        # Listwise-Strategien: Score haengt von der ganzen Liste ab → die
        # Listen-ID ist Teil des Schluessels, damit nur identische Listen treffen.
        scope = (
            ""
            if strategy.partial_cache
            else hashlib.sha256("\x1e".join(texts).encode("utf-8", "replace")).hexdigest()
        )
        keys = [cache.make_key(tag, query, t, scope) for t in texts]
        cached = [cache.get(k) for k in keys]
        missing = [i for i, v in enumerate(cached) if v is None]
        if not missing:
            return [float(v) for v in cached if v is not None], None, len(texts)

        to_score = missing if strategy.partial_cache else list(range(len(texts)))
        result = await strategy.score(query, [texts[i] for i in to_score], ctx, timeout_s)
        if len(result.scores) != len(to_score):
            raise _upstream_error(f"strategy {strategy.name} returned a wrong number of scores")

        scores = [v if v is not None else 0.0 for v in cached]
        for pos, i in enumerate(to_score):
            scores[i] = float(result.scores[pos])
            # Teil-Ergebnisse (partial_fallback) NICHT cachen: sie waeren sonst
            # unter dem Namen der vollen Strategie abrufbar.
            if result.partial_fallback is None:
                cache.put(keys[i], scores[i])
        return scores, result, len(texts) - len(to_score)

    # -- Hauptlauf -------------------------------------------------------------

    async def run(
        self,
        raw_model: str,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        s = self.registry.settings
        started = time.perf_counter()

        chain = self.resolve_chain(raw_model)
        if not chain:
            raise ProviderError(
                "reranking is disabled",
                status_code=503,
                code="reranker_disabled",
            )

        self.cache.ttl_s = s.rerank_cache_ttl_s
        self.cache.max_entries = s.rerank_cache_max_entries

        query = str(payload.get("query") or "")
        documents = [str(d) for d in (payload.get("documents") or [])]
        top_n = payload.get("top_n")
        return_documents = bool(payload.get("return_documents", False))
        allow_degraded = bool(payload.get("allow_degraded", False))

        budget_ms = int(payload.get("max_latency_ms") or s.rerank_default_budget_ms)
        budget_ms = max(100, min(budget_ms, int(s.rerank_max_budget_ms)))
        deadline = started + budget_ms / 1000.0

        doc_tokens = int(payload.get("max_doc_tokens") or s.rerank_max_doc_tokens)
        doc_tokens = max(16, min(doc_tokens, 2048))
        texts: list[str] = []
        truncated_documents = 0
        for doc in documents:
            text, was_truncated = truncate_text(doc, doc_tokens, query=query)
            texts.append(text)
            truncated_documents += int(was_truncated)

        attempts: list[dict[str, Any]] = []
        winner: tuple[RerankStrategy, list[float], StrategyResult | None, int] | None = None

        for position, name in enumerate(chain):
            t0 = time.perf_counter()
            if self.registry._is_cooling_down("rerank", scope=name):
                attempts.append(_attempt(name, "skipped_cooldown", t0))
                continue
            rest_s = deadline - time.perf_counter() - _SAFETY_RESERVE_S
            if rest_s < _MIN_STRATEGY_S:
                attempts.append(_attempt(name, "skipped_budget", t0))
                continue
            # Eine haengende Strategie darf nicht das GANZE Restbudget fressen:
            # solange noch eine spaetere Strategie probierbar ist (nicht im
            # Cooldown), bekommt diese hier nur einen Anteil — die letzte
            # probierbare bekommt den Rest.
            has_later = any(
                not self.registry._is_cooling_down("rerank", scope=later)
                for later in chain[position + 1 :]
            )
            call_s = (
                max(rest_s * _NON_LAST_BUDGET_SHARE, min(rest_s, _MIN_STRATEGY_S))
                if has_later
                else rest_s
            )
            strategy = self._strategy(name)
            try:
                scores, result, cached_count = await asyncio.wait_for(
                    self._score_cached(strategy, query, texts, ctx, call_s),
                    timeout=call_s,
                )
            except TimeoutError:
                # Budget aufgebraucht — kein Upstream-Fehler, kein Cooldown.
                attempts.append(_attempt(name, "rerank_timeout", t0))
                continue
            except ProviderError as exc:
                attempts.append(_attempt(name, exc.code, t0))
                log_event(
                    logger,
                    "rerank_strategy_failed",
                    request_id=ctx.request_id,
                    strategy=name,
                    error_code=exc.code,
                    error_status=exc.status_code,
                    error_message=str(exc)[:300],
                )
                if exc.code != "rerank_timeout":
                    self.registry._start_cooldown("rerank", scope=name, exc=exc)
                continue
            except Exception as exc:  # noqa: BLE001 — eine kaputte Strategie darf die Kette nicht sprengen
                attempts.append(_attempt(name, "rerank_internal_error", t0))
                log_event(
                    logger,
                    "rerank_strategy_failed",
                    request_id=ctx.request_id,
                    strategy=name,
                    error_code="rerank_internal_error",
                    error_message=f"{type(exc).__name__}: {exc}"[:300],
                )
                self.registry._start_cooldown("rerank", scope=name)
                continue
            attempts.append(_attempt(name, "ok", t0))
            winner = (strategy, scores, result, cached_count)
            break

        latency_ms = int((time.perf_counter() - started) * 1000)
        n_docs = len(documents)

        if winner is None:
            return self._finish_without_winner(
                raw_model=raw_model,
                chain=chain,
                documents=documents,
                top_n=top_n,
                return_documents=return_documents,
                allow_degraded=allow_degraded,
                attempts=attempts,
                latency_ms=latency_ms,
                truncated_documents=truncated_documents,
                ctx=ctx,
            )

        strategy, scores, result, cached_count = winner
        provider_name = result.provider if result else strategy.provider_name
        model = result.model if result else strategy.model_name
        prompt_tokens = result.prompt_tokens if result else 0
        completion_tokens = result.completion_tokens if result else 0
        embedding_tokens = result.embedding_tokens if result else 0
        partial_fallback = result.partial_fallback if result else None

        order = sorted(range(n_docs), key=lambda i: (-scores[i], i))
        if isinstance(top_n, int) and top_n > 0:
            order = order[:top_n]
        results: list[dict[str, Any]] = []
        for idx in order:
            item: dict[str, Any] = {"index": idx, "relevance_score": scores[idx]}
            if return_documents:
                item["document"] = {"text": documents[idx]}
            results.append(item)

        usage: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if embedding_tokens:
            usage["embedding_tokens"] = embedding_tokens

        data: dict[str, Any] = {
            "model": model,
            "provider": provider_name,
            "strategy": strategy.name,
            "results": results,
            "usage": usage,
            "latency_ms": latency_ms,
            "truncated": truncated_documents > 0,
            "truncated_documents": truncated_documents,
            "cached_documents": cached_count,
            "degraded": False,
            "partial_fallback": partial_fallback,
            "attempts": attempts,
        }
        route_debug = {
            "raw_model": raw_model,
            "selected_provider": provider_name,
            "selected_model": model,
            "strategy": strategy.name,
            "fallback_chain": chain,
            "attempts": attempts,
        }
        log_event(
            logger,
            "rerank_success",
            request_id=ctx.request_id,
            stream=False,
            raw_model=raw_model,
            selected_provider=provider_name,
            selected_model=model,
            strategy=strategy.name,
            n_docs=n_docs,
            truncated_documents=truncated_documents,
            cached_documents=cached_count,
            partial_fallback=partial_fallback,
            latency_ms=latency_ms,
            attempts=attempts,
        )
        return provider_name, model, data, route_debug

    def _finish_without_winner(
        self,
        *,
        raw_model: str,
        chain: list[str],
        documents: list[str],
        top_n: Any,
        return_documents: bool,
        allow_degraded: bool,
        attempts: list[dict[str, Any]],
        latency_ms: int,
        truncated_documents: int,
        ctx: ProviderRequestContext,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        n_docs = len(documents)
        if allow_degraded:
            order = list(range(n_docs))
            if isinstance(top_n, int) and top_n > 0:
                order = order[:top_n]
            results: list[dict[str, Any]] = []
            for idx in order:
                item: dict[str, Any] = {"index": idx, "relevance_score": None}
                if return_documents:
                    item["document"] = {"text": documents[idx]}
                results.append(item)
            data: dict[str, Any] = {
                "model": "none",
                "provider": "none",
                "strategy": "none",
                "results": results,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "latency_ms": latency_ms,
                "truncated": truncated_documents > 0,
                "truncated_documents": truncated_documents,
                "cached_documents": 0,
                "degraded": True,
                "partial_fallback": None,
                "attempts": attempts,
            }
            route_debug = {
                "raw_model": raw_model,
                "selected_provider": "none",
                "selected_model": "none",
                "strategy": "none",
                "fallback_chain": chain,
                "attempts": attempts,
            }
            log_event(
                logger,
                "rerank_success",
                request_id=ctx.request_id,
                stream=False,
                raw_model=raw_model,
                selected_provider="none",
                strategy="none",
                degraded=True,
                n_docs=n_docs,
                truncated_documents=truncated_documents,
                cached_documents=0,
                latency_ms=latency_ms,
                attempts=attempts,
            )
            return "none", "none", data, route_debug

        budget_hit = any(a["outcome"] in {"rerank_timeout", "skipped_budget"} for a in attempts)
        if budget_hit:
            error = ProviderError(
                "rerank latency budget exceeded",
                status_code=504,
                code="rerank_budget_exceeded",
                retryable=True,
                details={"attempts": attempts},
            )
        else:
            error = ProviderError(
                "no rerank strategy available",
                status_code=503,
                code="rerank_unavailable",
                retryable=True,
                details={"attempts": attempts},
            )
        log_event(
            logger,
            "rerank_failed",
            request_id=ctx.request_id,
            stream=False,
            raw_model=raw_model,
            error_code=error.code,
            error_status=error.status_code,
            n_docs=n_docs,
            truncated_documents=truncated_documents,
            cached_documents=0,
            latency_ms=latency_ms,
            attempts=attempts,
        )
        raise error


def _attempt(strategy: str, outcome: str, t0: float) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "outcome": outcome,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }
