<!-- AUDITED-2026-10-17 (orkoprox-befund-buendel-1016-3): Tiefen-Audit, Datei vollstaendig gelesen. -->
# Reranking (`POST /v1/rerank`)

orkoprox reranks with a **strategy chain under a latency budget**, not with a
single backend call. No EU provider offers a rerank endpoint (OVH and Mistral
return 404), so the chain uses what the provider *does* offer — embeddings and
chat models — and keeps the self-hosted cross-encoder only as an optional
last resort.

The request/response shape is Cohere/Jina-compatible: existing clients keep
working unchanged.

## Strategies

| Strategy | What it does | Typical latency (30 docs) | Notes |
|---|---|---|---|
| `embedding_hq` | Cosine between an *instructed* query embedding and document embeddings (`bge-multilingual-gemma2`) | ~0.3 s warm (p95 ~0.7 s) | Best measured quality. Runs only when the document vectors are (almost) all cached; otherwise it steps aside instantly (`cold_cache`) and warms the cache in the background. |
| `embedding` | Same with `bge-m3`, computes missing vectors synchronously | ~0.2–0.5 s cold | Fast and cheap; the cold-path workhorse. |
| `llm` | Listwise grading (0–3) of the top 12 documents by a provider chat model | ~2 s | Opt-in. Measured *not* better than `embedding_hq`. |
| `embedding_llm` | `embedding` over all documents, `llm` on the top 12 | ~2.7 s | Opt-in. Falls back to the embedding result (`partial_fallback`). |
| `cross_encoder` | Self-hosted TEI sidecar (`bge-reranker-v2-m3`, ONNX, CPU) | 0.45–0.9 s **per document** | Only if `RERANKER_ENABLED=true`. Not recommended on CPU-only hosts. |

Default chain: `RERANK_CHAIN=embedding_hq,embedding,cross_encoder`
(`cross_encoder` is skipped while `RERANKER_ENABLED=false`).

Every strategy returns one score per document in `[0, 1]`. Embedding
strategies calibrate cosine similarity per model with
`sigmoid((cos − center) / scale)` (values measured on a graded golden set), so
scores of the two embedding models are on a comparable scale: `0.5` is the
best separating threshold, `≥ 0.1` keeps practically all relevant documents.

## Caches

- **Document vector cache** (per process, LRU + TTL + byte budget):
  `(model, sha256(text)) → normalized float32 vector`. A warm request only
  embeds the query. `RERANK_VECTOR_CACHE_MAX_MB` (default 256, `0` = off),
  `RERANK_VECTOR_CACHE_TTL_S` (default 86400).
- **Background warm-up**: when `embedding_hq` is cold (more than
  `RERANK_EMBEDDING_HQ_MAX_COLD_DOCUMENTS` uncached documents, default 4 — a cold gemma2 document costs ~0.18 s), the
  missing documents are embedded in the background (deduplicated, at most
  `RERANK_WARMUP_CONCURRENCY` jobs, at most
  `RERANK_WARMUP_MAX_PENDING_DOCUMENTS` documents in flight). The current
  request is served by `embedding`; the next request on the same documents is
  served by `embedding_hq`.
- **Score cache** (per process): `(strategy config, query, document) → score`,
  `RERANK_CACHE_TTL_S` (900), `RERANK_CACHE_MAX_ENTRIES` (20000). Listwise
  strategies only hit on an identical document list.

## Provider calls

OVH accepts at most 25 inputs per embedding request. orkoprox splits the
missing documents into batches of `RERANK_EMBEDDING_BATCH` (default 12) that
run in parallel — measured on bge-m3, 30 × 480 tokens: p50 381 ms / max 401 ms
with 12er batches vs. 436 / 540 ms with 24er batches. A batch that is still
running after `RERANK_EMBEDDING_HEDGE_MS` (default 1000) is sent a second time
(hedged request); the first answer wins, the other is cancelled
(log `rerank_embedding_hedged`). This cuts the provider's latency tail, which
otherwise eats the whole budget (one cold request of 24 documents took 2.5 s
in the golden run without hedging).

## Measured (2026-10-16, OVH, local orkoprox, client timeout 4 s)

| | Before (CPU TEI sidecar, live) | After (default chain) |
|---|---|---|
| 5–30 docs × 120/480 tokens, 4 reps each | 15/32 HTTP 504; with a 4 s client timeout 27/32 failed; 30 × 480: 4/4 failed | 0/32 failed cold, 0/32 warm; p95 0.45 s cold / 0.69 s warm |
| Golden set (47 queries, pool ≤ 30) | — | 0/47 failed cold and warm; p95 0.58 s cold / 0.41 s warm |
| nDCG@5 / MRR@10 (45 graded queries) | fusion order without rerank: 0.915 / 0.924 | 0.978 / 0.989 |
| Cost per 1000 rerank requests | 0 € marginal (self-hosted, ~16 GiB RSS at warm-up) | ≈ €0.004 cold, ≈ €0.0003–0.0006 warm |

### Live (llm.true-code.de), measured 2026-10-17 after the rollout

Same request (30 documents × ~480 tokens, client timeout 4 s), run on the
production host:

| | Before rollout (CPU TEI sidecar) | After rollout (default chain, `RERANKER_ENABLED=false`) |
|---|---|---|
| Local, 6–8 repetitions | 6/6 client timeouts (4 s) | 8/8 HTTP 200, first 0.48 s, then ≤ 8 ms (score cache) |
| Public domain, 10 different queries | — | 10/10 HTTP 200, `embedding_hq`, first 0.36 s, then 0.04–0.05 s |

Roll-out and rollback steps: `deploy/oekotopia/LIVE_DEPLOY.md`.

## Latency budget

The whole chain runs under one budget: `max_latency_ms` from the request,
otherwise `RERANK_DEFAULT_BUDGET_MS` (2500), clamped to
`RERANK_MAX_BUDGET_MS` (30000). A strategy with fallbacks behind it gets 60 %
of the remaining budget; the last one gets the rest. A timeout is not an
upstream error (no cooldown); a real upstream error puts that strategy into
the provider cooldown so the next requests skip it.

Before any strategy runs, every document is cut to `max_doc_tokens`
(default `RERANK_MAX_DOC_TOKENS=512`, ~4 chars per token). Embedding
strategies get a **query-independent head cut** (the same document must give
the same text for every query, otherwise the vector cache never hits).
`llm` and `cross_encoder` get a **query-centred** cut: a quarter of the budget
keeps the head (title), the rest is the window with the most query terms — an
answer deep in a long chunk is not lost.

Clients should therefore send the stored chunk text unchanged (or cut it
query-independently): a client-side query-centred cut produces a different
text per query and defeats the vector cache.

## Request

```json
{
  "model": "rerank",
  "query": "…",
  "documents": ["…", "…"],
  "top_n": 5,
  "return_documents": false,
  "max_latency_ms": 2500,
  "max_doc_tokens": 512,
  "allow_degraded": false
}
```

- `model`: any name **without** the `rerank:` prefix (e.g. `rerank`,
  `default`, the legacy `bge-reranker-v2-m3`, Cohere/Jina model names) selects
  the configured chain. `rerank:<strategy>` pins one strategy
  (`rerank:embedding_hq`, `rerank:embedding`, `rerank:llm`,
  `rerank:embedding_llm`, `rerank:cross_encoder`); an unknown
  `rerank:<x>` → `400 rerank_unknown_strategy`.
- `documents`: at most `RERANK_MAX_DOCUMENTS` (200), else
  `400 rerank_too_many_documents`.
- `max_latency_ms`: 100–60000. `max_doc_tokens`: 16–2048.
- `allow_degraded`: if every strategy fails, return the input order with
  `relevance_score: null` and `degraded: true` instead of an error.

## Response (200)

```json
{
  "model": "bge-multilingual-gemma2",
  "provider": "ovh",
  "strategy": "embedding_hq",
  "results": [{"index": 3, "relevance_score": 0.93}, …],
  "usage": {"prompt_tokens": 42, "completion_tokens": 0, "total_tokens": 42, "embedding_tokens": 0},
  "latency_ms": 231,
  "truncated": true,
  "truncated_documents": 4,
  "cached_documents": 0,
  "degraded": false,
  "partial_fallback": null,
  "attempts": [{"strategy": "embedding_hq", "outcome": "ok", "latency_ms": 229}]
}
```

`attempts` lists every strategy that was tried, with its outcome (`ok`,
`cold_cache`, `rerank_timeout`, `skipped_budget`, `skipped_cooldown`, or an
error code). Headers: `X-Rerank-Strategy`, `X-Rerank-Latency-Ms`,
`X-Rerank-Degraded`.

## Errors — never a silent fallback

| Status | Code | When |
|---|---|---|
| 400 | `rerank_unknown_strategy` | `model` is `rerank:<unknown>` |
| 400 | `rerank_too_many_documents` | more than `RERANK_MAX_DOCUMENTS` documents |
| 503 | `reranker_disabled` | the chain is empty (all strategies disabled) |
| 503 | `rerank_unavailable` | every strategy failed for non-budget reasons |
| 504 | `rerank_budget_exceeded` | every strategy failed and the budget was involved |

Error bodies carry `details.attempts`. Clients should treat any non-200 as
"no rerank", keep their own fusion order, and **say so** in their logs/metrics.

## Client recommendations

- Send all candidates in **one** request (scores are calibrated, but a single
  request lets the chain and the caches work as designed).
- Client timeout ≥ `max_latency_ms` + 1 s network margin. With the default
  budget: send `max_latency_ms: 2500`, client timeout 4 s.
- Use `min_score` only as a tail cutter (`0.1` keeps practically every relevant
  document on the golden set); rank-based cut-offs (`top_n`) are more robust.

## TEI sidecar contract (`cross_encoder`)

Verified 2026-10-16 against the TEI OpenAPI spec v1.7.0
(`docs/openapi.json` at tag `v1.7.0` of huggingface/text-embeddings-inference,
the version of the `cpu-1.7` image): `POST /rerank` takes
`{"query": str, "texts": [str], "raw_scores": bool = false,
"return_text": bool = false, "truncate": bool = false,
"truncation_direction": "right"|"left"}` (required: `query`, `texts`) and
returns `[{"index": int, "score": float, "text"?: str}]`. Error statuses:
413 batch size (more than `--max-client-batch-size`, default 32 — hence
`RERANKER_MAX_CLIENT_BATCH=32`), 422 tokenization, 424 inference, 429
overloaded. orkoprox sends `truncate: true` and maps every sidecar error to
the chain (next strategy), never to a silent result.
Measured on a 4-core Haswell CPU (no AVX-512, like the production host): the
ONNX weights are ~4.5 GB and the warm-up peaks at ~16 GiB RSS — cap the
container (`mem_limit`, `--max-batch-tokens`) if you run it at all.
