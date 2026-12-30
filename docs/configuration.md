<!-- AUDITED-2026-12-29 (orkoprox-befund-buendel-1228-2): Tiefen-Audit, Datei vollstaendig gelesen. -->
# Configuration

All configuration is via environment variables. Copy `.env.example` to `.env`
and edit, or pass `-e` flags to `docker run`. Only the variables you set
override the built-in defaults.

## Server

| Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Listen address |
| `PORT` | `8091` | Listen port |
| `LOG_LEVEL` | `INFO` | Log level |
| `LOG_JSON` | `true` | Structured JSON logging |
| `ENVIRONMENT` | `development` | `production` enables boot validators |

## Authentication & headers

| Variable | Default | Description |
|---|---|---|
| `PROXY_AUTH_REQUIRED` | `true` | Require an API key on every request |
| `PROXY_API_KEYS` | _(required)_ | Comma-separated gateway keys (≥40 chars in prod) |
| `ADMIN_API_KEYS` | _(optional)_ | Admin-plane keys (`/v1/admin/*`, `/admin`). Empty = admin disabled |
| `BRAND_HEADER_PREFIX` | `X-Orkoprox` | Response-header namespace |

## Providers & routing

| Variable | Default | Description |
|---|---|---|
| `PRIMARY_PROVIDER` | `ovh` | Primary upstream provider |
| `OVH_API_KEY` | _(required)_ | API key for the primary provider |
| `OVH_BASE_URL` | _(provider URL)_ | OpenAI-compatible base URL of the provider |
| `FALLBACK_PROVIDERS` | `ovh` | Comma-separated fallback chain |
| `PRODUCTION_ALLOWED_PROVIDERS` | _(optional)_ | If set, only these providers may be primary in production |
| `MODEL_ALIAS_*` | _(see .env.example)_ | Map a tier/task alias to a `provider/model` |
| `OVH_CATALOG_LIVE_ENABLED` | `true` | Check the model list against the provider's live `/v1/models` (see below) |
| `OVH_CATALOG_TTL_SECONDS` | `300` | How long a fetched live model list is trusted |
| `OVH_CATALOG_TIMEOUT_SECONDS` | `4.0` | Timeout for the live model-list fetch |
| `OLLAMA_PROVIDER_ALIASES` | _(empty)_ | Extra provider prefixes routed to the local Ollama, comma-separated |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Root URL of the local Ollama server (native `/api/chat`; trailing `/v1` is stripped) |
| `OLLAMA_DEFAULT_MODEL` | `gemma4:12b` | Default model for local Ollama aliases (`local`, `classify`, `draft`) |
| `OLLAMA_NUM_CTX` | `8192` | Context window (`options.num_ctx`) sent on every `/api/chat` call so Ollama does not reload the preloaded model; prompts exceeding this window are rejected with HTTP 400 (`context_length_exceeded`) instead of being silently truncated |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | Upstream timeout of the local Ollama when it is the last candidate in the chain |
| `OLLAMA_FALLBACK_TIMEOUT_SECONDS` | `20` | Time budget for Ollama while a fallback provider still follows in the chain (`0` = off) |
| `OLLAMA_COOLDOWN_SECONDS` | `60` | Cooldown for Ollama (all aliases) after a timeout or network error |

### Live model catalog & retired models

`GET /v1/models` only lists models the provider currently serves. orkoprox
fetches the provider's live list (cached for `OVH_CATALOG_TTL_SECONDS`) and the
response carries an `orkoprox_catalog` object plus the headers
`X-Orkoprox-Catalog-Status` (`live` / `stale` / `unverified`) and
`X-Orkoprox-Catalog-Age-Seconds`. If the provider is unreachable the last known
list is served as `stale` with its age; an empty answer is never reported as OK.
Aliases whose target has disappeared are reported under `unavailable_aliases`.

A model the provider has retired is not answered with a 404: requests for it are
redirected to a documented successor (`OVH_DEPRECATED_MODELS` in
`app/providers/ovh_catalog.py`) and the response carries
`X-Orkoprox-Model-Deprecated: <requested>; successor=<new>; since=<date>`.

`scripts/ovh_modell_drift.py` compares the live list against the price table,
the alias map and the retired-model table, and probes the aliases (exit 0 =
clean, 1 = drift, 3 = not verifiable). Run it from cron or a timer. Optional
integrations are off unless configured, and the script says when it skips one:

| Variable | Argument | Description |
|---|---|---|
| `ORKOPROX_URL` | `--orkoprox-url` | Gateway to probe |
| `ORKOPROX_API_KEY` | `--key-env` | Client key for the probes |
| `ORKOPROX_DRIFT_CHEATSHEET` | `--cheatsheet` | Markdown model table to compare with (table under a `## Vollstaendige Modellliste` heading) |
| `ORKOPROX_DRIFT_REPORT_CMD` | `--report-cmd` | Executable called by `--melden` as `CMD warn ovh-drift <text>` |
| `ORKOPROX_DRIFT_BUMP_CMD` | `--bump-cmd` | Executable called by `--bump` after a complete clean run |
| `ORKOPROX_DRIFT_BUMP_ID` | `--bump-id` | Argument passed to the bump command |

### Hanging local Ollama

`classify` / `draft` / `local` run on the local Ollama first (`FALLBACK_PROVIDERS_*=ollama,ovh`).
An Ollama that accepts connections but never answers (model not loading, GPU busy)
used to block each request for `OLLAMA_TIMEOUT_SECONDS` times the retry count.
While a fallback follows in the chain, Ollama now gets only
`OLLAMA_FALLBACK_TIMEOUT_SECONDS` (no timeout retries; for streams the wait for
the first chunk), then the request goes to OVH. After such a timeout Ollama is
skipped for `OLLAMA_COOLDOWN_SECONDS` for every alias. An Ollama that is the last
candidate keeps the long timeout.

## Limits, budgets & guardrails

| Variable | Default | Description |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `0` | Per-key request rate limit (0 = off) |
| `RATE_LIMIT_BURST` | `0` | Burst allowance on top of the rate |
| `RATE_LIMIT_CONCURRENCY` | `0` | Per-key in-flight request limit (0 = off) |
| `BUDGET_DEGRADE_ALIAS` | _(optional)_ | On budget exhaustion, downgrade to this alias instead of 429 |
| `ESCALATION_TRIGGER_MODEL` | `auto` | Model name that triggers the escalation cascade |
| `ESCALATION_CASCADE` | _(optional)_ | Comma-separated tiers to walk (e.g. `low,chat,xhigh`) |

## Cache, hooks & guard

| Variable | Default | Description |
|---|---|---|
| `SEMANTIC_CACHE_ENABLED` | `false` | Embedding-keyed response cache |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | Cosine threshold for a cache hit |
| `SEMANTIC_CACHE_MAX_ENTRIES` | `1000` | LRU cap |
| `SEMANTIC_CACHE_TTL_SECONDS` | `3600` | Entry TTL (0 = no expiry) |
| `GUARD_HOOKS` | _(optional)_ | Pre/post hooks, e.g. `pii_redact,ai_act_tag` |
| `GUARD_ENABLED` | `true` | Content-moderation pre/post filter |
| `GUARD_LOG_ONLY_CATEGORIES` | _(empty)_ | Guard categories that are logged instead of blocked (pre, post, streaming), e.g. `Violent`. A verdict with any further category still blocks. Unknown names stop the startup. Known: `Violent`, `Non-violent Illegal Acts`, `Sexual Content`, `Sexual Content or Sexual Acts`, `PII`, `Suicide & Self-Harm`, `Unethical Acts`, `Politically Sensitive Topics`, `Copyright Violation`, `Jailbreak` |
| `GUARD_PRE_SKIP_USE_CASES` | `mode_classify,intent_classify,plan_repair` | `X-Use-Case` values that skip the pre-guard only (the post-guard still runs) |

## Reranking (`/v1/rerank`)

See [Reranking](rerank.md) for the contract, strategies and measurements.

| Variable | Default | Description |
|---|---|---|
| `RERANK_CHAIN` | `embedding_hq,embedding,cross_encoder` | Ordered strategy chain (`embedding_hq`, `embedding`, `llm`, `embedding_llm`, `cross_encoder`) |
| `RERANK_DEFAULT_BUDGET_MS` | `2500` | Latency budget when the client sends no `max_latency_ms` |
| `RERANK_MAX_BUDGET_MS` | `30000` | Upper clamp for client budgets |
| `RERANK_MAX_DOCUMENTS` | `200` | More documents → `400 rerank_too_many_documents` |
| `RERANK_MAX_DOC_TOKENS` | `512` | Query-centred cut per document (client: `max_doc_tokens`) |
| `RERANK_EMBEDDING_MODEL` | `bge-m3` | Provider embedding model of `embedding` |
| `RERANK_EMBEDDING_HQ_MODEL` | `bge-multilingual-gemma2` | Provider embedding model of `embedding_hq` |
| `RERANK_EMBEDDING_HQ_MAX_COLD_DOCUMENTS` | `4` | `embedding_hq` embeds at most this many uncached documents inline; more → `cold_cache` + background warm-up |
| `RERANK_EMBEDDING_BATCH` | `12` | Inputs per embedding request (batches run in parallel; OVH maximum is 25) |
| `RERANK_EMBEDDING_HEDGE_MS` | `1000` | Hedged request: a batch still running after this many ms is sent a second time, the first answer wins (`0` = off) |
| `RERANK_VECTOR_CACHE_MAX_MB` | `256` | Document-vector cache budget (0 = off) |
| `RERANK_VECTOR_CACHE_TTL_S` | `86400` | Document-vector TTL |
| `RERANK_WARMUP_ENABLED` | `true` | Background warm-up for `embedding_hq` |
| `RERANK_WARMUP_CONCURRENCY` | `2` | Parallel warm-up jobs |
| `RERANK_WARMUP_MAX_PENDING_DOCUMENTS` | `2000` | Warm-up documents in flight (beyond: skipped, logged) |
| `RERANK_LLM_MODEL` | `Mistral-Small-3.2-24B-Instruct-2506` | Chat model of `llm` / `embedding_llm` |
| `RERANK_LLM_MAX_DOCUMENTS` | `12` | Listwise pool size |
| `RERANK_LLM_DOC_TOKENS` | `120` | Tokens per document in the listwise prompt |
| `RERANK_LLM_GRADE_SCORES` | `0.02,0.25,0.6,0.95` | Grade 0–3 → score |
| `RERANK_CACHE_TTL_S` | `900` | Score-cache TTL (0 = off) |
| `RERANK_CACHE_MAX_ENTRIES` | `20000` | Score-cache LRU cap |
| `RERANKER_ENABLED` | `false` | Enable the `cross_encoder` strategy (TEI sidecar) |
| `RERANKER_BASE_URL` | `http://reranker:80` | TEI sidecar URL |
| `RERANKER_TIMEOUT_S` | `30` | Upper bound per sidecar call (the chain budget usually binds first) |
| `RERANKER_MAX_CLIENT_BATCH` | `32` | Documents per TEI request (TEI `--max-client-batch-size`) |

## Storage & observability

| Variable | Default | Description |
|---|---|---|
| `REDIS_URL` | _(optional)_ | Redis for shared metering. Empty = in-process fallback. In `docker-compose.yml`, Redis runs with AOF + RDB persistence (`--appendonly yes --save 60 1`) on `redis-data:/data` so usage counters survive restarts; an ephemeral Redis (`appendonly=no`, `save=""`) triggers a startup warning |
| `POLICY_FILE` | _(optional)_ | TOML policy file (aliases + limits + quotas), hot-reloadable. On startup and reload, `[quota.default]` and `[quota.keys.*]` are synced to `metering:config:*` for `PROXY_API_KEYS` without resetting usage counters; keys without an effective quota emit startup and request-time warnings |
| `AUDIT_LOG_ENABLED` | `false` | Append-only audit log (key prefixes only) |
| `METRICS_ENABLED` | `true` | Expose `/metrics` (Prometheus); admin plane, needs a key from `ADMIN_API_KEYS` |
| `PROXY_METRICS_API_KEY` | _(optional)_ | Alerter only: admin key it sends to `/metrics` (`scripts/alerter.py`) |
| `ALERT_TELEGRAM_BOT_TOKEN` | _(optional)_ | Telegram alerting |

See `.env.example` in the repository for the complete list.
