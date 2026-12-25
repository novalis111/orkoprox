# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.5] - 2026-12-25

### Changed
- The Docker image installs the dependency versions pinned in `uv.lock` (hash-checked)
  instead of resolving the newest ones at build time.

### Added
- **Oversized input images are downscaled by the proxy** (chat completions and
  `/v1/vision`). OVH rejects images above 40 megapixels for qwen3-vl. Limit per model in
  `IMAGE_MAX_PIXELS`, EXIF rotation preserved, images within the limit pass through
  unchanged. Above `IMAGE_HARD_MAX_PIXELS` (120 MP): 413 without decoding; unreadable
  data: 400 `invalid_image`. http(s) image URLs are not fetched. New dependency: Pillow.

### Changed
- **Alias `ocr` now resolves to `qwen3-vl-30b-a3b`** (was Mistral-Small-3.2). Mistral
  returned all-null fields or `[unleserlich]` for readable images in 5 of 25 calls,
  qwen3-vl in 0 of 25. About 1.6x cost per call, quota weight 1.87x, context 32k
  instead of 131k: requests above 32k tokens are rejected upstream. Override with
  `MODEL_ALIAS_OCR` to go back.
- **Alias `vision` and `/v1/vision` now use `qwen3-vl-30b-a3b` too.** Mistral-Small-3.2
  described readable images as "pixels/noise" with no text in 5 of 15 calls. Same cost,
  quota and context notes as `ocr`. To go back set both `MODEL_ALIAS_VISION` and
  `OVH_VISION_MODEL`.
- `/v1/vision` output budget raised from 1024 to 4096 tokens; dense receipts were cut
  off mid-JSON.

## [0.3.4] - 2026-12-15

### Fixed
- **Mistral image backend works without agents.** `mistral_lp` created an agent via
  `POST /agents`, which the production organization may not do (HTTP 403, code 3000:
  "Creating agents is not available for this organization"). The 403 was not a fallback
  status, so the chain aborted and `eu_image` was never tried. Now: `POST /v1/conversations`
  directly with `model` + `tools:[{"type":"image_generation"}]` (no agent, no cache). The
  image is read from `tool_file` chunks, else from the `tool.execution` output
  (`info.result` JSON `{"url": ...}`), else from a Markdown image URL in the content
  string (the signed blob URL is fetched without the Mistral key).
- **403 is a fallback status** (access/feature blocked for this key): the chain continues
  with the next backend; if none is left the client gets 503 `image_generation_unavailable`
  with every reason, never a silent "no image".
- The Mistral response `usage` (tokens, `connectors.image_generation`) now lands in the
  images response (`usage`); it was always `{}`.

## [0.3.3] - 2026-12-14

### Security
- **`/metrics` and `/metrics/provider-usage` require authentication.** Both were open
  without any key. They are now on the admin plane (same mechanism as `/v1/admin/*`):
  `ADMIN_API_KEYS` key as `X-API-Key` or `Authorization: Bearer`; no key -> 401, data-plane
  key -> 403, no `ADMIN_API_KEYS` configured -> 403 (off, never open).
  **Rollout:** every scraper must send an admin key. Prometheus: `authorization:` block (see
  `docs/security.md`). The bundled alerter reads it from the new env `PROXY_METRICS_API_KEY`
  (a 401/403 from `/metrics` is logged, the fallback-rate check is then not measurable).
- **No key material in metrics.** `llm_proxy_per_key_requests_total` used the first 8
  characters of the API key as label `api_key`. It is now `key_ref="k_<sha256[:8]>"`
  (stable, not reversible). The store keeps only the `key_ref`, so `/admin/stats`
  (`per_key_requests`) no longer returns full keys either. Dashboards/alerts on the old
  label `api_key` must switch to `key_ref`.

## [0.3.2] - 2026-12-14

### Changed
- **Post-guard fallback chain.** `Qwen3Guard-Gen-8B` now gets 4 s (`GUARD_POST_TIMEOUT_S`,
  was 3 s); on timeout or error the post-guard re-checks with `Qwen3Guard-Gen-0.6B`
  (`GUARD_POST_FALLBACK_MODEL`, own limit `GUARD_POST_FALLBACK_TIMEOUT_S` = 2 s). Only if the
  fallback fails too does fail-open apply (`guard_unavailable`) as before. Empty
  `GUARD_POST_FALLBACK_MODEL` disables the fallback. Measured 2026-12-14: with 8B and 3 s,
  57 % of post-checks on a live instance timed out and passed unfiltered; 8B directly at
  OVH p50 3.2 s, p99 39 s; 0.6B p99 0.3 s. Worst case post-guard: 4 s + 2 s.
- The verdict carries the model that judged: `model` (plus `fallback_from`) in the guard
  audit, response headers `X-<prefix>-Guard-Post-Model` / `-Guard-Post-Fallback-From`
  (non-stream).
- Guard calls use a generous token budget (`max_tokens` 512, was 50) and stop on the
  `Refusal` line; parsing only needs `Safety` + `Categories` (checked against real
  Qwen3Guard answers).

### Added
- Guard visibility: `llm_proxy_guard_checks_total{stage,model,outcome}` (ok, timeout,
  error, fallback) and histogram `llm_proxy_guard_latency_ms` on `/metrics`; every guard
  timeout logs a warning `Guard-<Pre|Post> <model> TIMEOUT nach N ms (Limit X s, …)`,
  a used fallback logs `Guard-Post Fallback: …`.

### Security
- Dockerfile: `apt-get upgrade` in the runtime stage. Trivy (HIGH/CRITICAL, fixed only)
  0 instead of 9 (glibc, openssl, zstd were not yet in the upstream python image).

## [0.3.1] - 2026-12-14

### Security
- Base image `python:3.12-slim` re-pinned to a current digest. The pin from
  2026-06-11 carried 59 fixed HIGH/CRITICAL Debian CVEs (openssl, zlib, perl,
  util-linux, sqlite, ...); the CI Trivy image scan was red because of it.

### Fixed
- Release workflow: SBOM step no longer uploads to the release itself
  (`upload-release-assets: false`); its API re-download failed with 404 in v0.3.0.
  The following step still attaches `orkoprox-sbom.spdx.json`.
- **Post-guard no longer skipped by the use-case bypass** (G-GUARD-LAYER). An
  `X-Use-Case` from `guard_pre_skip_use_cases` (since 0.3.0 incl. `avi_chat`,
  `avi_intent_classify`) skipped the output filter too, non-stream and stream.
  Pre- and post-guard now decide separately: the use-case bypass skips only the
  pre-guard; `guard_enabled=false` and the key bypass (`X-Skip-Content-Guard` +
  key in `guard_bypass_keys`) still skip both.

## [0.3.0] - 2026-12-14

### Changed
- Alias `low` and price aliases `low`/`classify` now point to
  `Mistral-Small-3.2-24B-Instruct-2506`; `Mistral-Nemo-Instruct-2407` (removed by OVH,
  alias `low` answered HTTP 502 on 2026-12-14) moved to the retired list. Ten new OVH
  models added to the price table.
- `scripts/ovh_modell_drift.py`: new `--preis-stichtag` (date for announced prices). Tests pin
  it; ten tests had silently turned red on 2026-12-10 because they used the real date.

### Added
- **Runtime fallback when an OVH model disappears** — OVH removes models without notice.
  On the request path the router now checks the verified live catalog (`OvhLiveCatalog`,
  TTL cache) and, if the resolved OVH model is gone, switches to the first living candidate:
  the route's `MODEL_ALIAS_FALLBACK_<TIER>`, then `medium`, then `reason`. The switch is
  visible (`x-orkoprox-model-deprecated` header, log line). Without a verified catalog
  nothing is rerouted. `/v1/models` keeps reporting the dead target under
  `unavailable_aliases`.
- **Image backend chain with EU replacement for the SDXL end-of-life** — OVH retires
  `stable-diffusion-xl-base-v10` on 2027-02-10 without an image successor. The `image`
  alias now walks `IMAGE_BACKEND_CHAIN` (`ovh,mistral_lp,eu_image`): Mistral's agents
  `image_generation` tool (reuses `MISTRAL_LP_API_KEY`) or any EU-hosted OpenAI-compatible
  `/images/generations` endpoint (`IMAGE_EU_*`) takes over on 404/429/5xx/timeout of the
  previous backend — never on client errors, never for an explicitly named model. Responses
  carry `X-Orkoprox-Image-Provider` and, after a failover, `X-Orkoprox-Image-Fallback`.
- **Hedging against upstream hangs** — OVH answers in ~0.4 s (p50) but ~4 % of
  requests hang 16-68 s (max 267 s). A hanging chat request now gets a twin after
  `PROVIDER_HEDGE_AFTER_SECONDS` (non-stream: scaled by `max_tokens`, so healthy long
  answers and reasoning budgets never get one) or, for streams, when the first chunk
  is missing after `PROVIDER_STREAM_HEDGE_AFTER_SECONDS`; the first answer wins, the
  other is cancelled (log event `provider_hedged`). A timeout that used up the whole
  provider budget is no longer retried (was 3 x 120 s). Local Ollama is excluded.
- **Gate catalog (pre-push)** — `.githooks/pre-push` is the single gate list
  (`scripts/gates/check_ruff.sh`, `check_pyright.sh`, `check_pytest.sh`, exit 0/1/3,
  rc 3 = cannot check, never green); `make hooks` activates it, `make gates` runs it.
  `scripts/lib/gate_extract.py` reads the hook with a set cross-check (strict extraction vs.
  loose count of `scripts/gates/check_` lines) so wave-branch gate runs cannot silently miss a gate.
- **Honest model catalog** — `GET /v1/models` is checked against the provider's
  live model list (TTL cache, `OVH_CATALOG_*`); the response reports
  `orkoprox_catalog` (status `live`/`stale`/`unverified`, age, unavailable
  aliases) and `X-Orkoprox-Catalog-*` headers. Never an empty list reported as OK.
- **Retired models redirect instead of 404** — Qwen3-32B, Llama-3.1-8B-Instruct,
  Mistral-7B-Instruct-v0.3 and Qwen3-Coder-30B-A3B-Instruct are answered by a
  successor with `X-Orkoprox-Model-Deprecated` (chat, streaming and `/v1/responses`).
- **Drift watch** — `scripts/ovh_modell_drift.py` (exit 0/1/3, `--fix-vorschlag`)
  plus a daily systemd user timer in `deploy/systemd/`.

### Fixed
- **Rerank strategy chain rolled out on llm.true-code.de** — production was still
  on the CPU TEI sidecar (30 documents: 6/6 client timeouts at 4 s). Now
  `embedding_hq`/`embedding` with `RERANKER_ENABLED=false`: 18/18 requests HTTP
  200, 0.04–0.5 s. `deploy/oekotopia/LIVE_DEPLOY.md` documents the real live
  layout (`docker-compose.yml`, port 8091) and rollback.
- **Hanging local Ollama no longer blocks `classify`/`draft`/`local`** — with a
  fallback provider behind it, Ollama gets a short time budget
  (`OLLAMA_FALLBACK_TIMEOUT_SECONDS`, default 20 s, no timeout retries, first-chunk
  limit for streams) and is skipped for `OLLAMA_COOLDOWN_SECONDS` (60 s) for all
  aliases after a timeout; previously up to 3 × 300 s passed before OVH was asked.

### Changed
- `reason_mid` now points to `gpt-oss-120b` (the former Qwen3-32B is retired);
  `chat_template_kwargs` is stripped for OVH (the endpoint rejects it with 400);
  Qwen3.x thinking models get a generous `max_tokens` floor.

## [0.2.0]

Provider passthrough, reasoning-model handling, cross-provider failover, and the
Responses API.

### Added
- **Provider passthrough** — a prefixed raw model name (`ovh/<model>`) is now
  forwarded verbatim to the provider even when it has no alias entry, the way
  OpenAI/OpenRouter let you name any served model. Metering falls back to a
  neutral token weight when the model has no price entry yet, so a new upstream
  model never gets rejected or (worse) silently downgraded.
- **Reasoning-model token floor** — recognized thinking models (gpt-oss,
  o-series, r1, large Qwen MoE) get `max_tokens` raised to a per-model floor so
  reasoning tokens don't eat the whole budget and truncate the answer. Generous
  headroom, never caps a larger client value. Configurable via
  `REASONING_MIN_TOKENS`; per-model floors for the big Qwen3.5/3.6 MoE reasoners.
- **`POST /v1/responses`** — OpenAI Responses API endpoint with tool calls,
  streaming, and server-side state.
- **Cross-provider failover** — a tier can fall back to a different
  *provider*+model (not just a different model on the same provider), with
  provider-correct cost accounting on the fallback path.
- **Ollama (local-first) provider** — route to a local Ollama instance as a
  primary or fallback backend, for on-box inference without a cloud round-trip.
- **`Settings.model_alias_map`** — single source of truth for every built-in
  alias → `provider/model` target. The router and `GET /v1/models` now both
  consume it, so the advertised model list never drifts from what is routable.
- Docker Compose **profiles** for the optional sidecars: `whisper-sidecar` and
  `reranker-sidecar`. A plain `docker compose up` now starts only `redis` +
  `proxy` and never pulls the heavy sidecar images unasked.

### Changed
- **`GET /v1/models` now advertises all 22 built-in aliases** (previously 12).
  `vision_x`, `embed`, `voice`, `voice_hq`, `image`, `reason_lite`,
  `reason_mid`, `long_context`, `report_premium`, `report_structure` were
  routable but unlisted — clients can now discover them.
- **`RERANKER_ENABLED` now defaults to `false`** (was `true`). The TEI reranker
  sidecar is a ~2.3 GB opt-in; with it off, `/v1/rerank` returns a clean 503
  instead of dialing a sidecar that was never started. No EU provider exposes a
  rerank endpoint (OVH + Mistral return 404), so the self-hosted sidecar stays
  the only compliance-friendly option — just opt-in now.
- Documented that ASR/transcription routes to the provider's audio endpoint
  (e.g. OVH `whisper-large-v3`) — the Whisper sidecar is not required.

## [0.1.2]

Custom providers + dashboard smoke test (see entries below).

### Added
- **Custom OpenAI-compatible providers** via `CUSTOM_PROVIDERS` (JSON): register
  any number of additional backends — Baseten, Groq, Together, … — without a code
  change. Usable in `PRIMARY_PROVIDER`, `FALLBACK_PROVIDERS`, and as a model-alias
  prefix (`baseten/<model>`), exactly like the built-in providers.
- **Dashboard smoke test**: a one-click "ask the switchboard" panel in `/admin`
  that fires one real completion through routing → provider → model and shows the
  answer, provider, model, latency and token usage. Empty prompt → the model tells
  a one-liner about being a proxied LLM. Admin-plane only.

## [0.1.1]

Hardening release — no breaking changes.

### Security
- Data-plane API-key validation now uses a constant-time comparison
  (`hmac.compare_digest`) instead of plain set membership, matching the admin
  plane and removing a key-timing side channel.
- Added a request body-size limit (`MAX_REQUEST_BODY_BYTES`, default 10 MiB)
  returning `413` before oversized payloads are buffered.

### Changed
- All GitHub Actions are now pinned to commit SHAs (with version comments) in
  both CI and release workflows, closing a supply-chain path to the signing /
  registry tokens.
- The Docker base image is pinned to a digest for reproducible builds.
- CI now runs a Trivy filesystem + config + secret scan in addition to the
  image scan.

### Docs
- SECURITY.md: guidance to use file-mounted secrets over plain env vars for
  provider keys, plus notes on the body-size cap and cosign verification.

## [0.1.0]

Initial public release of **orkoprox** — an OpenAI-compatible, self-hosted LLM
gateway. Secure by default, one container.

### Added
- OpenAI-compatible endpoints: `/v1/chat/completions` (JSON + SSE streaming,
  tool calls, vision), `/v1/embeddings`, `/v1/audio/transcriptions`,
  `/v1/images/generations`, `/v1/rerank`, `/v1/models`.
- Tier/task alias routing (`chat`, `reason`, `vision`, `xhigh`, …) with
  fallback chains and provider cooldown.
- Per-key quotas: daily and monthly budgets, token weighting, EUR/USD cost
  tracking, and quota-status response headers.
- **Admin / data-plane separation** (`ADMIN_API_KEYS`): admin endpoints are
  strictly separate from data-plane keys; secure by default (disabled if unset).
- **Per-key rate + concurrency limiting** and an **append-only audit log**
  (key prefixes only, never prompt content).
- **Zero-config mode**: metering/quotas work without Redis (in-process fallback).
- **Declarative TOML policy** (`POLICY_FILE`) with hot-reload via the admin API.
- **Budget guardrails with graceful degrade** and a **server-side escalation
  cascade** (`model="auto"`).
- **Drop-in compatibility endpoints**: Anthropic (`/v1/messages`) and Ollama
  (`/api/chat`).
- **Semantic response cache** (optional, embedding-keyed, off by default).
- **Pluggable guard hooks** (PII redaction, EU-AI-Act tagging, custom hooks).
- Content-moderation guard (configurable pre/post filter, fail-open option).
- Provider quirk repair (reasoning→content lifting, empty-content handling,
  retry/backoff).
- **Built-in admin dashboard** at `/admin` (no Grafana required).
- Prometheus `/metrics`, health/readiness probes, deep health check, optional
  Telegram alerter.
- Configurable response-header namespace via `BRAND_HEADER_PREFIX`.
- Optional production provider allowlist via `PRODUCTION_ALLOWED_PROVIDERS`.
- Public CI (ruff + pyright + pytest + docker build + Trivy scan), multi-arch
  release images (amd64 + arm64) to GHCR with cosign signing and an SBOM.
