# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.2] - 2026-12-30

### Added
- `GUARD_LOG_ONLY_CATEGORIES`: listed content-guard categories are logged
  instead of blocked. A verdict with a further category still blocks; unknown
  names stop the startup. Default empty (no change in behaviour).

## [0.4.1] - 2026-12-30

### Added
- Per-key quotas in the policy file (`[quota.keys.*]`, matched by tenant,
  prefix, SHA-256 or environment variable), synced on startup and on reload
  without touching accumulated usage. Keys without an effective quota are
  logged as a warning.

### Changed
- The bundled Redis now persists usage counters and key settings (AOF plus
  snapshots), so a restart no longer resets budgets.
- Ollama: prompts that exceed the context window are rejected with HTTP 400
  (`context_length_exceeded`) instead of being silently truncated.
- Budget errors name the exhausted period (daily or monthly).
- Rerank: `bge-m3` scores are now on the scale of `bge-multilingual-gemma2`
  (calibration 0.526/0.052 instead of 0.478/0.02), so a fixed `min_score`
  behaves alike whether the vector cache is cold or warm. The `embedding`
  ranking order is unchanged.

## [0.4.0] - 2026-12-28

orkoprox is a self-hosted, OpenAI-compatible LLM gateway.

### Added
- OpenAI-compatible endpoints for chat (JSON and SSE), responses, embeddings,
  audio transcription, images, vision and rerank, plus Anthropic and Ollama
  compatibility endpoints.
- Tier and task aliases with fallback chains, provider cooldown, hedging and
  multi-provider failover.
- Per-key daily and monthly budgets with token weighting and cost tracking.
- Content guard, pluggable guard hooks, semantic cache and audit log.
- Separate admin plane with a built-in dashboard, Prometheus metrics, health
  probes and an optional Telegram alerter.
