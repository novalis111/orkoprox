# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
