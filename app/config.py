# AUDITED-PARTIAL-2026-11-27 (orkoprox-befund-buendel-1127-2): nur Alias-/Vision-/Image-Abschnitte und Chain-Property geprueft.
from __future__ import annotations

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.image_limits import parse_model_pixel_limits
from app.providers.base import ProviderCapabilities
from app.providers.capability_matrix import parse_capability_overrides
from app.services.content_moderation import (
    GUARD_POST_FALLBACK_MODEL_DEFAULT,
    GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S,
    GUARD_POST_TIMEOUT_DEFAULT_S,
    GUARD_PRE_TIMEOUT_DEFAULT_S,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    host: str = "0.0.0.0"
    port: int = 8091
    log_level: str = "INFO"
    log_json: bool = True
    log_file: str = "/tmp/orkoprox.log"
    environment: str = "development"

    # Response-header namespace for usage/quota/guard metadata. All
    # gateway-emitted headers follow the pattern ``{BRAND_HEADER_PREFIX}-<field>``
    # (e.g. ``X-Orkoprox-Usage-Pct``). Override per deployment/tenant to namespace
    # the gateway behind your own brand without touching code.
    brand_header_prefix: str = "X-Orkoprox"

    proxy_auth_required: bool = True
    proxy_api_keys: str = ""
    production_min_api_key_length: int = 40

    # Reject request bodies larger than this (bytes) with HTTP 413 before they
    # are read into memory — guards against a tenant exhausting RAM ahead of the
    # upstream call. Default 10 MiB covers large chat/embeddings payloads.
    # Set to 0 to disable the check.
    max_request_body_bytes: int = 10 * 1024 * 1024

    # ── Admin plane (strictly separate from the data plane) ────────────────
    # Keys that may call /v1/admin/* (key management, tenant usage). These are
    # NOT accepted on data-plane (/v1/chat, …) requests, and data-plane keys are
    # NEVER accepted on the admin plane — a data key can never manage keys.
    # Secure by default: if empty, the admin endpoints are disabled (403), not
    # open. Comma-separated.
    admin_api_keys: str = ""

    # ── Per-key request rate limiting ──────────────────────────────────────
    # Token quotas alone don't protect against burst/DoS. These cap request
    # rate and in-flight concurrency per API key. 0 = unlimited (disabled).
    rate_limit_per_minute: int = 0
    rate_limit_concurrency: int = 0
    # Burst allowance on top of the per-minute rate (token-bucket capacity).
    rate_limit_burst: int = 0

    # ── Audit log (append-only) ────────────────────────────────────────────
    # Records who/when/which-key-prefix/which-model/cost. NEVER the full key and
    # NEVER prompt content (privacy by default — request bodies are not logged).
    audit_log_enabled: bool = False
    audit_log_path: str = "/tmp/orkoprox-audit.jsonl"

    # ── Budget guardrails: graceful degrade (F4) ──────────────────────────
    # When a key exhausts its budget, the default behaviour is a hard 429. If
    # BUDGET_DEGRADE_ALIAS is set (e.g. "low"), the request is instead routed to
    # that cheaper alias so the caller keeps working instead of failing — the
    # response carries a {prefix}-Budget-Degraded header so clients can tell.
    budget_degrade_alias: str = ""

    # ── Server-side escalation cascade (F8) ────────────────────────────────
    # A request with model == ESCALATION_TRIGGER_MODEL walks ESCALATION_CASCADE
    # tier by tier: the gateway tries each alias in order and stops at the first
    # that returns a usable answer. Lets one request escalate by complexity /
    # on failure without the client orchestrating it.
    escalation_trigger_model: str = "auto"
    escalation_cascade: str = ""

    # ── Semantic cache (F3, optional, off by default) ──────────────────────
    # Caches chat responses keyed by an embedding of the request, so a
    # semantically similar prompt is served from cache instead of the provider.
    # Off by default — one flag turns it on. Local + ephemeral (in-process).
    semantic_cache_enabled: bool = False
    # Cosine-similarity threshold for a cache hit (0..1; higher = stricter).
    semantic_cache_threshold: float = 0.95
    # Max number of cached entries (LRU-evicted beyond this).
    semantic_cache_max_entries: int = 1000
    # Entry time-to-live in seconds (0 = no expiry).
    semantic_cache_ttl_seconds: int = 3600

    # ── Pluggable guard hooks (F6, optional) ───────────────────────────────
    # Comma-separated list of built-in or dotted-path pre/post request hooks
    # (PII redaction, content policy, EU-AI-Act tagging). Empty = none.
    # Built-in names: "pii_redact", "ai_act_tag". See app/hooks.py.
    guard_hooks: str = ""

    # ── Declarative policy file (TOML, optional, hot-reloaded) ─────────────
    # Point this at an orkoprox.toml to set routing aliases + limits + quota
    # defaults in one versionable file instead of many env vars. Empty = pure
    # env config (default). See app/policy.py for the schema.
    policy_file: str = ""

    # Provider selection. The default ships with a single OpenAI-compatible
    # upstream ("ovh"); add your own providers via env (see PROVIDERS docs).
    # `stub` is an internal test placeholder, never a real provider.
    primary_provider: str = "ovh"
    default_provider: str = "ovh"
    fallback_providers: str = "ovh"
    fallback_providers_default: str = "ovh"
    fallback_providers_xhigh: str = "ovh"
    fallback_providers_high: str = "ovh"
    fallback_providers_medium: str = "ovh"
    fallback_providers_low: str = "ovh"

    request_timeout_seconds: int = 120
    provider_max_retries: int = 2
    # Hedging gegen den Upstream-Latenz-Tail (Befund orkoprox-ovh-haenger-timeout-
    # retry-1107): OVH antwortet p50 ~0,4 s, haengt aber bei ~4 % der Anfragen
    # 16-68 s (max 267 s). Statt bis zum Timeout zu warten, geht derselbe
    # Request nach so vielen Sekunden ein zweites Mal raus (erste Antwort
    # gewinnt, der Rest wird abgebrochen). 0 = aus. Nicht-Stream-Chat:
    # Wartezeit = max(provider_hedge_after_seconds, max_tokens / provider_hedge_
    # min_tokens_per_second), damit eine lange, aber gesunde Antwort keinen
    # Zwilling bekommt; ohne max_tokens zaehlt provider_hedge_default_output_tokens.
    provider_hedge_after_seconds: float = 15.0
    provider_hedge_min_tokens_per_second: float = 40.0
    provider_hedge_default_output_tokens: int = 1024
    # Streams: Wartezeit auf den ERSTEN Chunk, danach zweiter Stream. Gesunde
    # Streams liefern den ersten Chunk in Sekundenbruchteilen; ein Stream laeuft
    # nach dem ersten Chunk unbegrenzt weiter. 0 = aus.
    provider_stream_hedge_after_seconds: float = 8.0
    provider_retry_backoff_seconds: float = 0.5
    # Cap fuer exponentielles Backoff. Ohne cap waechst sleep auf
    # base * 2**attempt (bei attempts=5 + base=1s → 32s) und kann
    # uvicorn-Worker-Timeout ueberhitzen + Cascade-Latency erzeugen.
    # 5.0s ist Sweet-Spot: lang genug fuer kurze Provider-Hickups,
    # kurz genug um Request-Lifecycle nicht zu reissen.
    provider_retry_backoff_cap_seconds: float = 5.0
    # Cooldown after a provider error. In a single-provider setup there is no
    # failover target, so a long cooldown just surfaces 502s to every client
    # without benefit. 5s is the sweet spot: short enough for fast recovery,
    # long enough to avoid a retry-storm against a genuinely-down provider.
    # Rate-limit (HTTP 429) cooldown stays at 300s to protect quota budgets.
    provider_cooldown_seconds: int = 5
    provider_cooldown_seconds_ocr: int = 5
    provider_cooldown_seconds_rate_limited: int = 300

    upstream_forward_headers: str = "x-entitlements,x-quota-tier,x-org-id,x-user-id"

    # OVH AI Endpoints — default OpenAI-compatible upstream (EU data centres).
    # Set OVH_API_KEY (Bearer token) and optionally override OVH_BASE_URL.
    # Token pricing is derived from app/providers/ovh_pricing.py (pulled from
    # the upstream /v1/models endpoint).
    ovh_api_key: str = ""
    ovh_base_url: str = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
    # Default-Modell wenn nichts spezifisch geroutet wird. Mistral-Small-3.2
    # ist Sweet-Spot: 131k ctx, Tool-Use, Visual, $0.10/$0.31 per M.
    ovh_model: str = "Mistral-Small-3.2-24B-Instruct-2506"
    # Live catalog (GET {ovh_base_url}/models): /v1/models lists only what OVH
    # really serves. Cached for ``ovh_catalog_ttl_seconds``; if OVH is
    # unreachable the last good state is served with its age, never an empty
    # list. Set OVH_CATALOG_LIVE_ENABLED=false for offline setups (the status
    # is then reported as "unverified").
    ovh_catalog_live_enabled: bool = True
    ovh_catalog_ttl_seconds: int = 300
    ovh_catalog_timeout_seconds: float = 4.0

    # ── Ollama (kringer, local-first tier) ──────────────────────────────────
    # Local Ollama on battlecat serving the local/classify/draft aliases. No
    # API key (local socket). Embeddings NEVER route here (G-EMBED-OVH) — there
    # is deliberately no ollama_embedding_model. Timeout is generous because a
    # 14B model on a 12 GB GPU is slower than a cloud endpoint under first-token
    # load (cold model load + longer draft generations).
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_default_model: str = "qwen3:14b"
    ollama_timeout_seconds: int = 300
    # Zeitbudget fuer Ollama, solange hinter ihm noch ein Fallback-Provider (OVH)
    # in der Kette steht: haengt Ollama laenger, wird auf OVH gefallbackt statt
    # bis ollama_timeout_seconds zu warten. 0 = aus (altes Verhalten).
    ollama_fallback_timeout_seconds: int = 20
    # Cooldown nach Ollama-Timeout/Netzwerkfehler (pro Alias-Scope).
    ollama_cooldown_seconds: int = 60

    # ── Custom OpenAI-compatible providers (Baseten, Groq, Together, …) ──────
    # Register any number of additional OpenAI-API-compatible backends without a
    # code change. JSON object keyed by provider name; each value carries
    # base_url, api_key and an optional default_model. Example:
    #   CUSTOM_PROVIDERS='{"baseten":{"base_url":"https://inference.baseten.co/v1",
    #     "api_key":"...","default_model":"nvidia/Nemotron-120B-A12B"},
    #     "groq":{"base_url":"https://api.groq.com/openai/v1","api_key":"...",
    #     "default_model":"llama-3.3-70b-versatile"}}'
    # Names registered here are usable in PRIMARY_PROVIDER, FALLBACK_PROVIDERS,
    # and as a model-alias prefix ("baseten/<model>"), exactly like ovh/mistral_lp.
    custom_providers: str = ""

    def custom_provider_configs(self) -> dict[str, dict[str, str]]:
        """Parse CUSTOM_PROVIDERS JSON into a name -> {base_url, api_key,
        default_model} mapping. Returns {} on empty/invalid input."""
        raw = (self.custom_providers or "").strip()
        if not raw:
            return {}
        import json

        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return {}
        out: dict[str, dict[str, str]] = {}
        if not isinstance(data, dict):
            return {}
        for name, cfg in data.items():
            if not isinstance(cfg, dict) or not cfg.get("base_url"):
                continue
            out[str(name)] = {
                "base_url": str(cfg.get("base_url", "")),
                "api_key": str(cfg.get("api_key", "")),
                "default_model": str(cfg.get("default_model", "")),
            }
        return out
    # Vision-Modelle fuer /v1/vision (Default und Premium derzeit identisch).
    # Alias-Map: "vision" → ovh_vision_model, "vision_x" → ovh_vision_premium_model.
    # Mistral-Small-3.2: $0.10/$0.31, 131k ctx, Multimodal.
    # qwen3-vl-30b-a3b: $0.15/$0.58, 32k ctx (OVH-EOL-Migration 2026-11-27: Nachfolger
    # von Qwen2.5-VL-72B, EOL 2027-02-10; Golden-Eval docs/ovh_eval/kandidat_vision.json).
    ovh_vision_model: str = "qwen3-vl-30b-a3b"
    ovh_vision_premium_model: str = "qwen3-vl-30b-a3b"
    # Eingangsbilder: je Modell die Pixelgrenze des Upstreams ("modell=pixel,...");
    # groessere Bilder verkleinert der Proxy (app/image_limits.py). Modelle ohne
    # Eintrag bleiben unberuehrt. image_hard_max_pixels: darueber 413, nie dekodieren.
    image_max_pixels: str = "qwen3-vl-30b-a3b=40000000,Qwen2.5-VL-72B-Instruct=40000000"
    image_hard_max_pixels: int = 120_000_000
    # Image-Generation: SDXL kostenlos auf OVH (W3-Pre.3, 2026-05-04).
    # Quirk: `n` Parameter NICHT supported — fuer mehrere Bilder Parallel-Calls.
    ovh_image_model: str = "stable-diffusion-xl-base-v10"
    # Embedding model: bge-multilingual-gemma2 (3584-dim, ~$0.01/M, 100+ langs).
    # 3.5x more semantic space than bge-m3 (1024-dim) at the same price.
    ovh_embedding_model: str = "bge-multilingual-gemma2"
    ovh_embedding_dimensions: int = 3584
    # OVH embedding models a client may request explicitly on /v1/embeddings
    # (comma-separated, case-insensitive, with or without the `ovh/` prefix).
    # Anything else — empty, OpenAI names like text-embedding-3-small, unknown
    # models — falls back to ovh_embedding_model above. bge-m3 (1024-dim) and
    # Qwen3-Embedding-8B (4096-dim) live in different vector spaces than the
    # default, so a client asking for them must get them, never silently gemma2.
    ovh_embedding_models: str = "bge-multilingual-gemma2,bge-m3,Qwen3-Embedding-8B"
    # Whisper: Voice-to-Text. NICHT kostenlos: OVH berechnet pro Audio-
    # Sekunde (audio_seconds-Achse, ~0.078 USD/h fuer turbo, ~0.31 USD/h
    # fuer v3 — siehe app/providers/ovh_pricing.py:OVH_AUDIO_PRICING_USD).
    ovh_whisper_model: str = "whisper-large-v3-turbo"

    # ─── Mistral La Plateforme (optional secondary provider) ───────────────
    # A second EU-hosted (Paris) OpenAI-compatible upstream, useful when you
    # want a distinct model family for premium/structured generation paths.
    # NOT a default provider — request it explicitly via the aliases below:
    #   - `report_premium`  → mistral-large-latest
    #   - `report_structure` → mistral-small-latest
    # Set MISTRAL_LP_API_KEY to enable. Pricing/weighting lives in
    # app/providers/mistral_lp_pricing.py.
    mistral_lp_api_key: str = ""
    mistral_lp_base_url: str = "https://api.mistral.ai/v1"
    mistral_lp_default_model: str = "mistral-small-latest"
    # Aliases for a premium two-stage generation path. `report_premium` = text
    # stage (Mistral-Large, creative T=0.7), `report_structure` = strict-JSON
    # stage (Mistral-Small, T=0.2). Both route through Mistral-LP for a
    # consistent style across stages. Fallback: OVH xhigh / chat respectively.
    model_alias_report_premium: str = "mistral_lp/mistral-large-latest"
    model_alias_report_structure: str = "mistral_lp/mistral-small-latest"
    fallback_providers_report_premium: str = "ovh"
    fallback_providers_report_structure: str = "ovh"

    # Tier aliases (quality-based): xhigh|high|medium|low.
    # Mistral-Small-24B is the sweet spot for tool-use + vision; Llama-3.3-70B
    # for premium quality on complex plans; Mistral-Nemo as the cheap-fast tier
    # (benchmark 2026-07-17: classify 90% vs 70%, p50 1.0s vs 7.2s vs Mistral-7B
    # at ~equal cost — orko/registry/llm_model_benchmarks.jsonl).
    # xhigh/report: DeepSeek-V4.1-Flash-1017 (OVH-EOL-Migration 2026-11-27, Llama-3.3-70B
    # wird zum 2027-02-10 abgekuendigt; Beleg docs/ovh_eval/kandidat_text.json).
    model_alias_xhigh: str = "ovh/DeepSeek-V4.1-Flash-1017"
    model_alias_high: str = "ovh/Mistral-Small-3.2-24B-Instruct-2506"
    model_alias_medium: str = "ovh/Mistral-Small-3.2-24B-Instruct-2506"
    # 2026-12-14: Mistral-Nemo ist bei OVH entfernt (Live-Katalog, Probeaufruf `low` -> HTTP 502).
    # `low` zeigt bis zu einem Handvergleich der Neuzugaenge (laguna-xs-2.1, nemotron3-nano-30b,
    # gemma-4-26b-a4b) auf das belegte Standardmodell: lieber etwas teurer als tot.
    model_alias_low: str = "ovh/Mistral-Small-3.2-24B-Instruct-2506"

    # Local-first tier (persona-forge, Runbook §2): local/classify/draft run on
    # kringer (Ollama) so the bulk classification/tagging/drafting workload stays
    # local and free. The escalation cascade local→chat→reason lives in the
    # persona-forge consumer, not here — the proxy just routes the alias.
    #   local    → generic local default (qwen3:14b)
    #   classify → local tagging/JSON (qwen3:14b, gemma3:12b is the eval rival)
    #   draft    → local first-draft generation (qwen3:14b)
    model_alias_local: str = "ollama/qwen3:14b"
    model_alias_draft: str = "ollama/qwen3:14b"

    # Task aliases (task-based): classify|extract|compose|chat|reason|report|ocr|vision.
    # Each task maps to the model best suited for it: small/cheap for
    # classification, larger/stronger for reasoning and report generation.
    # classify moved to the local tier (kringer) — cheap local tagging is the
    # whole point of the local-first cascade; it escalates to chat on schema fail.
    model_alias_classify: str = "ollama/qwen3:14b"
    model_alias_extract: str = "ovh/Mistral-Small-3.2-24B-Instruct-2506"
    model_alias_compose: str = "ovh/Mistral-Small-3.2-24B-Instruct-2506"
    model_alias_chat: str = "ovh/Mistral-Small-3.2-24B-Instruct-2506"
    model_alias_reason: str = "ovh/gpt-oss-120b"
    model_alias_report: str = "ovh/DeepSeek-V4.1-Flash-1017"

    # Three finer-grained reasoning tiers between `chat` (often too weak for
    # reasoning) and `reason`/`xhigh` (often oversized). Pricing + token-weights
    # for all three live in app/providers/ovh_pricing.py.
    # - reason_lite: gpt-oss-20b — small reasoning model for light logic,
    #   plan validation, tie-breaks.
    # - long_context: Qwen3.5-9B — 262k context, great for email-thread
    #   synthesis and multi-doc RAG at a price close to Mistral-Small.
    # - reason_mid: gpt-oss-120b — mid-tier reasoner for plan generation and
    #   cross-checks without long-context needs. Qwen3-32B (the former target)
    #   was removed at OVH (live check 2026-10-16); gpt-oss-120b is the tested
    #   successor (29/29 tier benchmark, no <think> leak, cheaper than every
    #   Qwen3.x reasoner). Requests naming Qwen3-32B directly are redirected
    #   with a deprecation header (app/providers/ovh_catalog.py).
    model_alias_reason_lite: str = "ovh/gpt-oss-20b"
    model_alias_long_context: str = "ovh/Qwen3.5-9B"
    model_alias_reason_mid: str = "ovh/gpt-oss-120b"

    # Reasoning-Model-Token-Floor (systemischer Fix, lunadeva-Live-Incident):
    # Reasoning-Modelle (gpt-oss-120b/-20b, o1/o3/o4, r1, GLM/Qwen preserved-
    # thinking) verbrauchen Denk-Tokens VOR der Antwort aus DEMSELBEN
    # max_tokens-Budget. Ist der Client-Wert zu knapp, frisst das Reasoning es
    # auf → finaler (JSON-)Body kommt leer (`{}`) oder abgeschnitten zurueck.
    # Der Router hebt max_tokens fuer Reasoning-Modelle auf
    # max(client_wert, reasoning_min_tokens) an — nur ANHEBEN, nie kappen.
    # Live-Beleg: max_tokens=1400 → ~3/11 leer; max_tokens=16000 → 0/12 leer.
    # 8000 ist der doktrinierte Floor (REASONING_MODEL_PROMPTING.md) — reicht
    # empirisch fuer gpt-oss-120b/-20b, o1/o3/o4, r1. Env-Override via
    # REASONING_MIN_TOKENS; 0 deaktiviert den Floor komplett.
    #
    # AUSNAHME (Hub-Root-Cause 2026-07-19, empirisch belegt): die grossen
    # Qwen3.5-/3.6-MoE-Reasoner brauchen strukturell mehr Denk-Budget als
    # 8000 — Live-Vergleich OVH direkt, Qwen3.5-397B-A17B: max_tokens=2500 →
    # finish_reason=length (mitten im Denken abgeschnitten, content_len=0);
    # max_tokens=12000 → finish_reason=stop, saubere Antwort. Diese Modelle
    # bekommen ueber `app.providers.router.reasoning_token_floor()` einen
    # eigenen, hoeheren Floor (16000) statt diesen globalen Default fuer ALLE
    # Reasoning-Modelle pauschal anzuheben (unnoetiges Budget/Kosten fuer
    # gpt-oss & Co.). Siehe `_REASONING_MODEL_HIGH_FLOOR` in router.py.
    reasoning_min_tokens: int = 8000

    # OCR: qwen3-vl-30b-a3b seit 2026-12-25. Mistral-Small-3.2 antwortete auf
    # dasselbe lesbare Bild mal richtig, mal mit leeren Feldern oder nur
    # "[unleserlich]" (finish_reason=stop, 5 von 25; qwen3-vl 0 von 25). Solche
    # Antworten sind nicht leer, der empty_content-Schutz greift dort nicht.
    # Kosten ca. 1,6x je Aufruf, Quota-Gewicht 1.87x, Kontext 32k statt 131k.
    # Zurueck ohne Code: MODEL_ALIAS_OCR=ovh/Mistral-Small-3.2-24B-Instruct-2506.
    # Vision: seit 2026-12-25 wie ocr auf qwen3-vl. Mistral-Small-3.2 sah in 5
    # von 15 Aufrufen nur "Pixel/Rauschen" statt des lesbaren Bilds.
    # /v1/vision liest NICHT diesen Alias, sondern ovh_vision_model (oben):
    # beide gemeinsam umstellen.
    # Premium-Vision (vision_x): qwen3-vl-30b-a3b (32k ctx, $0.15/$0.58) seit
    # 2026-11-27, vorher Qwen2.5-VL-72B ($1.01 sym., EOL 2027-02-10). Notfall-
    # kandidat (beste Qualitaet im Golden-Eval, aber Quota-Gewicht 10.29x):
    # ovh/Qwen3.8-27B. Explizit anfordern, kein Default.
    model_alias_ocr: str = "ovh/qwen3-vl-30b-a3b"
    model_alias_vision: str = "ovh/qwen3-vl-30b-a3b"
    model_alias_vision_x: str = "ovh/qwen3-vl-30b-a3b"
    # Image-Generation (W3-Pre.3, 2026-05-04): SDXL kostenlos auf OVH.
    # `n`-Parameter wird abgelehnt → Konsumenten parallel callen wenn mehrere
    # Bilder gewuenscht. ⚠ OVH-EOL 2027-02-10, KEIN Bild-Nachfolger im Live-Katalog
    # (2026-11-27): siehe ovh_catalog.OVH_ANNOUNCED_EOL; die Drift-Wache meldet ab
    # 2026-12-12. Ersatz: image_backend_chain (unten); sobald OVH ein Bildmodell fuehrt:
    # hier + ovh_image_model umstellen.
    model_alias_image: str = "ovh/stable-diffusion-xl-base-v10"
    # Backend-Kette fuer /v1/images/generations (Alias `image`): geordnet, nur konfigurierte
    # Backends zaehlen, Fallback nur bei Ausfall des Vorgaengers (404/429/5xx/Timeout).
    # `ovh` = SDXL (EOL 2027-02-10); `mistral_lp` = Mistral-Agents-Bildtool (FLUX, EU) mit
    # MISTRAL_LP_API_KEY; `eu_image` (Name per IMAGE_EU_PROVIDER_NAME) = beliebiger
    # EU-gehosteter OpenAI-kompatibler Endpoint. Siehe app/providers/image_backends.py.
    image_backend_chain: str = "ovh,mistral_lp,eu_image"
    image_fallback_timeout_seconds: float = 180.0
    # Agent-Modell, das das image_generation-Tool aufruft (nur Orchestrierung, kein Bildmodell).
    image_mistral_agent_model: str = "mistral-medium-latest"
    image_eu_provider_name: str = "eu_image"
    image_eu_base_url: str = ""
    image_eu_api_key: str = ""
    image_eu_model: str = ""
    # Voice/Speech-to-Text: pay-per-second, siehe ovh_pricing.py.
    # voice = turbo (schnell, ~$0.078/h), voice_hq = v3 (HQ, langsamer, ~$0.31/h).
    model_alias_voice: str = "ovh/whisper-large-v3-turbo"
    model_alias_voice_hq: str = "ovh/whisper-large-v3"
    # Embedding alias (used by /v1/embeddings consumers and the semantic cache).
    model_alias_embed: str = "ovh/bge-multilingual-gemma2"

    @property
    def model_alias_map(self) -> dict[str, str]:
        """Single source of truth: every built-in alias → ``provider/model`` target.

        Both the router (route resolution) and ``GET /v1/models`` (model listing)
        consume this so the advertised model list never drifts from what is
        actually routable. Keep in lockstep with the ``model_alias_*`` fields and
        the README cheatsheet (``embed`` is routed via /v1/embeddings, not chat,
        but is listed here so clients can discover it).
        """
        return {
            # Tier aliases (quality-based)
            "xhigh": self.model_alias_xhigh,
            "high": self.model_alias_high,
            "medium": self.model_alias_medium,
            "low": self.model_alias_low,
            # Local-first tier (kringer / Ollama)
            "local": self.model_alias_local,
            "draft": self.model_alias_draft,
            # Task aliases (task-based)
            "classify": self.model_alias_classify,
            "extract": self.model_alias_extract,
            "compose": self.model_alias_compose,
            "chat": self.model_alias_chat,
            "reason": self.model_alias_reason,
            "report": self.model_alias_report,
            "ocr": self.model_alias_ocr,
            "vision": self.model_alias_vision,
            # Finer-grained reasoning tiers
            "reason_lite": self.model_alias_reason_lite,
            "long_context": self.model_alias_long_context,
            "reason_mid": self.model_alias_reason_mid,
            # Premium vision + media
            "vision_x": self.model_alias_vision_x,
            "image": self.model_alias_image,
            "voice": self.model_alias_voice,
            "voice_hq": self.model_alias_voice_hq,
            # Embedding (routed via /v1/embeddings)
            "embed": self.model_alias_embed,
            # Mistral-LP premium two-stage generation
            "report_premium": self.model_alias_report_premium,
            "report_structure": self.model_alias_report_structure,
        }

    # ── Cross-provider failover target models (per tier/task) ──────────────
    # When OVH (or whichever PRIMARY_PROVIDER) is unhealthy and the request
    # fails over to a SECONDARY provider in the fallback chain, these decide
    # WHICH model the secondary serves — per tier/task alias. Format:
    # ``provider/model`` (e.g. ``mistral_lp/mistral-large-latest``).
    #
    # Without an entry the router keeps its legacy behaviour (the secondary
    # provider's default model). With one, e.g. OVH ``reason`` (gpt-oss-120b)
    # fails over to ``mistral_lp/mistral-large-latest`` instead of the cheap
    # Mistral-Small default — so a reasoning request stays a reasoning request.
    #
    # Empty by default → no behaviour change for single-provider deployments.
    # Provider-correct billing follows automatically: the router returns the
    # ACTUAL provider+model used, which token_metering.record_usage() prices
    # with the right (Mistral vs OVH) pricing map.
    #
    # Owner-Direktive 2026-06-22: chat→Mistral-Small, reason/xhigh→Mistral-Large.
    # Frei konfigurierbar pro Tier — beliebige Provider/Modelle.
    model_alias_fallback_xhigh: str = ""
    model_alias_fallback_high: str = ""
    model_alias_fallback_medium: str = ""
    model_alias_fallback_low: str = ""
    model_alias_fallback_classify: str = ""
    model_alias_fallback_extract: str = ""
    model_alias_fallback_compose: str = ""
    model_alias_fallback_chat: str = ""
    model_alias_fallback_reason: str = ""
    model_alias_fallback_report: str = ""
    model_alias_fallback_reason_lite: str = ""
    model_alias_fallback_long_context: str = ""
    model_alias_fallback_reason_mid: str = ""
    model_alias_fallback_ocr: str = ""
    model_alias_fallback_vision: str = ""

    @property
    def fallback_model_alias_map(self) -> dict[str, str]:
        """Tier/task alias → ``provider/model`` failover target (cross-provider).

        Mirrors ``model_alias_map`` but for the SECONDARY-provider model chosen
        on failover. Consumed by ``router._model_for_candidate``. Only non-empty
        entries are returned, so an unset tier transparently keeps the legacy
        provider-default behaviour. Policy-TOML configurable via the same
        ``model_alias_*`` attribute convention (``fallback_<tier>`` aliases).
        """
        raw = {
            "xhigh": self.model_alias_fallback_xhigh,
            "high": self.model_alias_fallback_high,
            "medium": self.model_alias_fallback_medium,
            "low": self.model_alias_fallback_low,
            "classify": self.model_alias_fallback_classify,
            "extract": self.model_alias_fallback_extract,
            "compose": self.model_alias_fallback_compose,
            "chat": self.model_alias_fallback_chat,
            "reason": self.model_alias_fallback_reason,
            "report": self.model_alias_fallback_report,
            "reason_lite": self.model_alias_fallback_reason_lite,
            "long_context": self.model_alias_fallback_long_context,
            "reason_mid": self.model_alias_fallback_reason_mid,
            "ocr": self.model_alias_fallback_ocr,
            "vision": self.model_alias_fallback_vision,
        }
        return {k: v.strip() for k, v in raw.items() if v and v.strip()}

    # Per-task fallback chains (graceful degradation). Each ``fallback_providers_*``
    # is ENV-overridable, e.g. to add a local stub provider for dev tests.
    # Local-first tier: kringer primary, OVH as graceful fallback if Ollama is
    # down (mirrors the Runbook §2 escalation local→chat at the transport level;
    # semantic schema-fail escalation is the persona-forge consumer's job).
    fallback_providers_local: str = "ollama,ovh"
    fallback_providers_draft: str = "ollama,ovh"
    fallback_providers_classify: str = "ollama,ovh"
    fallback_providers_extract: str = "ovh"
    fallback_providers_compose: str = "ovh"
    fallback_providers_chat: str = "ovh"
    fallback_providers_reason: str = "ovh"
    fallback_providers_report: str = "ovh"
    fallback_providers_ocr: str = "ovh"
    fallback_providers_vision: str = "ovh"
    fallback_providers_reason_lite: str = "ovh"
    fallback_providers_long_context: str = "ovh"
    fallback_providers_reason_mid: str = "ovh"

    # ─── Content moderation guard (Qwen3Guard) ────────────────────────────
    # Pre-filter: 0.6B (p95 ~436ms), Post-filter: 8B (p95 ~759ms). Pre-guard
    # screens the request before it reaches the provider; post-guard screens the
    # response. Supports EU AI Act transparency/safety obligations (Art. 9/13/14).
    guard_enabled: bool = True
    guard_pre_model: str = "Qwen3Guard-Gen-0.6B"
    guard_post_model: str = "Qwen3Guard-Gen-8B"
    # Defaults + Herleitung aus Messungen: app/services/content_moderation.py
    # (GUARD_*_DEFAULT*). Post-Guard: Gen-8B mit 4 s, bei Timeout/Fehler Fallback
    # auf guard_post_fallback_model (Gen-0.6B, 2 s), erst danach fail-open. Bis 0.3.1
    # war es 8B mit 3 s ohne Fallback, und 57 % der Post-Checks liefen fail-open durch.
    guard_pre_timeout_s: float = GUARD_PRE_TIMEOUT_DEFAULT_S
    guard_post_timeout_s: float = GUARD_POST_TIMEOUT_DEFAULT_S
    # Leer = kein Fallback (dann direkt fail-open wie bis 0.3.1).
    guard_post_fallback_model: str = GUARD_POST_FALLBACK_MODEL_DEFAULT
    guard_post_fallback_timeout_s: float = GUARD_POST_FALLBACK_TIMEOUT_DEFAULT_S
    # Allowlist of API keys that may skip the guard layer (e.g. internal,
    # already-PII-aware tooling). Comma-separated.
    guard_bypass_keys: str = ""
    # Allowlist of use-cases (from the X-Use-Case header) that may skip the
    # PRE-guard. Reserved for internal, non-PII classifiers where benign
    # business actions can be misread as policy violations. The POST-guard
    # still runs, so the model output stays screened. Comma-separated.
    #
    # avi_chat / avi_intent_classify (W-LC-AVI-PERFEKTION 2026-06-20): the
    # Leitivo Avi assistant operates on the tenant's OWN customer data (DSGVO
    # Art. 6 legitimate interest / contract). Qwen3Guard's PII-third-party
    # category is a FALSE POSITIVE here — 'show invoices of Frau Sommer' is a
    # legal business action, not a third-party-PII leak. The pre-guard blocked
    # it with 451; the authorized business use-case skips the pre-guard while
    # the post-guard keeps screening the model output.
    guard_pre_skip_use_cases: str = "mode_classify,intent_classify,plan_repair,avi_chat,avi_intent_classify"
    # Fail-open: bei Guard-Ausfall nicht blockieren, nur loggen. Pflicht
    # fuer Verfuegbarkeit. False nur in extra-strikten Compliance-Modi.
    guard_fail_open: bool = True
    # Streaming post-guard with a tail-sample. On by default: the post-guard
    # runs AFTER the stream yields, so there is no TTFB overhead — only the
    # final DONE frame is delayed. Disable via env if it causes issues at load.
    guard_post_stream_enabled: bool = True
    # Tail-Sample-Groesse fuer Streaming-Post-Guard (Bytes). 10KB ist genug
    # fuer Refusal-/Toxic-Marker am Output-Ende, schuetzt Memory bei
    # Long-Streams.
    guard_post_stream_tail_bytes: int = 10 * 1024

    # ─── Reranker sidecar (optional) ──────────────────────────────────────
    # Self-hosted cross-encoder reranking via a Docker sidecar named `reranker`.
    # Like the Whisper sidecar, it serves a model that the chat providers do
    # not offer (no /rerank endpoint upstream). Image:
    # ghcr.io/huggingface/text-embeddings-inference (TEI), serving an ONNX
    # export of the multilingual cross-encoder BAAI/bge-reranker-v2-m3. TEI
    # listens on port 80 internally and exposes POST /rerank. CPU-only.
    # Note: on CPUs without AVX-512, use an ONNX model build — TEI's Candle
    # backend segfaults there (see docker-compose.yml).
    #
    # OFF by default: the sidecar is a 2.3 GB opt-in (docker compose
    # --profile reranker-sidecar). With it disabled, /v1/rerank returns a clean
    # 503 instead of dialing a sidecar that was never started. Set
    # RERANKER_ENABLED=true together with the profile to turn reranking on.
    reranker_enabled: bool = False
    reranker_base_url: str = "http://reranker:80"
    reranker_model: str = "bge-reranker-v2-m3"
    # TEI rerank is cheap + fast (CPU cross-encoder, a few ms per doc).
    # 30s covers large batches (top_n over hundreds of documents) with margin.
    reranker_timeout_s: float = 30.0
    # Max. Dokumente pro TEI-Request. Groessere Listen werden vom Proxy in
    # sequenzielle Batches zerlegt (CPU-Sidecar: 0,45-0,9 s/Dokument).
    reranker_max_client_batch: int = 32

    # ─── Reranking: Strategie-Kette mit Latenzbudget ──────────────────────
    # /v1/rerank ist eine KETTE von Strategien. Jede Strategie liefert pro
    # Dokument einen normierten Score in [0,1] (monoton: groesser = relevanter).
    # Die Kette wird der Reihe nach probiert; scheitert eine Strategie (Fehler,
    # Budget, Cooldown), uebernimmt die naechste. Verfuegbare Strategien:
    #   cross_encoder  — TEI-Sidecar (bge-reranker-v2-m3), praezise, aber auf
    #                    CPU langsam; faellt aus der Kette, wenn
    #                    reranker_enabled=false.
    #   embedding_hq   — Kosinus ueber das beste Embedding-Modell
    #                    (bge-multilingual-gemma2 + Instruktions-Praefix auf der
    #                    QUERY). Messung auf 45 Golden-Fragen: nDCG@5 0,978
    #                    (bge-m3 0,958, ohne Rerank 0,915). Kalt aber langsam
    #                    (30 Dokumente a 480 Tokens ~5 s), ein Query-Embedding
    #                    allein kostet nur ~0,2 s (p50 213 ms, p95 404 ms).
    #                    Daher laeuft die Strategie nur WARM: Dokument-Vektoren
    #                    kommen aus dem Vektor-Cache (siehe unten). Fehlen mehr
    #                    als rerank_embedding_hq_max_cold_documents Vektoren,
    #                    wirft sie sofort `rerank_cold_cache` (kein Fehler,
    #                    kein Cooldown), stoesst ein Warm-up im Hintergrund an
    #                    und die Kette faellt auf die naechste Strategie.
    #   embedding      — Kosinus ueber OVH-Embeddings (bge-m3), kalt schnell
    #                    (30 Dokumente ~0,5 s p50), fast gratis. Rechnet
    #                    fehlende Vektoren immer synchron.
    #   llm            — Listwise-Bewertung (Note 0-3) ueber ein OVH-Chat-Modell.
    #   embedding_llm  — zweistufig: Embedding ueber alle Dokumente, danach LLM
    #                    nur auf den Top-Kandidaten. Faellt das LLM aus, kommt
    #                    das reine Embedding-Ergebnis (partial_fallback).
    # Unbekannte Namen werden ignoriert (mit Warn-Log).
    rerank_chain: str = "embedding_hq,embedding,cross_encoder"
    # Latenzbudget einer Anfrage, wenn der Client kein max_latency_ms schickt,
    # und harte Obergrenze fuer client-gewaehlte Budgets.
    rerank_default_budget_ms: int = 2500
    rerank_max_budget_ms: int = 30000
    # Harte Obergrenze der Kandidatenliste (darueber 400 rerank_too_many_documents).
    rerank_max_documents: int = 200
    # Default-Kuerzung je Dokument vor JEDER Strategie (Tokens ~ Zeichen/4,
    # an Wortgrenze). Der Client kann per max_doc_tokens ueberschreiben.
    rerank_max_doc_tokens: int = 512

    # Strategie `embedding`: OVH-Embedding-Modell und Batchgroesse (Eingaben je
    # Request, Batches laufen parallel). Query-Instruktion (nur auf der Query,
    # nie auf Dokumenten) und Kalibrierung Kosinus -> [0,1] per
    # sigmoid((cos - center) / scale) stehen je Modell in den Embedding-Profilen
    # (app/providers/reranker.py, `_EMBEDDING_PROFILES`) — die frueheren
    # Settings rerank_embedding_query_prefix / _calib_center / _calib_scale
    # entfallen.
    rerank_embedding_model: str = "bge-m3"
    # OVH nimmt hoechstens 25 Eingaben je Request ("batch size overflow",
    # max 25). Kleinere Batches laufen parallel und sind schneller: bge-m3
    # 30 x 480 Tokens p50 436 ms (24er) vs. 381 ms (12er), max 540 vs. 401 ms.
    rerank_embedding_batch: int = 12
    # Hedging im synchronen Embedding-Pfad: ist ein Batch nach so vielen ms
    # nicht fertig, geht er ein zweites Mal raus (erste Antwort gewinnt).
    # 0 = aus. Kostet nur bei Ausreissern einen doppelten Batch (Embedding-
    # Tokens, ~0,01 USD/1M).
    rerank_embedding_hedge_ms: int = 1000

    # Strategie `embedding_hq`: Modell, und wie viele Dokumente OHNE Vektor im
    # Cache sie noch synchron nachrechnen darf (darueber: rerank_cold_cache +
    # Hintergrund-Warm-up). Ein kaltes gemma2-Dokument kostet ~0,18 s
    # (20 x 480 Tokens p50 3,6 s) — 4 halten den synchronen Nachlauf unter ~1 s.
    rerank_embedding_hq_model: str = "bge-multilingual-gemma2"
    rerank_embedding_hq_max_cold_documents: int = 4

    # Dokument-Vektor-Cache (pro Prozess): Schluessel = Modell | sha256(Text),
    # Wert = L2-normierter float32-Vektor. LRU mit TTL (Sekunden) und
    # Byte-Budget in MB (0 = Cache aus; ohne Cache laeuft embedding_hq wie
    # embedding, also synchron).
    rerank_vector_cache_ttl_s: int = 86400
    rerank_vector_cache_max_mb: int = 256

    # Hintergrund-Warm-up der Dokument-Vektoren fuer `embedding_hq`: an/aus
    # (aus = kein Warm-up, kalte Anfragen fallen trotzdem auf die naechste
    # Strategie), Deckel fuer gleichzeitig ausstehende Dokumente (darueber wird
    # nichts mehr eingeplant) und Anzahl paralleler Warm-up-Tasks.
    rerank_warmup_enabled: bool = True
    rerank_warmup_max_pending_documents: int = 2000
    rerank_warmup_concurrency: int = 2

    # Strategie `llm`: OVH-Chat-Modell fuer die Listwise-Bewertung. Nur die
    # ersten rerank_llm_max_documents Dokumente gehen ins LLM (der Rest bekommt
    # Score 0.0), jedes auf rerank_llm_doc_tokens Tokens gekuerzt. Die Noten
    # 0,1,2,3 werden ueber rerank_llm_grade_scores auf [0,1] abgebildet.
    rerank_llm_model: str = "Mistral-Small-3.2-24B-Instruct-2506"
    rerank_llm_max_documents: int = 12
    rerank_llm_doc_tokens: int = 120
    rerank_llm_grade_scores: str = "0.02,0.25,0.6,0.95"

    # Score-Cache (pro Prozess): Schluessel = Strategie | Modell | Query | Dokument.
    # TTL in Sekunden, LRU-Deckel in Eintraegen. 0 = Cache aus.
    rerank_cache_ttl_s: int = 900
    rerank_cache_max_entries: int = 20000

    metrics_enabled: bool = True

    # Enterprise Alerting (optional Telegram-Bot bei Backend-Ausfall)
    alert_telegram_bot_token: str = ""
    alert_telegram_chat_id: str = ""
    # Nach wie vielen konsekutiven "down"-Checks wird alarmiert.
    # 2 = verhindert Flattern bei Einmal-Hickups.
    alert_backend_down_consecutive_fails: int = 2
    # Latency-Alert: p95 in ms ueber diesem Wert fuer 5 Minuten -> Alert
    alert_p95_latency_threshold_ms: int = 30000
    # Fallback-Rate-Alert: Anteil der fallback_hits an requests > 20% fuer 10min -> Alert
    alert_fallback_rate_threshold: float = 0.2
    # Throttle: gleiche Alert-Art wird fruehestens nach X Sekunden neu versendet
    alert_throttle_seconds: int = 1800

    advertised_context_window: int = 64000
    redis_url: str = ""
    provider_capability_overrides: str = ""

    # Optional allowlist of provider names permitted when ENVIRONMENT=production.
    # Empty (default) = no restriction; any configured provider is allowed.
    # Set this (comma-separated, e.g. "ovh,mistral_lp") to hard-fail boot if the
    # primary provider is not on the list — useful to pin a deployment to
    # data-residency-compliant providers (e.g. EU-only for GDPR/EU AI Act).
    production_allowed_providers: str = ""

    @property
    def api_keys(self) -> set[str]:
        return {x.strip() for x in self.proxy_api_keys.split(",") if x.strip()}

    @property
    def admin_keys(self) -> set[str]:
        """Keys allowed on the admin plane (/v1/admin/*). Strictly separate."""
        return {x.strip() for x in self.admin_api_keys.split(",") if x.strip()}

    @property
    def image_backend_chain_list(self) -> list[str]:
        """Geordnete Backend-Namen der Bild-Kette (lowercase, ohne Duplikate)."""
        seen: list[str] = []
        for raw in self.image_backend_chain.split(","):
            name = raw.strip().lower()
            if name and name not in seen:
                seen.append(name)
        return seen

    @property
    def rerank_chain_list(self) -> list[str]:
        """Geordnete Strategienamen der Rerank-Kette (lowercase, ohne Duplikate)."""
        seen: list[str] = []
        for raw in self.rerank_chain.split(","):
            name = raw.strip().lower()
            if name and name not in seen:
                seen.append(name)
        return seen

    @property
    def escalation_cascade_tiers(self) -> list[str]:
        """Ordered tier aliases the escalation cascade walks (empty = disabled)."""
        return [x.strip() for x in self.escalation_cascade.split(",") if x.strip()]

    @property
    def guard_bypass_key_set(self) -> set[str]:
        """API-Keys die Guard-Layer ueberspringen duerfen (z.B. internal Avi)."""
        return {x.strip() for x in self.guard_bypass_keys.split(",") if x.strip()}

    @property
    def guard_pre_skip_use_case_set(self) -> set[str]:
        """Use-Cases die den Pre-Guard ueberspringen (F4)."""
        return {
            x.strip().lower()
            for x in self.guard_pre_skip_use_cases.split(",")
            if x.strip()
        }

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() in {"prod", "production"}

    @model_validator(mode="after")
    def validate_image_limits(self) -> "Settings":
        """Ein Tippfehler in IMAGE_MAX_PIXELS faellt beim Start auf, nicht je Anfrage."""
        parse_model_pixel_limits(self.image_max_pixels)
        return self

    @model_validator(mode="after")
    def validate_production_api_keys(self) -> "Settings":
        if not self.is_production or not self.proxy_auth_required:
            return self
        short_keys = [
            key
            for key in self.api_keys
            if len(key) < self.production_min_api_key_length
        ]
        if short_keys:
            raise ValueError(
                "PROXY_API_KEYS contains keys shorter than "
                f"{self.production_min_api_key_length} characters for production"
            )
        return self

    @model_validator(mode="after")
    def validate_admin_plane_separation(self) -> "Settings":
        """Admin keys must be distinct from data-plane keys, and long enough
        in production. A key that is both would breach plane separation."""
        admin = self.admin_keys
        if not admin:
            return self
        overlap = admin & self.api_keys
        if overlap:
            raise ValueError(
                "ADMIN_API_KEYS must not overlap with PROXY_API_KEYS — "
                "the admin and data planes must use distinct keys."
            )
        if self.is_production:
            short = [k for k in admin if len(k) < self.production_min_api_key_length]
            if short:
                raise ValueError(
                    "ADMIN_API_KEYS contains keys shorter than "
                    f"{self.production_min_api_key_length} characters for production"
                )
        return self

    @property
    def production_allowed_provider_set(self) -> set[str]:
        return {
            x.strip().lower()
            for x in self.production_allowed_providers.split(",")
            if x.strip()
        }

    @model_validator(mode="after")
    def validate_production_primary_provider(self) -> "Settings":
        """Optionally pin the production primary provider to an allowlist.

        If ``PRODUCTION_ALLOWED_PROVIDERS`` is set and ENVIRONMENT=production,
        boot fails unless the primary provider is on the list. Empty (default)
        means no restriction — any configured provider is allowed.
        """
        if not self.is_production:
            return self
        allowed = self.production_allowed_provider_set
        if not allowed:
            return self
        primary = (self.primary_provider or self.default_provider or "").strip().lower()
        if primary and primary not in allowed:
            raise ValueError(
                f"PRIMARY_PROVIDER='{primary}' not in PRODUCTION_ALLOWED_PROVIDERS "
                f"({sorted(allowed)}) — boot blocked."
            )
        return self

    @property
    def ovh_embedding_model_list(self) -> list[str]:
        return [x.strip() for x in self.ovh_embedding_models.split(",") if x.strip()]

    @property
    def fallback_provider_list(self) -> list[str]:
        return [x.strip() for x in self.fallback_providers.split(",") if x.strip()]

    def fallback_provider_list_for_route(self, route_key: str) -> list[str]:
        """Route-spezifische Fallback-Chain via dict-Lookup.

        ENV-Override-Prio: FALLBACK_PROVIDERS_<ROUTE> > FALLBACK_PROVIDERS.
        """
        key = (route_key or "").strip().lower()
        per_route = {
            "xhigh": self.fallback_providers_xhigh,
            "high": self.fallback_providers_high,
            "medium": self.fallback_providers_medium,
            "low": self.fallback_providers_low,
            "local": self.fallback_providers_local,
            "draft": self.fallback_providers_draft,
            "classify": self.fallback_providers_classify,
            "extract": self.fallback_providers_extract,
            "compose": self.fallback_providers_compose,
            "chat": self.fallback_providers_chat,
            "reason": self.fallback_providers_reason,
            "report": self.fallback_providers_report,
            "ocr": self.fallback_providers_ocr,
            "vision": self.fallback_providers_vision,
            "reason_lite": self.fallback_providers_reason_lite,
            "long_context": self.fallback_providers_long_context,
            "reason_mid": self.fallback_providers_reason_mid,
            "report_premium": self.fallback_providers_report_premium,
            "report_structure": self.fallback_providers_report_structure,
            "default": self.fallback_providers_default,
        }
        value = per_route.get(key) or self.fallback_providers_default or self.fallback_providers
        route_specific = [x.strip() for x in value.split(",") if x.strip()]
        merged: list[str] = []
        for provider in route_specific + self.fallback_provider_list:
            if provider not in merged:
                merged.append(provider)
        return merged

    @property
    def forward_headers(self) -> set[str]:
        return {
            x.strip().lower()
            for x in self.upstream_forward_headers.split(",")
            if x.strip()
        }

    @property
    def effective_primary_provider(self) -> str:
        return self.primary_provider or self.default_provider

    @property
    def provider_capability_overrides_map(self) -> dict[str, ProviderCapabilities]:
        return parse_capability_overrides(self.provider_capability_overrides)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
