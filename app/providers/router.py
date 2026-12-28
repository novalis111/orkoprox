from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, AsyncIterator, Final
from uuid import uuid4

from app.config import Settings
from app.image_limits import fit_payload_images
from app.logging_utils import (
    _provider_response_excerpt,
    _provider_status_of,
    log_event,
)
from app.providers.base import (
    BaseProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderRequestContext,
)
from app.providers.capability_matrix import (
    model_supports_vision,
    resolve_provider_capability_profile,
)
from app.providers.hedging import hedge_delay_seconds, hedged
from app.providers.ollama import OllamaProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.ovh_catalog import DeprecatedModel, OvhLiveCatalog, find_deprecated_model
from app.providers.reranker import RerankEngine, RerankerProvider
from app.providers.stub import StubProvider

logger = logging.getLogger("llm-unified-proxy")


# Request fields OVH AI Endpoints reject ("feature ... is not currently
# supported", HTTP 400). The proxy strips them instead of passing the 400 to the
# client. Measured against all chat models of the live list.
OVH_UNSUPPORTED_PARAMS: Final[frozenset[str]] = frozenset({"chat_template_kwargs"})

PROVIDER_ALIASES = {
    "ovh": "ovh",
    "ovh_ai_endpoints": "ovh",
    "mistral_lp": "mistral_lp",
    "mistral_la_plateforme": "mistral_lp",
    "reranker": "reranker",
    # Local Ollama (local-first tier).
    "ollama": "ollama",
    "stub": "stub",
}

# Clients speaking OpenAI model names (legacy integrations) are redirected to our
# tier aliases so they hit the configured OVH models: dall-e-* and whisper-1 map
# to SDXL and OVH Whisper turbo. tts-1 has no OVH counterpart (501 Not
# Implemented); clients need a local Coqui/Piper sidecar or must defer TTS.
OPENAI_COMPAT_MODEL_ALIASES = {
    # Real OpenAI model names that SDKs send by default — redirect to our aliases so
    # old openai-python clients do not see a 404.
    "dall-e-2": "image",
    "dall-e-3": "image",
    "gpt-image-1": "image",
    "whisper-1": "voice",
}


# Substring markers identifying reasoning/thinking models. They spend thinking
# tokens BEFORE the answer out of the SAME max_tokens budget; if it is small,
# reasoning eats it and the final (JSON) body comes back empty (`{}`) or
# truncated. `_apply_model_policy` therefore raises max_tokens of these models to
# a configurable floor (settings.reasoning_min_tokens). It only raises, never
# lowers.
#
# Matching is case-insensitive against the model OR `provider/model` string.
_REASONING_MODEL_MARKERS: tuple[str, ...] = (
    "gpt-oss",          # gpt-oss-120b (reason), gpt-oss-20b (reason_lite)
    "o1",               # OpenAI o1
    "o3",               # OpenAI o3
    "o4",               # OpenAI o4
    "r1",               # DeepSeek-R1 & Derivate
    "deepseek-r",       # DeepSeek-R1 explizit
    "qwq",              # Qwen QwQ Reasoner
    "thinker",          # generischer Thinking-Marker
    "thinking",         # GLM preserved-thinking, Qwen3 <think>-Modelle
    "reason",  # models carrying "reason" in their name
    "qwen3.",           # Qwen3.x-Familie (3.5-9B/-397B, 3.6-27B, 3.8-27B) — Thinking-
                        # Without a marker the reasoning floor does not apply and <think> cuts off mid
                        # thought on a small max_tokens (Qwen3.8-27B returns empty content with
                        # max_tokens=50, finish_reason=length). The dot is deliberate: it matches every
                        # future Qwen3.x version but not Qwen3-Embedding/-Guard.
)

# Models that contain a marker but do NOT reason: precision exceptions against
# false positives. Currently empty.
_REASONING_MODEL_EXCEPTIONS: frozenset[str] = frozenset()

# Model-specific token floor: the global default (settings.reasoning_min_tokens =
# 8000) is enough for gpt-oss-120b/-20b but NOT for the large Qwen MoE reasoners.
# Measured on Qwen3.5-397B-A17B: max_tokens=2500 → finish_reason=length,
# content_len=0 (cut off while thinking); max_tokens=12000 → finish_reason=stop,
# content_len=500.
#
# Headroom first: do not set the barely measured minimum. Benchmark over 4 input
# lengths (48-330 tokens) plus a stress prompt at temperature 0.9: input length
# does not correlate with reasoning consumption (short underspecified prompts
# brood the most), the peak was ~6000 completion tokens, and budget only counts
# when actually consumed. Hence a fixed generous headroom (24000 = ~4x the peak).
# It is far below every context window. Add new large reasoners here.
# Matching works like _REASONING_MODEL_MARKERS: the first marker wins.
_REASONING_MODEL_HIGH_FLOOR: Final[dict[str, int]] = {
    "qwen3.": 24000,
}


def reasoning_token_floor(model_name: str | None, default_floor: int) -> int:
    """Model-specific token floor of reasoning models.

    `default_floor` is `settings.reasoning_min_tokens` (default 8000). Models in
    `_REASONING_MODEL_HIGH_FLOOR` (currently the Qwen3.5/3.6 family) use their
    higher measured floor instead. Never returns less than `default_floor`.
    """
    if not model_name:
        return default_floor
    lowered = model_name.strip().lower()
    for marker, high_floor in _REASONING_MODEL_HIGH_FLOOR.items():
        if marker in lowered:
            return max(default_floor, high_floor)
    return default_floor


def is_reasoning_model(model_name: str | None) -> bool:
    """True if `model_name` denotes a reasoning/thinking model.

    There is deliberately exactly ONE source of this truth. Case-insensitive match
    against the model name OR the `provider/model` string (the `provider/` prefix is
    tolerated because `_apply_model_policy` sees the resolved target).
    """
    if not model_name:
        return False
    lowered = model_name.strip().lower()
    if lowered in _REASONING_MODEL_EXCEPTIONS:
        return False
    # provider/model → only the model part matters for the marker search, but the
    # whole string is checked so that e.g. "ovh/gpt-oss-120b" matches.
    return any(marker in lowered for marker in _REASONING_MODEL_MARKERS)



@dataclass
class _ProviderState:
    cooldown_until: float = 0.0


@dataclass(frozen=True)
class _RouteDecision:
    preferred_provider: str
    preferred_model: str
    route_key: str
    # Set when the requested OVH model was removed upstream and redirected to its
    # successor (`preferred_model` is then the successor).
    deprecation: DeprecatedModel | None = None

    def debug_fields(self) -> dict[str, Any]:
        """Extra fields of `route_debug` (response header + log)."""
        if self.deprecation is None:
            return {}
        return {
            "deprecated_model": {
                "requested": self.deprecation.name,
                "successor": self.deprecation.successor,
                "since": self.deprecation.since,
            }
        }


@dataclass(frozen=True)
class _RequestCapabilities:
    stream: bool = False
    tools: bool = False
    parallel_tool_calls: bool = False
    response_format: bool = False
    # Multimodal: True if the payload has at least one image_url content part.
    # Triggers the capability filter that skips providers/models without vision.
    vision: bool = False

    def missing_from(self, provider_capabilities: ProviderCapabilities) -> list[str]:
        missing: list[str] = []
        if self.stream and not provider_capabilities.supports_stream:
            missing.append("stream")
        if self.tools and not provider_capabilities.supports_tools:
            missing.append("tools")
        if self.parallel_tool_calls and not provider_capabilities.supports_parallel_tool_calls:
            missing.append("parallel_tool_calls")
        if self.response_format and not provider_capabilities.supports_response_format:
            missing.append("response_format")
        if self.vision and not provider_capabilities.supports_vision:
            missing.append("vision")
        return missing

    def as_list(self) -> list[str]:
        required: list[str] = []
        if self.stream:
            required.append("stream")
        if self.tools:
            required.append("tools")
        if self.parallel_tool_calls:
            required.append("parallel_tool_calls")
        if self.response_format:
            required.append("response_format")
        if self.vision:
            required.append("vision")
        return required


class ProviderRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._providers: dict[str, BaseProvider] = {}
        self._state: dict[str, _ProviderState] = {}
        # Set by main.py. None (tests, embedding without catalog) = no runtime fallback.
        self.ovh_live_catalog: OvhLiveCatalog | None = None
        for alias in settings.ollama_provider_aliases.split(","):
            if alias.strip():
                PROVIDER_ALIASES[alias.strip().lower()] = "ollama"

    def _build_provider(self, name: str) -> BaseProvider:
        if name == "ovh":
            return OpenAICompatibleProvider(
                name="ovh",
                base_url=self.settings.ovh_base_url,
                api_key=self.settings.ovh_api_key,
                default_model=self.settings.ovh_model,
                timeout_s=self.settings.request_timeout_seconds,
                # OVH rejects `chat_template_kwargs` (e.g. enable_thinking) with 400 on every
                # chat model.
                unsupported_params=OVH_UNSUPPORTED_PARAMS,
            )
        if name == "mistral_lp":
            # Mistral La Plateforme — premium provider.
            # OpenAI-spec-compatible. EU DC (Paris). Bearer token via
            # mistral_lp_api_key. Accessed via aliases `report_premium` /
            # `report_structure`. Pricing ~19.4× higher than OVH Mistral Small —
            # intentional premium path, not the default.
            return OpenAICompatibleProvider(
                name="mistral_lp",
                base_url=self.settings.mistral_lp_base_url,
                api_key=self.settings.mistral_lp_api_key,
                default_model=self.settings.mistral_lp_default_model,
                timeout_s=self.settings.request_timeout_seconds,
            )
        if name == "reranker":
            # TEI sidecar for cross-encoder reranking (bge-reranker-v2-m3): a dedicated
            # self-hosted model for a capability no cloud provider offers.
            return RerankerProvider(
                name="reranker",
                base_url=self.settings.reranker_base_url,
                model=self.settings.reranker_model,
                timeout_s=self.settings.reranker_timeout_s,
            )
        if name == "ollama":
            # Local Ollama (127.0.0.1:11434) serving the local-first tier
            # (local/classify/draft). Native /api/chat with pinned num_ctx, no API key, and
            # NEVER embeddings (enforced both here, via the empty embedding default below, and
            # in OllamaProvider).
            return OllamaProvider(
                name="ollama",
                base_url=self.settings.ollama_base_url,
                default_model=self.settings.ollama_default_model,
                timeout_s=self.settings.ollama_timeout_seconds,
                num_ctx=self.settings.ollama_num_ctx,
            )
        # Custom OpenAI-compatible providers (Baseten, Groq, Together, …)
        # registered via CUSTOM_PROVIDERS. Any OpenAI-API-shaped backend works
        # without a code change.
        custom = self.settings.custom_provider_configs().get(name)
        if custom is not None:
            return OpenAICompatibleProvider(
                name=name,
                base_url=custom["base_url"],
                api_key=custom["api_key"],
                default_model=custom["default_model"],
                timeout_s=self.settings.request_timeout_seconds,
            )
        return StubProvider()

    def get_provider(self, name: str) -> BaseProvider:
        canonical = PROVIDER_ALIASES.get(name, name)
        if canonical not in self._providers:
            self._providers[canonical] = self._build_provider(canonical)
            self._state[canonical] = _ProviderState()
        return self._providers[canonical]

    @staticmethod
    def _normalize_requested_model(raw: str) -> str:
        value = (raw or "").strip()
        if not value:
            return ""
        if value.lower() in {"free-model", "free_model", "default", "auto"}:
            return ""
        return value

    # All known aliases (tier-based + task-based + media)
    _ALL_ALIASES = {
        "xhigh",
        "high",
        "medium",
        "low",
        # Local-first tier: local/classify/draft → Ollama.
        "local",
        "draft",
        "classify",
        "extract",
        "compose",
        "chat",
        "reason",
        "report",
        "ocr",
        "vision",
        "vision_x",
        "image",
        "voice",
        "voice_hq",
        "reason_lite",
        "long_context",
        "reason_mid",
        # Mistral-LP premium aliases
        "report_premium",
        "report_structure",
    }

    def _route_key(self, raw_model: str) -> str:
        normalized = (raw_model or "").strip()
        alias = normalized.lower()
        if alias in ProviderRegistry._ALL_ALIASES:
            return alias
        if "/" in normalized:
            maybe_prefix, _ = normalized.split("/", 1)
            if maybe_prefix in PROVIDER_ALIASES or maybe_prefix in self._custom_provider_names():
                return "prefixed"
        return "default"

    def _custom_provider_names(self) -> set[str]:
        return set(self.settings.custom_provider_configs().keys())

    def _resolve_route_decision(self, raw_model: str) -> _RouteDecision:
        """Resolve the route and redirect models removed at OVH to their successor.

        Bare/`ovh/` passthrough would forward any name to OVH and a removed model would
        end as a 404. The router replaces it with the successor from
        `OVH_DEPRECATED_MODELS`; the decision carries `deprecation` so the client sees it
        in a response header (no silent downgrade).
        """
        decision = self._resolve_route_decision_base(raw_model)
        if decision.preferred_provider != "ovh":
            return decision
        retired = find_deprecated_model(decision.preferred_model)
        if retired is None:
            return decision
        return _RouteDecision(
            preferred_provider=decision.preferred_provider,
            preferred_model=retired.successor,
            route_key=decision.route_key,
            deprecation=retired,
        )

    def _live_fallback_candidates(self, route_key: str) -> list[str]:
        """OVH models a vanished target may fall back to, in order.

        1. the fallback configured for the route (``MODEL_ALIAS_FALLBACK_<TIER>``),
        2. the default model (``medium``), 3. the reasoning model (``reason``).
        OVH targets only: the fallback never switches the provider silently.
        """
        aliases = self.settings.model_alias_map
        candidates: list[str] = []
        for target in (
            self.settings.fallback_model_alias_map.get((route_key or "").lower()) or "",
            aliases.get("medium") or "",
            aliases.get("reason") or "",
        ):
            target = target.strip()
            if "/" not in target:
                continue
            prefix, model = target.split("/", 1)
            if PROVIDER_ALIASES.get(prefix, prefix) != "ovh":
                continue
            if model and model not in candidates:
                candidates.append(model)
        return candidates

    def _apply_live_fallback(self, decision: _RouteDecision) -> _RouteDecision:
        """Target missing from the verified OVH live catalog -> move to a live model.

        OVH removes models without notice and the static successor list
        (``OVH_DEPRECATED_MODELS``) always lags behind. This step catches the day it
        happens. It applies ONLY with a verified catalog (``live`` or ``stale``); without
        a good state nothing is redirected. The redirect is visible: same response header
        as for known removals, plus a log event.
        """
        catalog = self.ovh_live_catalog
        if catalog is None or decision.preferred_provider != "ovh":
            return decision
        snapshot = catalog.peek()
        if not snapshot.verified or snapshot.has(decision.preferred_model):
            return decision
        for candidate in self._live_fallback_candidates(decision.route_key):
            if candidate != decision.preferred_model and snapshot.has(candidate):
                logger.warning(
                    "OVH-Modell %s fehlt im Live-Katalog (%s) — Laufzeit-Fallback auf %s (Route %s)",
                    decision.preferred_model, snapshot.status, candidate, decision.route_key,
                )
                return _RouteDecision(
                    preferred_provider=decision.preferred_provider,
                    preferred_model=candidate,
                    route_key=decision.route_key,
                    deprecation=DeprecatedModel(
                        name=decision.preferred_model,
                        successor=candidate,
                        since=time.strftime("%Y-%m-%d", time.gmtime(snapshot.fetched_at or time.time())),
                        reason="im OVH-Live-Katalog nicht vorhanden; Laufzeit-Fallback",
                    ),
                )
        return decision

    async def _resolve_route_for_request(self, raw_model: str) -> _RouteDecision:
        """Route resolution for real requests: refresh the live catalog (TTL cache), then fall back.

        ``resolve_target`` (model list, diagnostics) deliberately skips this step: a dead
        alias target must stay visible there as ``unavailable_aliases``.
        """
        decision = self._resolve_route_decision(raw_model)
        catalog = self.ovh_live_catalog
        if catalog is None or decision.preferred_provider != "ovh":
            return decision
        try:
            await catalog.snapshot()
        except Exception:  # the catalog must never break a request
            logger.warning("OVH-Live-Katalog: Auffrischen im Anfragepfad scheiterte", exc_info=True)
        return self._apply_live_fallback(decision)

    def resolve_target(self, raw_model: str) -> tuple[str, str, DeprecatedModel | None]:
        """Public: ``(provider, upstream_model, deprecation)`` for an alias or name."""
        decision = self._resolve_route_decision(raw_model)
        return decision.preferred_provider, decision.preferred_model, decision.deprecation

    def _resolve_route_decision_base(self, raw_model: str) -> _RouteDecision:
        normalized_raw = (raw_model or "").strip()
        alias = normalized_raw.lower()
        alias_target = OPENAI_COMPAT_MODEL_ALIASES.get(alias)
        alias = alias_target if isinstance(alias_target, str) else alias
        if alias in self._ALL_ALIASES:
            route_key = alias
        elif isinstance(alias_target, str) and "/" in alias_target:
            route_key = "prefixed"
        else:
            route_key = self._route_key(normalized_raw)
        # Single source of truth (app/config.py:model_alias_map) — shared with
        # GET /v1/models so routable aliases and advertised aliases never drift.
        tier_alias_target = self.settings.model_alias_map.get(alias)
        if tier_alias_target and tier_alias_target.lower() not in self._ALL_ALIASES:
            normalized_raw = tier_alias_target.strip()
        elif alias_target and alias not in self._ALL_ALIASES:
            normalized_raw = alias_target.strip()

        # For non-tier, non-prefixed requests: only fall back to the `low`
        # alias when the caller sent a real empty/auto/default sentinel
        # (normalized_raw is "" — see _normalize_requested_model). A bare raw
        # model name (e.g. "Qwen3.5-397B-A17B", no known alias, no known
        # provider prefix) is passed through VERBATIM to the primary
        # provider instead of being silently downgraded to `low`.
        #
        # Rationale: every client should be able to use ANY OVH model, including new or
        # unlisted ones, as with OpenAI/OpenRouter. More expensive is fine (metering
        # handles it), but no silent downgrade to a weaker model. A real typo becomes a
        # 4xx/5xx from upstream instead of a quietly wrong answer from `low`. Only the
        # explicit sentinel case (empty/`default`/`auto`/`free-model`) falls back to
        # `low`.
        if route_key == "default" and not self._normalize_requested_model(normalized_raw):
            low_target = (self.settings.model_alias_low or "").strip()
            if low_target:
                normalized_raw = low_target

        if "/" in normalized_raw:
            maybe_prefix, model = normalized_raw.split("/", 1)
            if maybe_prefix in PROVIDER_ALIASES:
                return _RouteDecision(
                    preferred_provider=PROVIDER_ALIASES[maybe_prefix],
                    preferred_model=self._normalize_requested_model(model),
                    route_key=route_key,
                )
            if maybe_prefix in self._custom_provider_names():
                return _RouteDecision(
                    preferred_provider=maybe_prefix,
                    preferred_model=self._normalize_requested_model(model),
                    route_key=route_key,
                )
        return _RouteDecision(
            preferred_provider=PROVIDER_ALIASES.get(
                self.settings.effective_primary_provider, "stub"
            ),
            preferred_model=self._normalize_requested_model(normalized_raw),
            route_key=route_key,
        )

    def _resolve_route(self, raw_model: str) -> tuple[str, str]:
        decision = self._resolve_route_decision(raw_model)
        return decision.preferred_provider, decision.preferred_model

    def _fallback_chain(self, preferred_provider: str) -> list[str]:
        chain = [preferred_provider]
        for provider in self.settings.fallback_provider_list:
            canonical = PROVIDER_ALIASES.get(provider, provider)
            if canonical not in chain:
                chain.append(canonical)
        return chain

    def _fallback_chain_for_route(self, preferred_provider: str, route_key: str) -> list[str]:
        chain = [preferred_provider]
        for provider in self.settings.fallback_provider_list_for_route(route_key):
            canonical = PROVIDER_ALIASES.get(provider, provider)
            if canonical not in chain:
                chain.append(canonical)
        return chain

    def _fallback_chain_for_request(self, preferred_provider: str, raw_model: str) -> list[str]:
        route = self._resolve_route_decision(raw_model)
        return self._fallback_chain_for_route(preferred_provider, route.route_key)

    def _default_model_for_provider(
        self,
        provider_name: str,
        *,
        prefer_fast: bool = False,
        is_embedding: bool = False,
        is_vision: bool = False,
    ) -> str:
        if provider_name == "ovh":
            if is_embedding:
                return self.settings.ovh_embedding_model
            if is_vision:
                return self.settings.ovh_vision_model
            return self.settings.ovh_model
        if provider_name == "mistral_lp":
            # Mistral has no embedding/vision defaults here: embeddings go to OVH, Pixtral
            # (vision) must be requested explicitly.
            if is_embedding or is_vision:
                return ""
            return self.settings.mistral_lp_default_model
        if provider_name == "ollama":
            # Ollama serves chat only. Returning "" for is_embedding is the load-bearing
            # guard: the embedding route filters out any provider whose embedding default is
            # empty, so Ollama can never be picked for /v1/embeddings even if it were listed.
            # Vision is likewise empty — the local models run text only.
            if is_embedding or is_vision:
                return ""
            return self.settings.ollama_default_model
        return ""

    @staticmethod
    def _payload_has_image(payload: dict[str, Any]) -> bool:
        """True if any message holds an image_url content block.

        OpenAI format: messages[i].content may be a list of parts, each with
        type="text" or type="image_url". type="input_image" (newer convention) is
        recognised too.
        """
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in ("image_url", "input_image", "image"):
                    return True
        return False

    @classmethod
    def _request_capabilities(
        cls, payload: dict[str, Any], *, stream: bool
    ) -> _RequestCapabilities:
        tools = payload.get("tools")
        has_tools = isinstance(tools, list) and len(tools) > 0
        return _RequestCapabilities(
            stream=stream,
            tools=has_tools,
            parallel_tool_calls=has_tools and bool(payload.get("parallel_tool_calls")),
            response_format=isinstance(payload.get("response_format"), dict),
            vision=cls._payload_has_image(payload),
        )

    @staticmethod
    def _provider_missing_capabilities(
        provider_name: str,
        provider: BaseProvider,
        required: _RequestCapabilities,
        overrides: dict[str, ProviderCapabilities] | None = None,
    ) -> list[str]:
        profile = resolve_provider_capability_profile(provider_name, provider, overrides=overrides)
        return required.missing_from(profile.capabilities)

    @staticmethod
    def _model_missing_capabilities(
        provider_name: str,
        model_name: str,
        required: _RequestCapabilities,
    ) -> list[str]:
        """Per-model capability check (finer than provider level).

        Currently vision only: a provider with supports_vision=True often has just some
        of its models vision capable. Another model + an image is a mismatch here, not a
        502 from upstream.
        """
        missing: list[str] = []
        if required.vision and not model_supports_vision(provider_name, model_name):
            missing.append("vision")
        return missing

    # Task aliases that should prefer fast non-reasoning models on fallback
    _FAST_TASK_ALIASES = {"classify", "extract", "compose", "chat"}
    # Vision/OCR aliases route to vision-specific defaults on fallback.
    _VISION_ALIASES = {"ocr", "vision"}

    def _model_for_candidate(
        self,
        preferred_provider: str,
        candidate_provider: str,
        preferred_model: str,
        route_key: str = "",
    ) -> str:
        # Keep explicit model on preferred provider; on fallback switch to provider default.
        if candidate_provider == preferred_provider:
            if preferred_model and preferred_model.strip():
                return preferred_model
            return self._default_model_for_provider(
                candidate_provider, is_vision=route_key in self._VISION_ALIASES
            )
        # Cross-provider failover: prefer an explicit per-tier target model so a
        # reasoning request stays a reasoning request on the secondary (e.g. OVH
        # reason/gpt-oss-120b → mistral_lp/mistral-large-latest) instead of
        # silently dropping to the secondary's cheap default. Only applies when
        # the configured target's provider prefix matches THIS candidate — so a
        # mistral_lp-targeted override never leaks onto an unrelated fallback
        # provider further down the chain.
        configured = self._configured_fallback_model(candidate_provider, route_key)
        if configured:
            return configured
        # Task aliases prefer fast non-reasoning models on Together.ai fallback
        prefer_fast = route_key in self._FAST_TASK_ALIASES
        return self._default_model_for_provider(
            candidate_provider,
            prefer_fast=prefer_fast,
            is_vision=route_key in self._VISION_ALIASES,
        )

    def _configured_fallback_model(
        self, candidate_provider: str, route_key: str
    ) -> str:
        """Resolve the configured cross-provider failover model for a route.

        Reads ``Settings.fallback_model_alias_map`` (``MODEL_ALIAS_FALLBACK_*``).
        The entry is ``provider/model``; we honour it only when its provider
        prefix resolves to the candidate currently being tried. Returns ``""``
        when nothing is configured or the prefix targets a different provider —
        in which case the caller falls back to the provider-default behaviour.
        """
        target = self.settings.fallback_model_alias_map.get((route_key or "").lower())
        if not target:
            return ""
        target = target.strip()
        if "/" in target:
            prefix, model = target.split("/", 1)
            if PROVIDER_ALIASES.get(prefix, prefix) != candidate_provider:
                return ""
            return self._normalize_requested_model(model)
        # Prefix-less target: a bare model name applies to whichever secondary
        # provider is being tried (rare, but lets a single-secondary setup omit
        # the redundant prefix).
        return self._normalize_requested_model(target)

    def _is_cooling_down(self, provider_name: str, *, scope: str = "") -> bool:
        key = f"{provider_name}:{scope}" if scope else provider_name
        state = self._state.get(key)
        if state and state.cooldown_until > time.time():
            return True
        # Ollama is ONE local host: if it hangs for one alias it hangs for all.
        host_state = self._state.get(self._OLLAMA_HOST_KEY) if provider_name == "ollama" else None
        return bool(host_state and host_state.cooldown_until > time.time())

    def _apply_model_policy(
        self,
        model_name: str,
        payload: dict[str, Any],
        *,
        ctx: ProviderRequestContext | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Model policy: payload pass-through, no max_tokens override.

        OVH AI Endpoints respect the client's `max_tokens` natively (with their own model
        cap). There is no forced max_tokens, response_format or injected prompt, and no
        general floor: raising small values caused 422 cascades on json_schema calls.

        The health probe marker is kept for logging/telemetry without changing
        behaviour.

        The ONLY override is the reasoning model token floor. Reasoning models
        (gpt-oss-120b/-20b, o1/o3/o4, r1, GLM/Qwen preserved thinking, ...) spend
        thinking tokens BEFORE the answer out of the SAME max_tokens budget. If the
        client value is too small the final (JSON) body comes back empty or truncated, so
        max_tokens is raised to max(client_value, floor) — only raised, never capped.
        `floor` is `settings.reasoning_min_tokens` (default 8000), raised further per
        model by `reasoning_token_floor()`. Health probes are exempt (max_tokens=5 stays
        cheap). Non-reasoning models pass through unchanged.
        """
        policy: dict[str, Any] = {}
        is_health_probe = ctx is not None and getattr(ctx, "is_health_probe", False)
        if is_health_probe:
            policy["health_probe_bypass"] = True

        adjusted = dict(payload)
        if not is_health_probe and is_reasoning_model(model_name):
            base_floor = int(self.settings.reasoning_min_tokens)
            floor = reasoning_token_floor(model_name, base_floor)
            if floor > 0:
                client_value = adjusted.get("max_tokens")
                current = int(client_value) if isinstance(client_value, int) else 0
                if current < floor:
                    adjusted["max_tokens"] = floor
                    policy["reasoning_floor_applied"] = True
                    policy["reasoning_floor_from"] = client_value
                    policy["reasoning_floor_to"] = floor
        return adjusted, policy

    @staticmethod
    def _strip_think_block(value: str, *, on_unclosed: str = "rest") -> str:
        """Remove a leading `<think>...</think>` block from `value`.

        `on_unclosed` controls what happens without a closing tag:
        - "rest" (default, case A/reasoning field): everything after `<think>` is
          returned as the best available content — the reasoning field is only a
          fallback signal and "some text" beats an empty answer.
        - "empty" (case B/content field): returns "". The <think> block already IS the
          whole content; without a closing tag there is no final answer, and a half
          finished thought must not be passed on as one.
        """
        stripped = value.strip()
        if not stripped.startswith("<think>"):
            return stripped
        end = stripped.find("</think>")
        if end != -1:
            return stripped[end + len("</think>") :].strip()
        if on_unclosed == "empty":
            return ""
        return stripped[len("<think>") :].strip()

    @staticmethod
    def _lift_reasoning_to_content(data: dict[str, Any]) -> bool:
        """Safety net for truncated reasoning answers — NOT the real fix, which is
        `reasoning_token_floor()` / `settings.reasoning_min_tokens` (see
        `_apply_model_policy`).

        Root cause: reasoning models write `content` ONLY when they finish thinking
        within max_tokens and still have budget for the answer (then `content` and
        `reasoning`/`reasoning_content` are cleanly separated, no lift needed). With too
        little budget they stop mid thought (`finish_reason=length`) and `content` stays
        empty, so this is mainly a BUDGET problem, not a formatting quirk. Measured on
        Qwen3.5-397B-A17B: max_tokens=2500 → content_len=0, reasoning_len=8460,
        finish_reason=length; max_tokens=12000 → finish_reason=stop, content_len=500,
        reasoning_len=12950.

        The lift remains for cases where the floor still is not enough (a client value
        overrides it, or a new model not yet listed needs more).

        Model AGNOSTIC: both cases are detected from the response structure alone, since
        passthrough models may carry unknown names.

        Case A (seen with `gpt-oss-20b`, `Qwen3.5-9B`): `message.reasoning` (or
        `reasoning_content`) is filled but `message.content=""` — cut off mid thought.
        Case B (seen with `Qwen3.5-397B-A17B`): the same truncation, but the unfinished
        `<think>...</think>` block arrives IN `content`.

        Fix (safety net, does NOT replace the floor): case A copies the reasoning to
        `content` (without `<think>` wrapper) — at worst an unfinished torso instead of
        nothing. Case B strips the `<think>` block from `content`. The original
        reasoning field (case A) is kept for telemetry/audit; consumers read `content`
        as usual.

        Returns True if a lift or strip happened.
        """
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return False
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message", {})
        if not isinstance(message, dict):
            return False
        content = message.get("content")
        # Tool calls: a legitimate answer without content text
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            return False
        # Case B: <think> sits directly in the (non-empty) content field.
        if isinstance(content, str) and content.strip().startswith("<think>"):
            stripped = ProviderRegistry._strip_think_block(content, on_unclosed="empty")
            if stripped and stripped != content.strip():
                message["content"] = stripped
                return True
            # No closing tag → an entire thought process, no final content. Falls through to
            # _is_empty_content() (content stays as is, otherwise an unfinished thought would
            # count as an answer).
            return False
        if isinstance(content, str) and content.strip():
            return False  # content already filled, no lift needed
        # Case A: content empty, search the reasoning fields as fallback.
        # OVH uses both spellings.
        for reasoning_field in ("reasoning_content", "reasoning"):
            value = message.get(reasoning_field)
            if isinstance(value, str) and value.strip():
                stripped = ProviderRegistry._strip_think_block(value)
                if stripped:
                    message["content"] = stripped
                    return True
        return False

    @staticmethod
    def _is_empty_content(data: dict[str, Any]) -> bool:
        """Detect null/empty content in the provider response (guard against provider bugs).

        Run `_lift_reasoning_to_content()` first, so that reasoning models whose output
        is in the `reasoning` field are not wrongly marked empty.
        """
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return True
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message", {})
        if not isinstance(message, dict):
            return True
        content = message.get("content")
        # Tool call responses legitimately have no content
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            return False
        return content is None or (isinstance(content, str) and not content.strip())

    @staticmethod
    def _finish_reason_of(data: dict[str, Any]) -> str | None:
        """`finish_reason` of the first choice, or None if not determinable.

        `length` means the upstream cut at the max_tokens budget. For reasoning models
        that is the symptom of the root cause (thinking used up the budget); the caller
        makes it visible instead of silently passing on an empty or truncated `{}`.
        """
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0] if isinstance(choices[0], dict) else {}
        reason = first.get("finish_reason")
        return reason if isinstance(reason, str) else None

    def _cooldown_seconds_for(self, scope: str, exc: ProviderError | None) -> int:
        """Differentiated cooldown per scope and error type.

        - Rate limit (HTTP 429): always a long cooldown (protects free tiers).
        - OCR/vision scope: short cooldown (10 s default), because batch OCR runs 8 in
          parallel and a single transient error must not block the provider for 30 s.
        - Otherwise: global default (30 s).
        """
        if exc is not None and exc.status_code == 429:
            return int(self.settings.provider_cooldown_seconds_rate_limited)
        if scope in {"ocr", "vision"}:
            return int(self.settings.provider_cooldown_seconds_ocr)
        return int(self.settings.provider_cooldown_seconds)

    _OLLAMA_HOST_KEY: Final[str] = "ollama:__host__"
    _OLLAMA_HOST_DOWN_CODES: Final[frozenset[str]] = frozenset(
        {"upstream_timeout", "upstream_network_error"}
    )

    def _cooldown_seconds_for_provider(
        self, provider_name: str, scope: str, exc: ProviderError | None
    ) -> int:
        """Like ``_cooldown_seconds_for``, but Ollama hangs block for longer.

        An Ollama running into timeouts/network errors should not cost another time
        budget every 5 s but wait ``ollama_cooldown_seconds``.
        """
        base = self._cooldown_seconds_for(scope, exc)
        if provider_name == "ollama" and exc is not None and exc.code in self._OLLAMA_HOST_DOWN_CODES:
            return max(base, int(self.settings.ollama_cooldown_seconds))
        return base

    # Request-specific validation errors of the upstream. ONE client's broken payload
    # (e.g. prompt > context window -> OVH 400 "max_tokens must be at least 1") must
    # NOT block the provider for everyone. These statuses mean "this request is
    # invalid", not "the provider is down" -> no cooldown.
    # Cooldown stays for: 429 (own path), 5xx, timeout/connection errors (504/502
    # upstream_*), auth errors (401/403).
    _PAYLOAD_ERROR_STATUSES: frozenset[int] = frozenset({400, 404, 413, 422})

    def _start_cooldown(
        self,
        provider_name: str,
        *,
        scope: str = "",
        exc: ProviderError | None = None,
    ) -> None:
        # Never cooldown the stub — it always fails by design, and cooldown
        # would poison the "all providers in cooldown" error path.
        if provider_name == "stub":
            return
        # No cooldown for request-specific payload validation errors: a single
        # consumer's broken request must not lock the provider for everyone.
        if exc is not None:
            provider_status = (
                (exc.details or {}).get("provider_status")
                if isinstance(exc.details, dict)
                else None
            )
            if provider_status in self._PAYLOAD_ERROR_STATUSES:
                log_event(
                    logger,
                    "cooldown_skipped_payload_error",
                    provider=provider_name,
                    scope=scope or "global",
                    provider_status=provider_status,
                    error_code=exc.code,
                    error_message=str(exc)[:500],
                )
                return
        # Scope-based cooldowns: an embedding failure must NOT block chat calls.
        # Key format: "provider_name:scope" (e.g. "ovh:embeddings").
        # Empty scope = legacy global cooldown for backward compat.
        key = f"{provider_name}:{scope}" if scope else provider_name
        state = self._state.setdefault(key, _ProviderState())
        state.cooldown_until = time.time() + self._cooldown_seconds_for_provider(
            provider_name, scope, exc
        )
        if (
            provider_name == "ollama"
            and exc is not None
            and exc.code in self._OLLAMA_HOST_DOWN_CODES
        ):
            self._state.setdefault(self._OLLAMA_HOST_KEY, _ProviderState()).cooldown_until = (
                state.cooldown_until
            )

    def _should_try_ollama_default_model(
        self,
        candidate_provider: str,
        attempted_model: str,
        exc: ProviderError,
    ) -> bool:
        """
        Retry once on Ollama with configured default model when explicit model is missing.
        """
        if candidate_provider != "ollama":
            return False
        fallback_model = self._default_model_for_provider("ollama")
        if not fallback_model or fallback_model == attempted_model:
            return False

        text = str(exc).lower()
        provider_response = (
            ((exc.details or {}).get("provider_response") or {})
            if isinstance(exc.details, dict)
            else {}
        )
        response_blob = json.dumps(provider_response, ensure_ascii=True).lower()
        haystack = f"{text} {response_blob}"
        return all(marker in haystack for marker in ("model", "not found")) or (
            "unknown model" in haystack
        )

    def _should_try_intra_provider_model_fallback(
        self,
        candidate_provider: str,
        attempted_model: str,
        route_key: str,
        exc: ProviderError,
    ) -> bool:
        """Same-provider model swap on a transient upstream failure.

        OVH AI Endpoints run each model on its own upstream pool; one pool can answer
        502/503 while sibling pools on the same key are fine. Without this step a
        single-provider setup (``fallback_providers_chat = "ovh"``) would fail after
        ``provider_max_retries`` retries against the SAME broken pool.

        Reuses the ``fallback_<tier>`` configuration: ``MODEL_ALIAS_FALLBACK_CHAT`` may
        point at another ``ovh/<model>`` or at a real secondary provider. This method only
        decides WHETHER to swap; ``_configured_fallback_model`` resolves WHICH model.

        Deliberately narrow: only retryable, non-validation errors (5xx/timeout/network,
        the class ``_start_cooldown`` treats as a provider problem) trigger it. A 4xx from
        a bad payload would fail identically on the other model.
        """
        if not exc.retryable:
            return False
        provider_status = (
            (exc.details or {}).get("provider_status")
            if isinstance(exc.details, dict)
            else None
        )
        if provider_status in self._PAYLOAD_ERROR_STATUSES:
            return False
        fallback_model = self._configured_fallback_model(candidate_provider, route_key)
        return bool(fallback_model) and fallback_model != attempted_model

    def _ctx_for_candidate(
        self,
        ctx: ProviderRequestContext,
        candidate: str,
        fallback_chain: list[str],
    ) -> ProviderRequestContext:
        """Time budget for Ollama while a fallback still follows in the chain.

        Ollama runs locally and can hang without closing the port (model not loading, GPU
        busy): httpx then waits ``ollama_timeout_seconds`` (300 s) times
        ``provider_max_retries + 1`` attempts, long after the client gave up. With OVH
        behind it the short ``ollama_fallback_timeout_seconds`` applies; if Ollama is the
        last candidate the long timeout stays (waiting pays off).
        """
        if candidate != "ollama":
            return ctx
        budget = int(self.settings.ollama_fallback_timeout_seconds)
        if budget <= 0:
            return ctx
        if candidate not in fallback_chain[:-1]:
            return ctx
        return replace(ctx, timeout_s=float(budget))

    async def _first_chunk(
        self,
        stream: AsyncIterator[bytes],
        call_ctx: ProviderRequestContext,
        candidate: str,
    ) -> bytes:
        """First stream chunk, waiting at most ``call_ctx.timeout_s`` (if set)."""
        if not call_ctx.timeout_s:
            return await anext(stream)
        try:
            return await asyncio.wait_for(anext(stream), timeout=call_ctx.timeout_s)
        except TimeoutError as exc:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
            raise ProviderError(
                f"{candidate} timeout (kein erster Chunk in {call_ctx.timeout_s:.0f}s)",
                status_code=504,
                code="upstream_timeout",
                retryable=True,
            ) from exc

    def _hedge_delay_for(
        self,
        provider: BaseProvider,
        fn_name: str,
        args: tuple[Any, ...],
        retry_timeouts: bool,
    ) -> float:
        """Hedging delay (s) of a non-stream chat call; 0 = no hedging.

        ``retry_timeouts=False`` means the router set a hard time budget (Ollama
        fallback); then the budget applies, not hedging.
        """
        if fn_name != "chat_completions" or not retry_timeouts:
            return 0.0
        if not getattr(provider, "hedgeable", False):
            return 0.0
        payload = args[0] if args and isinstance(args[0], dict) else {}
        return hedge_delay_seconds(
            payload,
            floor_s=float(self.settings.provider_hedge_after_seconds),
            min_tokens_per_second=float(self.settings.provider_hedge_min_tokens_per_second),
            default_output_tokens=int(self.settings.provider_hedge_default_output_tokens),
        )

    def _timeout_exhausted_budget(
        self, provider: BaseProvider, exc: ProviderError, elapsed_s: float
    ) -> bool:
        """Did this attempt use up its WHOLE time budget (provider timeout)?

        A timeout that cost the full budget (default 120 s) is not retried: the client is
        long past its own timeout and another 120 s only keeps the worker and upstream
        quota busy. Fast errors (connection refused, 5xx) and short budgets (Ollama
        fallback) stay retryable; hedging catches the latency tail BEFORE the timeout.
        """
        if exc.code != "upstream_timeout":
            return False
        budget = float(
            getattr(provider, "timeout_s", None) or self.settings.request_timeout_seconds
        )
        return budget > 0 and elapsed_s >= budget * 0.9

    async def _open_stream(
        self,
        provider: BaseProvider,
        payload: dict[str, Any],
        call_ctx: ProviderRequestContext,
        candidate: str,
    ) -> tuple[AsyncIterator[bytes], bytes]:
        """Open the stream and fetch the first chunk; if it hangs, a second stream is sent.

        Hedging only for ``hedgeable`` providers without their own time budget
        (``call_ctx.timeout_s`` set = Ollama path with a hard limit). The first stream to
        yield a chunk wins; the other is closed.
        """
        hedge_s = float(self.settings.provider_stream_hedge_after_seconds)
        if hedge_s <= 0 or call_ctx.timeout_s or not getattr(provider, "hedgeable", False):
            stream = provider.chat_completions_stream(payload, call_ctx)
            return stream, await self._first_chunk(stream, call_ctx, candidate)

        async def attempt() -> tuple[AsyncIterator[bytes], bytes]:
            stream = provider.chat_completions_stream(payload, call_ctx)
            try:
                return stream, await self._first_chunk(stream, call_ctx, candidate)
            except BaseException:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()
                raise

        async def discard(opened: tuple[AsyncIterator[bytes], bytes]) -> None:
            aclose = getattr(opened[0], "aclose", None)
            if aclose is not None:
                await aclose()

        def on_hedge() -> None:
            log_event(
                logger,
                "provider_hedged",
                request_id=call_ctx.request_id,
                stream=True,
                provider=candidate,
                hedge_after_s=hedge_s,
            )

        return await hedged(attempt, hedge_s, on_hedge=on_hedge, discard=discard)

    async def _run_with_retry(
        self,
        provider: BaseProvider,
        fn_name: str,
        *args: Any,
        retry_timeouts: bool = True,
        **kwargs: Any,
    ):
        attempts = self.settings.provider_max_retries + 1
        last_exc: Exception | None = None
        hedge_s = self._hedge_delay_for(provider, fn_name, args, retry_timeouts)

        def on_hedge() -> None:
            ctx_arg = args[1] if len(args) > 1 else None
            log_event(
                logger,
                "provider_hedged",
                request_id=getattr(ctx_arg, "request_id", None),
                stream=False,
                provider=getattr(provider, "name", "?"),
                model=args[0].get("model") if args and isinstance(args[0], dict) else None,
                hedge_after_s=hedge_s,
            )

        for attempt in range(attempts):
            attempt_started = time.monotonic()
            try:
                fn = getattr(provider, fn_name)
                if hedge_s > 0:
                    return await hedged(lambda: fn(*args, **kwargs), hedge_s, on_hedge=on_hedge)
                return await fn(*args, **kwargs)
            except ProviderError as exc:
                last_exc = exc
                if not exc.retryable or attempt == attempts - 1:
                    break
                if not retry_timeouts and exc.code == "upstream_timeout":
                    break
                if self._timeout_exhausted_budget(
                    provider, exc, time.monotonic() - attempt_started
                ):
                    break
                # Exponential backoff with cap.
                await asyncio.sleep(
                    min(
                        self.settings.provider_retry_backoff_seconds * (2**attempt),
                        self.settings.provider_retry_backoff_cap_seconds,
                    )
                )

        if isinstance(last_exc, ProviderError):
            raise last_exc
        raise ProviderError("provider request failed", retryable=False)

    async def chat_completions(
        self,
        raw_model: str,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        route = await self._resolve_route_for_request(raw_model)
        provider_name = route.preferred_provider
        resolved_model = route.preferred_model
        fallback_chain = self._fallback_chain_for_route(provider_name, route.route_key)
        required_capabilities = self._request_capabilities(payload, stream=False)

        last_error: ProviderError | None = None
        capability_error: ProviderError | None = None
        for candidate in fallback_chain:
            provider = self.get_provider(candidate)
            call_ctx = self._ctx_for_candidate(ctx, candidate, fallback_chain)
            capability_profile = resolve_provider_capability_profile(
                candidate,
                provider,
                overrides=self.settings.provider_capability_overrides_map,
            )
            missing_capabilities = self._provider_missing_capabilities(
                candidate,
                provider,
                required_capabilities,
                overrides=self.settings.provider_capability_overrides_map,
            )
            if missing_capabilities:
                log_event(
                    logger,
                    "route_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    reason="capability_mismatch",
                    candidate_capabilities=capability_profile.capabilities.__dict__,
                    candidate_verification_level=capability_profile.verification_level,
                    missing_capabilities=missing_capabilities,
                    required_capabilities=required_capabilities.as_list(),
                )
                capability_error = ProviderError(
                    f"{candidate} does not support required capabilities: {', '.join(missing_capabilities)}",
                    status_code=400,
                    code="unsupported_capabilities",
                    retryable=False,
                    details={
                        "candidate_provider": candidate,
                        "candidate_capabilities": capability_profile.capabilities.__dict__,
                        "candidate_verification_level": capability_profile.verification_level,
                        "missing_capabilities": missing_capabilities,
                        "required_capabilities": required_capabilities.as_list(),
                    },
                )
                continue
            candidate_model = self._model_for_candidate(
                preferred_provider=provider_name,
                candidate_provider=candidate,
                preferred_model=resolved_model,
                route_key=route.route_key,
            )
            # Model-level capability check (e.g. OVH/Llama-70B + image → mismatch, because
            # Llama-70B is not a vision model). Only if the provider-level check above passed,
            # otherwise the same mismatch would be logged twice.
            model_missing = self._model_missing_capabilities(
                candidate, candidate_model, required_capabilities
            )
            if model_missing:
                log_event(
                    logger,
                    "route_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    candidate_model=candidate_model,
                    reason="model_capability_mismatch",
                    missing_capabilities=model_missing,
                    required_capabilities=required_capabilities.as_list(),
                )
                capability_error = ProviderError(
                    f"{candidate}/{candidate_model} model does not support: {', '.join(model_missing)}",
                    status_code=400,
                    code="unsupported_model_capabilities",
                    retryable=False,
                    details={
                        "candidate_provider": candidate,
                        "candidate_model": candidate_model,
                        "missing_capabilities": model_missing,
                        "required_capabilities": required_capabilities.as_list(),
                    },
                )
                continue
            candidate_payload = dict(payload)
            candidate_payload["model"] = candidate_model
            candidate_payload, policy_debug = self._apply_model_policy(
                candidate_model, candidate_payload, ctx=ctx
            )
            candidate_payload = await fit_payload_images(
                candidate_payload,
                model=candidate_model,
                limits=self.settings.image_max_pixels,
                hard_max_pixels=self.settings.image_hard_max_pixels,
            )
            if self._is_cooling_down(candidate, scope=route.route_key):
                log_event(
                    logger,
                    "route_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    candidate_model=candidate_model,
                    reason="cooldown_active",
                )
                last_error = ProviderError(
                    f"{candidate} is in cooldown",
                    code="provider_cooldown_active",
                    retryable=True,
                )
                continue
            try:
                attempt_model = candidate_model
                attempt_payload = dict(candidate_payload)
                attempt_policy = dict(policy_debug)
                log_event(
                    logger,
                    "route_candidate_attempt",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    candidate_model=attempt_model,
                    candidate_capabilities=capability_profile.capabilities.__dict__,
                    candidate_verification_level=capability_profile.verification_level,
                    policy=attempt_policy,
                )
                data = await self._run_with_retry(
                    provider,
                    "chat_completions",
                    attempt_payload,
                    call_ctx,
                    retry_timeouts=not call_ctx.timeout_s,
                )
                # OVH reasoning models (gpt-oss-20b, Qwen3.5-9B, partly Qwen3-32B) deliver output
                # in `message.reasoning` instead of `message.content`. Lift BEFORE the empty check,
                # otherwise valid answers count as empty and trigger fallback + cooldown.
                if self._lift_reasoning_to_content(data):
                    log_event(
                        logger,
                        "route_reasoning_lifted",
                        request_id=ctx.request_id,
                        raw_model=raw_model,
                        candidate_provider=candidate,
                        candidate_model=attempt_model,
                    )
                # finish_reason=length despite the floor → make it visible in a structured way.
                # Do NOT silently pass on a truncated/empty `{}`: the consumer should see (log or
                # metric) that the budget was not enough even with the floor — a lever for budget
                # tuning OR a lower reasoning_effort (not a blind retry, not a model switch).
                if self._finish_reason_of(data) == "length":
                    log_event(
                        logger,
                        "route_finish_length",
                        request_id=ctx.request_id,
                        stream=False,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        candidate_provider=candidate,
                        candidate_model=attempt_model,
                        is_reasoning_model=is_reasoning_model(attempt_model),
                        max_tokens=attempt_payload.get("max_tokens"),
                        reasoning_floor_applied=bool(
                            attempt_policy.get("reasoning_floor_applied")
                        ),
                    )
                # Guard: treat null/empty content as provider failure → trigger fallback.
                # Some providers answer HTTP 200 with content=null (e.g. too small max_tokens).
                if self._is_empty_content(data):
                    log_event(
                        logger,
                        "route_candidate_failed",
                        request_id=ctx.request_id,
                        stream=False,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        fallback_chain=fallback_chain,
                        candidate_provider=candidate,
                        candidate_model=attempt_model,
                        error_code="empty_content",
                        error_status=200,
                        error_message="Provider returned null/empty content",
                        policy=attempt_policy,
                    )
                    last_error = ProviderError(
                        f"{candidate} returned empty content",
                        status_code=502,
                        code="empty_content",
                        retryable=True,
                    )
                    self._start_cooldown(candidate, scope=route.route_key, exc=last_error)
                    continue
                route_debug = {
                    "raw_model": raw_model,
                    "resolved_provider": provider_name,
                    "resolved_model": resolved_model,
                    "fallback_chain": fallback_chain,
                    **route.debug_fields(),
                    "required_capabilities": required_capabilities.as_list(),
                }
                log_event(
                    logger,
                    "route_candidate_success",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    selected_provider=provider.name,
                    selected_model=attempt_model,
                    fallback_chain=fallback_chain,
                    policy=attempt_policy,
                )
                return provider.name, attempt_model, data, route_debug
            except ProviderError as exc:
                if self._should_try_ollama_default_model(candidate, candidate_model, exc):
                    fallback_model = self._default_model_for_provider("ollama")
                    retry_payload = dict(candidate_payload)
                    retry_payload["model"] = fallback_model
                    retry_payload, retry_policy = self._apply_model_policy(
                        fallback_model, retry_payload, ctx=ctx
                    )
                    retry_policy["ollama_missing_model_fallback_from"] = candidate_model
                    retry_policy["ollama_missing_model_fallback_to"] = fallback_model
                    log_event(
                        logger,
                        "route_candidate_attempt",
                        request_id=ctx.request_id,
                        stream=False,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        fallback_chain=fallback_chain,
                        candidate_provider=candidate,
                        candidate_model=fallback_model,
                        policy=retry_policy,
                    )
                    try:
                        data = await self._run_with_retry(
                            provider,
                            "chat_completions",
                            retry_payload,
                            call_ctx,
                            retry_timeouts=not call_ctx.timeout_s,
                        )
                        route_debug = {
                            "raw_model": raw_model,
                            "resolved_provider": provider_name,
                            "resolved_model": resolved_model,
                            "fallback_chain": fallback_chain,
                            **route.debug_fields(),
                            "required_capabilities": required_capabilities.as_list(),
                        }
                        log_event(
                            logger,
                            "route_candidate_success",
                            request_id=ctx.request_id,
                            stream=False,
                            raw_model=raw_model,
                            resolved_provider=provider_name,
                            resolved_model=resolved_model,
                            selected_provider=provider.name,
                            selected_model=fallback_model,
                            fallback_chain=fallback_chain,
                            policy=retry_policy,
                        )
                        return provider.name, fallback_model, data, route_debug
                    except ProviderError as retry_exc:
                        exc = retry_exc
                elif self._should_try_intra_provider_model_fallback(
                    candidate, candidate_model, route.route_key, exc
                ):
                    fallback_model = self._configured_fallback_model(candidate, route.route_key)
                    retry_payload = dict(candidate_payload)
                    retry_payload["model"] = fallback_model
                    retry_payload, retry_policy = self._apply_model_policy(
                        fallback_model, retry_payload, ctx=ctx
                    )
                    retry_policy["intra_provider_model_fallback_from"] = candidate_model
                    retry_policy["intra_provider_model_fallback_to"] = fallback_model
                    retry_policy["intra_provider_model_fallback_reason"] = exc.code
                    log_event(
                        logger,
                        "route_candidate_attempt",
                        request_id=ctx.request_id,
                        stream=False,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        fallback_chain=fallback_chain,
                        candidate_provider=candidate,
                        candidate_model=fallback_model,
                        policy=retry_policy,
                    )
                    try:
                        data = await self._run_with_retry(
                            provider,
                            "chat_completions",
                            retry_payload,
                            call_ctx,
                            retry_timeouts=not call_ctx.timeout_s,
                        )
                        # Same guards as the primary success path (lift
                        # reasoning-only content, then check for empty) — the
                        # configured fallback model could itself be a
                        # reasoning model, so this must not skip either check.
                        self._lift_reasoning_to_content(data)
                        if not self._is_empty_content(data):
                            route_debug = {
                                "raw_model": raw_model,
                                "resolved_provider": provider_name,
                                "resolved_model": resolved_model,
                                "fallback_chain": fallback_chain,
                                **route.debug_fields(),
                                "required_capabilities": required_capabilities.as_list(),
                            }
                            log_event(
                                logger,
                                "route_candidate_success",
                                request_id=ctx.request_id,
                                stream=False,
                                raw_model=raw_model,
                                resolved_provider=provider_name,
                                resolved_model=resolved_model,
                                selected_provider=provider.name,
                                selected_model=fallback_model,
                                fallback_chain=fallback_chain,
                                policy=retry_policy,
                            )
                            return provider.name, fallback_model, data, route_debug
                        exc = ProviderError(
                            f"{candidate}/{fallback_model} returned empty content"
                            " (intra-provider fallback)",
                            status_code=502,
                            code="empty_content",
                            retryable=True,
                        )
                    except ProviderError as retry_exc:
                        exc = retry_exc
                last_error = exc
                self._start_cooldown(candidate, scope=route.route_key, exc=exc)
                log_event(
                    logger,
                    "route_candidate_failed",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    candidate_model=candidate_model,
                    candidate_capabilities=capability_profile.capabilities.__dict__,
                    candidate_verification_level=capability_profile.verification_level,
                    error_code=exc.code,
                    error_status=exc.status_code,
                    error_message=str(exc),
                    provider_status=_provider_status_of(exc),
                    provider_response=_provider_response_excerpt(exc),
                    policy=policy_debug,
                )
                continue

        raise (
            last_error
            or capability_error
            or ProviderError("no provider available", status_code=503, code="provider_unavailable")
        )

    # Providers with dedicated embedding models configured.
    # OVH only: embeddings run upstream so the vector space stays consistent, never on
    # a local model. Ollama is deliberately not listed; even if it were, its empty
    # is_embedding default and the refusal in OllamaProvider.embeddings() would keep it
    # out of the chain.
    _EMBEDDING_PROVIDERS: tuple[str, ...] = ("ovh",)

    def _resolve_embedding_model(self, raw_model: str) -> str:
        """OVH embedding model for ``raw_model`` — the requested one if allowed.

        Accepts ``bge-m3``, ``ovh/bge-m3`` (any OVH provider alias as prefix),
        case-insensitive, against ``settings.ovh_embedding_model_list``. The
        ``embed`` alias follows ``model_alias_embed``. Everything else
        (empty, OpenAI names, unknown models) gets ``ovh_embedding_model``.
        """
        default = self.settings.ovh_embedding_model
        value = (raw_model or "").strip()
        if value.lower() == "embed":
            value = self.settings.model_alias_embed.strip()
        if "/" in value:
            prefix, rest = value.split("/", 1)
            if PROVIDER_ALIASES.get(prefix.lower()) == "ovh":
                value = rest
        allowed = {m.lower(): m for m in self.settings.ovh_embedding_model_list}
        allowed.setdefault(default.lower(), default)
        return allowed.get(value.lower(), default)

    async def embeddings(
        self,
        raw_model: str,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        # Embedding routing is SEPARATE from chat routing.
        # Only providers with dedicated embedding models are tried.
        # Only providers with dedicated embedding models (OVH + Ollama) are tried.
        fallback_chain = [
            p
            for p in self._EMBEDDING_PROVIDERS
            if self._default_model_for_provider(p, is_embedding=True)
        ]
        if not fallback_chain:
            raise ProviderError(
                "no embedding provider configured",
                status_code=503,
                code="no_embedding_provider",
            )

        last_error: ProviderError | None = None
        for candidate in fallback_chain:
            if self._is_cooling_down(candidate, scope="embeddings"):
                log_event(
                    logger,
                    "embedding_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    candidate_provider=candidate,
                    reason="cooldown_active",
                )
                continue

            provider = self.get_provider(candidate)
            candidate_model = (
                self._resolve_embedding_model(raw_model)
                if candidate == "ovh"
                else self._default_model_for_provider(candidate, is_embedding=True)
            )
            candidate_payload = dict(payload)
            candidate_payload["model"] = candidate_model

            try:
                data = await self._run_with_retry(provider, "embeddings", candidate_payload, ctx)
                route_debug = {
                    "raw_model": raw_model,
                    "selected_provider": candidate,
                    "selected_model": candidate_model,
                    "fallback_chain": fallback_chain,
                }
                log_event(
                    logger,
                    "embedding_success",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    selected_provider=candidate,
                    selected_model=candidate_model,
                )
                return provider.name, candidate_model, data, route_debug
            except ProviderError as exc:
                log_event(
                    logger,
                    "embedding_candidate_failed",
                    request_id=ctx.request_id,
                    stream=False,
                    raw_model=raw_model,
                    candidate_provider=candidate,
                    candidate_model=candidate_model,
                    error_code=exc.code,
                    error_status=exc.status_code,
                    error_message=str(exc),
                    provider_status=_provider_status_of(exc),
                    provider_response=_provider_response_excerpt(exc),
                )
                last_error = exc
                self._start_cooldown(candidate, scope="embeddings", exc=exc)
                continue

        raise (
            last_error
            or ProviderError(
                "no embedding provider available",
                status_code=503,
                code="embedding_provider_unavailable",
            )
        )

    # One rerank engine per registry (strategy chain, budget, score cache).
    _rerank_engine: RerankEngine | None = None

    async def rerank(
        self,
        raw_model: str,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        """Reranking as a strategy chain with latency budget and score cache.

        The logic lives in ``app.providers.reranker.RerankEngine`` (strategies
        ``cross_encoder`` / ``embedding`` / ``llm`` / ``embedding_llm``). The router only
        provides the cooldown helpers (scope ``rerank:<strategy>``) and the providers
        (``ovh``, ``reranker``).

        Returns ``(provider_name, resolved_model, data, route_debug)``.
        """
        if self._rerank_engine is None:
            self._rerank_engine = RerankEngine(self)
        return await self._rerank_engine.run(raw_model, payload, ctx)

    async def chat_completions_stream(
        self,
        raw_model: str,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> tuple[str, str, AsyncIterator[bytes], dict[str, Any]]:
        route = await self._resolve_route_for_request(raw_model)
        provider_name = route.preferred_provider
        resolved_model = route.preferred_model
        fallback_chain = self._fallback_chain_for_route(provider_name, route.route_key)
        required_capabilities = self._request_capabilities(payload, stream=True)

        last_error: ProviderError | None = None
        capability_error: ProviderError | None = None

        for candidate in fallback_chain:
            provider = self.get_provider(candidate)
            call_ctx = self._ctx_for_candidate(ctx, candidate, fallback_chain)
            capability_profile = resolve_provider_capability_profile(
                candidate,
                provider,
                overrides=self.settings.provider_capability_overrides_map,
            )
            missing_capabilities = self._provider_missing_capabilities(
                candidate,
                provider,
                required_capabilities,
                overrides=self.settings.provider_capability_overrides_map,
            )
            if missing_capabilities:
                log_event(
                    logger,
                    "route_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=True,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    reason="capability_mismatch",
                    candidate_capabilities=capability_profile.capabilities.__dict__,
                    candidate_verification_level=capability_profile.verification_level,
                    missing_capabilities=missing_capabilities,
                    required_capabilities=required_capabilities.as_list(),
                )
                capability_error = ProviderError(
                    f"{candidate} does not support required capabilities: {', '.join(missing_capabilities)}",
                    status_code=400,
                    code="unsupported_capabilities",
                    retryable=False,
                    details={
                        "candidate_provider": candidate,
                        "candidate_capabilities": capability_profile.capabilities.__dict__,
                        "candidate_verification_level": capability_profile.verification_level,
                        "missing_capabilities": missing_capabilities,
                        "required_capabilities": required_capabilities.as_list(),
                    },
                )
                continue
            candidate_model = self._model_for_candidate(
                preferred_provider=provider_name,
                candidate_provider=candidate,
                preferred_model=resolved_model,
                route_key=route.route_key,
            )
            # Model-level capability check (e.g. OVH/Llama-70B + image → mismatch).
            model_missing = self._model_missing_capabilities(
                candidate, candidate_model, required_capabilities
            )
            if model_missing:
                log_event(
                    logger,
                    "route_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=True,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    candidate_model=candidate_model,
                    reason="model_capability_mismatch",
                    missing_capabilities=model_missing,
                    required_capabilities=required_capabilities.as_list(),
                )
                capability_error = ProviderError(
                    f"{candidate}/{candidate_model} model does not support: {', '.join(model_missing)}",
                    status_code=400,
                    code="unsupported_model_capabilities",
                    retryable=False,
                    details={
                        "candidate_provider": candidate,
                        "candidate_model": candidate_model,
                        "missing_capabilities": model_missing,
                        "required_capabilities": required_capabilities.as_list(),
                    },
                )
                continue
            candidate_payload = dict(payload)
            candidate_payload["model"] = candidate_model
            candidate_payload, policy_debug = self._apply_model_policy(
                candidate_model, candidate_payload, ctx=ctx
            )
            candidate_payload = await fit_payload_images(
                candidate_payload,
                model=candidate_model,
                limits=self.settings.image_max_pixels,
                hard_max_pixels=self.settings.image_hard_max_pixels,
            )
            if self._is_cooling_down(candidate, scope=route.route_key):
                log_event(
                    logger,
                    "route_candidate_skipped",
                    request_id=ctx.request_id,
                    stream=True,
                    raw_model=raw_model,
                    resolved_provider=provider_name,
                    resolved_model=resolved_model,
                    fallback_chain=fallback_chain,
                    candidate_provider=candidate,
                    candidate_model=candidate_model,
                    reason="cooldown_active",
                    policy=policy_debug,
                )
                last_error = ProviderError(
                    f"{candidate} is in cooldown",
                    code="provider_cooldown_active",
                    retryable=True,
                )
                continue

            attempts = self.settings.provider_max_retries + 1
            for attempt in range(attempts):
                attempt_started = time.monotonic()
                try:
                    attempt_model = candidate_model
                    attempt_payload = dict(candidate_payload)
                    attempt_policy = dict(policy_debug)
                    log_event(
                        logger,
                        "route_candidate_attempt",
                        request_id=ctx.request_id,
                        stream=True,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        fallback_chain=fallback_chain,
                        candidate_provider=candidate,
                        candidate_model=attempt_model,
                        attempt=attempt + 1,
                        candidate_capabilities=capability_profile.capabilities.__dict__,
                        candidate_verification_level=capability_profile.verification_level,
                        policy=attempt_policy,
                    )
                    stream, first_chunk = await self._open_stream(
                        provider, attempt_payload, call_ctx, candidate
                    )
                    route_debug = {
                        "raw_model": raw_model,
                        "resolved_provider": provider_name,
                        "resolved_model": resolved_model,
                        "fallback_chain": fallback_chain,
                        **route.debug_fields(),
                        "required_capabilities": required_capabilities.as_list(),
                    }
                    log_event(
                        logger,
                        "route_candidate_success",
                        request_id=ctx.request_id,
                        stream=True,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        selected_provider=provider.name,
                        selected_model=attempt_model,
                        fallback_chain=fallback_chain,
                        policy=attempt_policy,
                    )

                    async def replay_stream(
                        first: bytes, tail: AsyncIterator[bytes]
                    ) -> AsyncIterator[bytes]:
                        yield first
                        async for chunk in tail:
                            yield chunk

                    return (
                        provider.name,
                        attempt_model,
                        replay_stream(first_chunk, stream),
                        route_debug,
                    )
                except NotImplementedError:
                    data = await self._run_with_retry(
                        provider,
                        "chat_completions",
                        candidate_payload,
                        call_ctx,
                        retry_timeouts=not call_ctx.timeout_s,
                    )
                    text = data.get("choices", [{}])[0].get("message", {}).get("content", "")

                    async def synthetic_stream() -> AsyncIterator[bytes]:
                        chunk = {
                            "id": f"chatcmpl-{uuid4()}",
                            "object": "chat.completion.chunk",
                            "model": candidate_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": text},
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=True)}\\n\\n".encode("utf-8")
                        yield b"data: [DONE]\\n\\n"

                    route_debug = {
                        "raw_model": raw_model,
                        "resolved_provider": provider_name,
                        "resolved_model": resolved_model,
                        "fallback_chain": fallback_chain,
                        **route.debug_fields(),
                    }
                    log_event(
                        logger,
                        "route_candidate_success",
                        request_id=ctx.request_id,
                        stream=True,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        selected_provider=provider.name,
                        selected_model=candidate_model,
                        fallback_chain=fallback_chain,
                        synthetic_stream=True,
                        policy=policy_debug,
                    )
                    return (
                        provider.name,
                        candidate_model,
                        synthetic_stream(),
                        route_debug,
                    )
                except StopAsyncIteration:
                    raise ProviderError(
                        f"{provider.name} returned an empty stream",
                        status_code=502,
                        code="upstream_protocol_error",
                        retryable=False,
                    )
                except ProviderError as exc:
                    if self._should_try_ollama_default_model(candidate, candidate_model, exc):
                        fallback_model = self._default_model_for_provider("ollama")
                        retry_payload = dict(candidate_payload)
                        retry_payload["model"] = fallback_model
                        retry_payload, retry_policy = self._apply_model_policy(
                            fallback_model, retry_payload, ctx=ctx
                        )
                        retry_policy["ollama_missing_model_fallback_from"] = candidate_model
                        retry_policy["ollama_missing_model_fallback_to"] = fallback_model
                        log_event(
                            logger,
                            "route_candidate_attempt",
                            request_id=ctx.request_id,
                            stream=True,
                            raw_model=raw_model,
                            resolved_provider=provider_name,
                            resolved_model=resolved_model,
                            fallback_chain=fallback_chain,
                            candidate_provider=candidate,
                            candidate_model=fallback_model,
                            attempt=attempt + 1,
                            candidate_capabilities=capability_profile.capabilities.__dict__,
                            candidate_verification_level=capability_profile.verification_level,
                            policy=retry_policy,
                        )
                        try:
                            stream, first_chunk = await self._open_stream(
                                provider, retry_payload, call_ctx, candidate
                            )
                            route_debug = {
                                "raw_model": raw_model,
                                "resolved_provider": provider_name,
                                "resolved_model": resolved_model,
                                "fallback_chain": fallback_chain,
                                **route.debug_fields(),
                                "required_capabilities": required_capabilities.as_list(),
                            }
                            log_event(
                                logger,
                                "route_candidate_success",
                                request_id=ctx.request_id,
                                stream=True,
                                raw_model=raw_model,
                                resolved_provider=provider_name,
                                resolved_model=resolved_model,
                                selected_provider=provider.name,
                                selected_model=fallback_model,
                                fallback_chain=fallback_chain,
                                policy=retry_policy,
                            )

                            async def replay_stream(
                                first: bytes, tail: AsyncIterator[bytes]
                            ) -> AsyncIterator[bytes]:
                                yield first
                                async for chunk in tail:
                                    yield chunk

                            return (
                                provider.name,
                                fallback_model,
                                replay_stream(first_chunk, stream),
                                route_debug,
                            )
                        except ProviderError as retry_exc:
                            exc = retry_exc
                    last_error = exc
                    should_retry = exc.retryable and attempt < attempts - 1
                    if call_ctx.timeout_s and exc.code == "upstream_timeout":
                        should_retry = False
                    if self._timeout_exhausted_budget(
                        provider, exc, time.monotonic() - attempt_started
                    ):
                        should_retry = False
                    log_event(
                        logger,
                        "route_candidate_failed",
                        request_id=ctx.request_id,
                        stream=True,
                        raw_model=raw_model,
                        resolved_provider=provider_name,
                        resolved_model=resolved_model,
                        fallback_chain=fallback_chain,
                        candidate_provider=candidate,
                        candidate_model=candidate_model,
                        attempt=attempt + 1,
                        candidate_capabilities=capability_profile.capabilities.__dict__,
                        candidate_verification_level=capability_profile.verification_level,
                        will_retry=should_retry,
                        error_code=exc.code,
                        error_status=exc.status_code,
                        error_message=str(exc),
                        policy=policy_debug,
                    )
                    if should_retry:
                        # Exponential backoff with cap.
                        await asyncio.sleep(
                            min(
                                self.settings.provider_retry_backoff_seconds * (2**attempt),
                                self.settings.provider_retry_backoff_cap_seconds,
                            )
                        )
                        continue
                    self._start_cooldown(candidate, scope=route.route_key, exc=exc)
                    break

        raise (
            last_error
            or capability_error
            or ProviderError("no provider available", status_code=503, code="provider_unavailable")
        )

    def provider_ready(self) -> bool:
        names = [
            self.settings.effective_primary_provider,
            *self.settings.fallback_provider_list,
        ]
        for raw_name in names:
            candidate = PROVIDER_ALIASES.get(raw_name, raw_name)
            provider = self.get_provider(candidate)
            if isinstance(provider, StubProvider):
                return True
            if candidate == "ollama":
                return True
            if getattr(provider, "api_key", ""):
                return True
        return False
