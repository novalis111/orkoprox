# AUDITED-PARTIAL-2026-11-08 (orkoprox-befund-buendel-1107): nur Klassenkopf und Konstruktor geprueft.
from __future__ import annotations

from typing import Any

from app.providers.base import ProviderCapabilities, ProviderError, ProviderRequestContext
from app.providers.openai_compatible import OpenAICompatibleProvider


class OllamaProvider(OpenAICompatibleProvider):
    """Local Ollama backend (kringer on battlecat, 127.0.0.1:11434).

    Ollama exposes an OpenAI-compatible surface under ``/v1`` — ``/v1/chat/
    completions`` (streaming and non-streaming) behaves like any other
    OpenAI-shaped provider, so chat routing is inherited verbatim from
    :class:`OpenAICompatibleProvider`. This module exists — instead of a
    plain ``CUSTOM_PROVIDERS`` config entry — because Ollama differs from a
    cloud provider in three ways that MUST be encoded in code, not config:

    1. **No API key.** A local Ollama has no auth. ``requires_api_key`` is
       forced ``False`` so a missing key is never a misconfiguration error.
    2. **Never embeds (G-EMBED-OVH).** Embeddings are a hard Doktrin: they go
       to OVH upstream, never local. Even though Ollama *technically* serves
       ``/v1/embeddings``, this provider refuses it outright — defence in
       depth on top of the router never selecting Ollama for the embed route.
    3. **Conservative capabilities.** The two live models (qwen3:14b,
       gemma3:12b) are text-only for production load; vision is disabled so
       the capability filter never routes an image request here.

    Everything else (payload sanitisation, error extraction, timeout/network
    error mapping, streaming) is the shared OpenAI-compatible behaviour.
    """

    # Ollama models served for the pipeline are text-only under live load.
    # supports_vision stays False so the router's capability filter skips
    # Ollama for any image payload (gemma3 *can* do vision, but it is far too
    # slow for the classify/draft hot path — kept off on purpose).
    capabilities = ProviderCapabilities(
        supports_stream=True,
        supports_tools=True,
        supports_parallel_tool_calls=True,
        supports_response_format=True,
        supports_vision=False,
    )
    # Kein Hedging: ein zweiter Request wuerde die eine lokale GPU doppelt
    # belasten; Ollama-Haenger faengt das kurze Zeitbudget + OVH-Fallback ab.
    hedgeable = False

    def __init__(
        self,
        name: str,
        base_url: str,
        default_model: str,
        timeout_s: int,
    ):
        # A local Ollama needs no bearer token — requires_api_key=False means
        # _headers() will not raise "API key missing" for the empty key.
        super().__init__(
            name=name,
            base_url=base_url,
            api_key="",
            default_model=default_model,
            timeout_s=timeout_s,
            requires_api_key=False,
        )

    async def embeddings(
        self,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> dict[str, Any]:
        """Refuse embeddings unconditionally (G-EMBED-OVH).

        Embeddings are a hard Doktrin: they run on OVH upstream so the vector
        space stays consistent across the whole platform, never on a local
        model. The router already keeps Ollama out of the embedding fallback
        chain (it returns no local embedding model), but this override makes
        the guarantee explicit and local to the provider: if an embed request
        ever reaches Ollama, it fails loudly instead of silently producing a
        divergent local vector.
        """
        raise ProviderError(
            f"{self.name} does not serve embeddings (G-EMBED-OVH: embeddings "
            "always route to OVH upstream, never to a local model)",
            status_code=501,
            code="embeddings_unsupported_local",
            retryable=False,
        )
