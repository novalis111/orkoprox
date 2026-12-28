from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_stream: bool = True
    supports_tools: bool = True
    supports_parallel_tool_calls: bool = True
    supports_response_format: bool = True
    # Provider-level flag: can ANY model of this provider handle vision?
    #   ovh=True, ollama=False (too slow under live load), stub=False.
    # Default False so unknown providers never receive vision routes by accident.
    # The model-level filter makes the exact choice.
    supports_vision: bool = False


@dataclass
class ProviderRequestContext:
    request_id: str
    forward_headers: dict[str, str]
    # Health probe flag: if set, the policy skips the min_completion_tokens floor.
    # Enabled with the X-Health-Probe: 1 header, so liveness checks with
    # max_tokens=5 stay cheap.
    is_health_probe: bool = False
    # Optional time budget (seconds) for this one provider call, set by the router
    # when a fallback follows in the chain. Applies only if smaller than the provider
    # timeout.
    timeout_s: float | None = None


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "upstream_error",
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable
        self.details = details or {}


class BaseProvider(ABC):
    name: str
    capabilities = ProviderCapabilities()
    # May the router hedge a hanging call (second request after a delay)? Only for
    # remote stateless upstreams (OVH, Mistral); a local Ollama would load its one GPU
    # twice.
    hedgeable: bool = False

    @abstractmethod
    async def chat_completions(self, payload: dict[str, Any], ctx: ProviderRequestContext) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def chat_completions_stream(
        self,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> AsyncIterator[bytes]:
        raise NotImplementedError
        yield  # pragma: no cover — makes this an async generator for type checkers

    @abstractmethod
    async def embeddings(
        self,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> dict[str, Any]:
        raise NotImplementedError

    async def rerank(
        self,
        payload: dict[str, Any],
        ctx: ProviderRequestContext,
    ) -> dict[str, Any]:
        """Cross-encoder reranking.

        Default: not supported. Only dedicated reranker providers (TEI sidecar)
        override this. Deliberately NOT @abstractmethod, so existing chat/embedding
        providers need not implement it.
        """
        raise ProviderError(
            f"{getattr(self, 'name', 'provider')} does not support rerank",
            status_code=501,
            code="rerank_unsupported",
        )
