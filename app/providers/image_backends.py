"""Image backends for ``POST /v1/images/generations`` — chain with an EU replacement for SDXL.

OVH ends ``stable-diffusion-xl-base-v10`` on 2027-02-10 and lists no image
successor (``ovh_catalog.OVH_ANNOUNCED_EOL``). So that /v1/images keeps working,
alias ``image`` has an ordered backend chain (``IMAGE_BACKEND_CHAIN``, default
``ovh,mistral_lp,eu_image``):

* ``ovh``        — OVH AI Endpoints, SDXL (free, primary path until end of life).
* ``mistral_lp`` — Mistral La Plateforme (Paris, EU): ``POST /v1/conversations``
                   with the built-in ``image_generation`` tool (FLUX), without an
                   agent (creating agents may be blocked for organisations, 403
                   code 3000). Uses ``MISTRAL_LP_API_KEY``; skipped without it.
* ``eu_image``   — any EU-hosted OpenAI-compatible ``/images/generations``
                   endpoint; skipped without ``IMAGE_EU_BASE_URL``.

Fallback applies only when the previous backend fails (404 = model removed,
403 = access blocked for this key, 429, 5xx, timeout, connection error), never
on client errors (400/401/422): the next backend would answer the same and a
fallback would only cost money. An explicitly named model (``model`` != alias
``image``) is pinned: OVH only, no fallback.

All backends are EU-hosted; with ``PRODUCTION_ALLOWED_PROVIDERS`` set in
production only backends on that list count.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Final

import httpx

logger = logging.getLogger(__name__)

IMAGE_ALIAS: Final[str] = "image"
MISTRAL_IMAGE_MODEL: Final[str] = "mistral-image-generation"

# Upstream status that lets the next backend take over.
_FALLBACK_STATUS: Final[frozenset[int]] = frozenset({403, 404, 429})


@dataclass(frozen=True)
class ImageRequest:
    """Normalised request (OpenAI spec); ``model`` only matters for the OVH backend."""

    prompt: str
    model: str
    size: str | None = None
    quality: str | None = None
    output_format: str | None = None
    background: str | None = None


@dataclass(frozen=True)
class ImageResult:
    provider: str
    model: str
    data: list[dict[str, Any]]
    created: int | None = None
    size: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


class ImageBackendError(Exception):
    """A backend could not deliver.

    ``http_status`` is the status the client sees if this was the only failure
    (upstream 5xx -> 502, timeout -> 504, otherwise passed through);
    ``upstream_status`` is the raw upstream status (None on timeout/connection error).
    """

    def __init__(
        self,
        backend: str,
        *,
        http_status: int,
        detail: str,
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.backend = backend
        self.http_status = http_status
        self.detail = detail
        self.upstream_status = upstream_status

    @property
    def fallback_ok(self) -> bool:
        s = self.upstream_status
        return s is None or s >= 500 or s in _FALLBACK_STATUS

    @property
    def model_gone(self) -> bool:
        return self.upstream_status == 404


def _client_error_status(upstream: int) -> int:
    return 502 if upstream >= 500 else upstream


async def _post_json(
    backend: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: httpx.Timeout,
    label: str,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise ImageBackendError(
            backend, http_status=504, detail=f"{label} images.generations timeout: {exc}"
        ) from exc
    except httpx.RequestError as exc:
        raise ImageBackendError(
            backend, http_status=502, detail=f"{label} images.generations request error: {exc}"
        ) from exc
    if response.status_code >= 400:
        raise ImageBackendError(
            backend,
            http_status=_client_error_status(response.status_code),
            upstream_status=response.status_code,
            detail=f"{label} images.generations error {response.status_code}: {response.text[:300]}",
        )
    return response.json()


class OvhImageBackend:
    """OVH AI Endpoints (SDXL). The free primary path until end of life."""

    name = "ovh"

    def __init__(self, settings: Any) -> None:
        self._s = settings

    def configured(self) -> bool:
        return True  # sent even without a key, OVH then answers 401

    async def generate(self, req: ImageRequest) -> ImageResult:
        payload: dict[str, Any] = {"model": req.model, "prompt": req.prompt}
        for key in ("size", "quality", "output_format", "background"):
            value = getattr(req, key)
            if value:
                payload[key] = value
        data = await _post_json(
            self.name,
            f"{self._s.ovh_base_url.rstrip('/')}/images/generations",
            {"Authorization": f"Bearer {self._s.ovh_api_key}", "Content-Type": "application/json"},
            payload,
            httpx.Timeout(180.0, connect=10.0),  # SDXL can take 30-60 s
            "OVH",
        )
        return ImageResult(
            provider=self.name,
            model=req.model,
            data=data.get("data", []),
            created=data.get("created"),
            size=data.get("size"),
            usage=data.get("usage", {}),
        )


class EuOpenAIImageBackend:
    """Beliebiger EU-gehosteter OpenAI-kompatibler ``/images/generations``-Endpoint."""

    def __init__(self, settings: Any) -> None:
        self._s = settings
        self.name = (settings.image_eu_provider_name or "eu_image").strip().lower()

    def configured(self) -> bool:
        return bool(
            self._s.image_eu_base_url and self._s.image_eu_api_key and self._s.image_eu_model
        )

    async def generate(self, req: ImageRequest) -> ImageResult:
        payload: dict[str, Any] = {
            "model": self._s.image_eu_model,
            "prompt": req.prompt,
            "response_format": "b64_json",
        }
        if req.size:
            payload["size"] = req.size
        data = await _post_json(
            self.name,
            f"{self._s.image_eu_base_url.rstrip('/')}/images/generations",
            {
                "Authorization": f"Bearer {self._s.image_eu_api_key}",
                "Content-Type": "application/json",
            },
            payload,
            httpx.Timeout(self._s.image_fallback_timeout_seconds, connect=10.0),
            self.name,
        )
        items = data.get("data", [])
        if not items:
            raise ImageBackendError(
                self.name, http_status=502, detail=f"{self.name} lieferte kein Bild (data leer)"
            )
        return ImageResult(
            provider=self.name,
            model=self._s.image_eu_model,
            data=items,
            created=data.get("created"),
            size=data.get("size") or req.size,
            usage=data.get("usage", {}),
        )


_MISTRAL_INSTRUCTIONS: Final[str] = (
    "Erzeuge genau ein Bild mit dem Bildgenerierungs-Tool, exakt nach der Beschreibung des "
    "Nutzers. Antworte nicht nur mit Text, stelle keine Rueckfragen."
)

_MARKDOWN_IMAGE_URL: Final[re.Pattern[str]] = re.compile(r"!\[[^\]]*\]\((https://[^)\s]+)\)")


def _aspect_hint(size: str | None) -> str:
    """``1792x1024`` -> `` Aspect ratio 7:4.`` — Mistral has no size parameter."""
    if not size or "x" not in size:
        return ""
    try:
        w, h = (int(p) for p in size.lower().split("x", 1))
    except ValueError:
        return ""
    if w <= 0 or h <= 0 or w == h:
        return ""
    g = math.gcd(w, h)
    return f" Aspect ratio {w // g}:{h // g}."


def _tool_file_ids(conversation: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for output in conversation.get("outputs") or []:
        if not isinstance(output, dict) or output.get("type") != "message.output":
            continue
        content = output.get("content")
        if not isinstance(content, list):
            continue
        for chunk in content:
            if (
                isinstance(chunk, dict)
                and chunk.get("type") == "tool_file"
                and chunk.get("file_id")
            ):
                ids.append(str(chunk["file_id"]))
    return ids


def _tool_execution_urls(conversation: dict[str, Any]) -> list[str]:
    """Image URLs from ``tool.execution`` outputs (``info.result`` = JSON ``{"url": ...}``)."""
    urls: list[str] = []
    for output in conversation.get("outputs") or []:
        if not isinstance(output, dict) or output.get("type") != "tool.execution":
            continue
        info = output.get("info")
        result = info.get("result") if isinstance(info, dict) else None
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except ValueError:
                continue
        url = result.get("url") if isinstance(result, dict) else None
        if isinstance(url, str) and url.startswith("https://"):
            urls.append(url)
    return urls


def _markdown_urls(conversation: dict[str, Any]) -> list[str]:
    """Markdown image URLs in ``message.output`` content (string or text chunks)."""
    urls: list[str] = []
    for output in conversation.get("outputs") or []:
        if not isinstance(output, dict) or output.get("type") != "message.output":
            continue
        content = output.get("content")
        texts: list[str] = []
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(
                str(c["text"])
                for c in content
                if isinstance(c, dict) and isinstance(c.get("text"), str)
            )
        for text in texts:
            urls.extend(_MARKDOWN_IMAGE_URL.findall(text))
    return urls


def _image_refs(conversation: dict[str, Any]) -> list[tuple[str, str]]:
    """Image sources in order of preference: ``tool_file`` chunks, else the
    tool.execution URL, else a Markdown URL.

    Result: list of ``("file", file_id)`` or ``("url", url)``; empty = no image.
    """
    file_ids = _tool_file_ids(conversation)
    if file_ids:
        return [("file", i) for i in file_ids]
    urls = _tool_execution_urls(conversation) or _markdown_urls(conversation)
    return [("url", u) for u in dict.fromkeys(urls)]


class MistralImageBackend:
    """Mistral La Plateforme (EU): ``/v1/conversations`` with the ``image_generation`` tool, no agent."""

    name = "mistral_lp"

    def __init__(self, settings: Any) -> None:
        self._s = settings

    def configured(self) -> bool:
        return bool(self._s.mistral_lp_api_key)

    async def generate(self, req: ImageRequest) -> ImageResult:
        base = self._s.mistral_lp_base_url.rstrip("/")
        headers = {
            "Authorization": f"Bearer {self._s.mistral_lp_api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(self._s.image_fallback_timeout_seconds, connect=10.0)
        prompt = req.prompt + _aspect_hint(req.size)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                conversation = await self._converse(client, headers, base, prompt)
                refs = _image_refs(conversation)
                if not refs:
                    raise ImageBackendError(
                        self.name,
                        http_status=502,
                        detail="Mistral lieferte kein Bild (image_generation-Tool nicht aufgerufen)",
                    )
                images: list[dict[str, Any]] = []
                for kind, ref in refs:
                    if kind == "file":
                        resp = await client.get(f"{base}/files/{ref}/content", headers=headers)
                    else:
                        # Signed blob URL (valid 1 h): NEVER send the Mistral key along.
                        resp = await client.get(ref)
                    if resp.status_code >= 400:
                        raise ImageBackendError(
                            self.name,
                            http_status=_client_error_status(resp.status_code),
                            upstream_status=resp.status_code,
                            detail=f"Mistral {kind} download error {resp.status_code}: {resp.text[:300]}",
                        )
                    images.append({"b64_json": base64.b64encode(resp.content).decode("ascii")})
        except httpx.TimeoutException as exc:
            raise ImageBackendError(
                self.name, http_status=504, detail=f"Mistral images.generations timeout: {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise ImageBackendError(
                self.name,
                http_status=502,
                detail=f"Mistral images.generations request error: {exc}",
            ) from exc
        usage = conversation.get("usage")
        return ImageResult(
            provider=self.name,
            model=MISTRAL_IMAGE_MODEL,
            data=images,
            usage=usage if isinstance(usage, dict) else {},
        )

    async def _converse(
        self, client: httpx.AsyncClient, headers: dict[str, str], base: str, prompt: str
    ) -> dict[str, Any]:
        # Without an agent: /agents can be blocked for organisations (403, code 3000).
        # store=False: no server-side retention of the prompt (data minimisation).
        response = await client.post(
            f"{base}/conversations",
            headers=headers,
            json={
                "model": self._s.image_mistral_agent_model,
                "inputs": prompt,
                "tools": [{"type": "image_generation"}],
                "instructions": _MISTRAL_INSTRUCTIONS,
                "store": False,
            },
        )
        if response.status_code >= 400:
            raise ImageBackendError(
                self.name,
                http_status=_client_error_status(response.status_code),
                upstream_status=response.status_code,
                detail=f"Mistral conversations error {response.status_code}: {response.text[:300]}",
            )
        return response.json()


def build_image_chain(settings: Any, *, pinned_model: str | None) -> list[Any]:
    """Backends in chain order (only configured and permitted ones).

    ``pinned_model`` (explicitly named model, no alias) -> OVH only, no fallback.
    """
    ovh = OvhImageBackend(settings)
    if pinned_model:
        return [ovh]
    available: dict[str, Any] = {"ovh": ovh, "mistral_lp": MistralImageBackend(settings)}
    eu = EuOpenAIImageBackend(settings)
    # The EU endpoint is addressable as `eu_image` AND under its configured name.
    available["eu_image"] = eu
    available[eu.name] = eu
    allowed = (
        settings.production_allowed_provider_set if settings.environment == "production" else set()
    )
    chain: list[Any] = []
    for name in settings.image_backend_chain_list:
        backend = available.get(name)
        if backend is None:
            logger.warning(
                "images: unbekanntes Backend '%s' in IMAGE_BACKEND_CHAIN ignoriert", name
            )
            continue
        if allowed and backend.name not in allowed:
            logger.warning(
                "images: Backend '%s' nicht in PRODUCTION_ALLOWED_PROVIDERS, uebersprungen",
                backend.name,
            )
            continue
        if backend.configured() and backend not in chain:
            chain.append(backend)
    return chain


def configured_replacements(settings: Any) -> list[str]:
    """Names of the configured non-OVH backends of the chain (for the drift check)."""
    return [b.name for b in build_image_chain(settings, pinned_model=None) if b.name != "ovh"]
