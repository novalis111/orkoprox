# AUDITED-2026-11-27 (orkoprox-befund-buendel-1127-2): Neuanlage, vollstaendig geschrieben.
"""Bild-Backends fuer ``POST /v1/images/generations`` — Kette mit EU-Ersatz fuer SDXL.

OVH beendet ``stable-diffusion-xl-base-v10`` am 2027-02-10 und fuehrt keinen
Bild-Nachfolger (``ovh_catalog.OVH_ANNOUNCED_EOL``). Damit /v1/images dann nicht
ausfaellt, hat der Alias ``image`` eine geordnete Backend-Kette
(``IMAGE_BACKEND_CHAIN``, Default ``ovh,mistral_lp,eu_image``):

* ``ovh``        — OVH AI Endpoints, SDXL (kostenlos, bis zum EOL der Primaer-Weg).
* ``mistral_lp`` — Mistral La Plateforme (Paris, EU): ``POST /v1/conversations`` mit dem
                   eingebauten ``image_generation``-Tool (FLUX), direkt ohne Agent (das
                   Anlegen von Agents ist fuer Organisationen gesperrt, 403 Code 3000).
                   Nutzt den schon vorhandenen ``MISTRAL_LP_API_KEY``; ohne Key uebersprungen.
* ``eu_image``   — beliebiger EU-gehosteter OpenAI-kompatibler ``/images/generations``-
                   Endpoint (z. B. IONOS AI Model Hub); ohne ``IMAGE_EU_BASE_URL`` uebersprungen.

Fallback greift nur bei Ausfall des Vorgaengers (404 = Modell entfernt, 403 = Zugang/
Funktion fuer diesen Schluessel gesperrt, 429, 5xx, Timeout, Verbindungsfehler) — nie bei
Client-Fehlern (400/401/422): die waeren beim
naechsten Backend dieselben, und ein Fallback wuerde dort nur Geld kosten. Ein explizit
benanntes Modell (``model`` != Alias ``image``) ist gepinnt: nur OVH, kein Fallback.

Alle Backends sind EU-gehostet (G-NO-US-PROVIDER); bei gesetztem
``PRODUCTION_ALLOWED_PROVIDERS`` in Produktion zaehlen nur Backends auf dieser Liste.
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

# Upstream-Status, bei dem das naechste Backend uebernehmen darf.
_FALLBACK_STATUS: Final[frozenset[int]] = frozenset({403, 404, 429})


@dataclass(frozen=True)
class ImageRequest:
    """Normalisierte Anfrage (OpenAI-Spec); ``model`` nur fuer das OVH-Backend relevant."""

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
    """Ein Backend konnte nicht liefern.

    ``http_status`` ist der Status, den der Client bei alleinigem Fehlschlagen sieht
    (5xx vom Upstream -> 502, Timeout -> 504, sonst durchgereicht);
    ``upstream_status`` der rohe Upstream-Status (None bei Timeout/Verbindungsfehler).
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
    """OVH AI Endpoints (SDXL). Bis zum EOL der kostenlose Primaer-Weg."""

    name = "ovh"

    def __init__(self, settings: Any) -> None:
        self._s = settings

    def configured(self) -> bool:
        return True  # wie bisher: auch ohne Key wird gesendet, OVH antwortet dann 401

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
            httpx.Timeout(180.0, connect=10.0),  # SDXL kann 30-60s brauchen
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
    """``1792x1024`` -> `` Aspect ratio 7:4.`` — Mistral kennt keinen size-Parameter."""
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
    """Bild-URLs aus ``tool.execution``-Ausgaben (``info.result`` = JSON ``{"url": ...}``)."""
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
    """Markdown-Bild-URLs im ``message.output``-Content (String oder Text-Chunks)."""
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
    """Bildquellen in Vorrangfolge: ``tool_file``-Chunks, sonst tool.execution-URL, sonst Markdown-URL.

    Ergebnis: Liste ``("file", file_id)`` bzw. ``("url", url)``; leer = kein Bild geliefert.
    """
    file_ids = _tool_file_ids(conversation)
    if file_ids:
        return [("file", i) for i in file_ids]
    urls = _tool_execution_urls(conversation) or _markdown_urls(conversation)
    return [("url", u) for u in dict.fromkeys(urls)]


class MistralImageBackend:
    """Mistral La Plateforme (EU): ``/v1/conversations`` mit dem ``image_generation``-Tool, ohne Agent."""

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
                        # Signierte Blob-URL (1 h gueltig): NIE den Mistral-Schluessel mitsenden.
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
        # Direkt ohne Agent: /agents ist fuer Organisationen gesperrt (403, Code 3000).
        # store=False: keine serverseitige Aufbewahrung des Prompts (Datensparsamkeit).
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
    """Backends in Ketten-Reihenfolge (nur konfigurierte und zulaessige).

    ``pinned_model`` (explizit genanntes Modell, kein Alias) -> nur OVH, kein Fallback.
    """
    ovh = OvhImageBackend(settings)
    if pinned_model:
        return [ovh]
    available: dict[str, Any] = {"ovh": ovh, "mistral_lp": MistralImageBackend(settings)}
    eu = EuOpenAIImageBackend(settings)
    # Der EU-Endpoint ist unter `eu_image` UND unter seinem konfigurierten Namen ansprechbar.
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
    """Namen konfigurierter Nicht-OVH-Backends der Kette (fuer die Drift-Wache)."""
    return [b.name for b in build_image_chain(settings, pinned_model=None) if b.name != "ovh"]
