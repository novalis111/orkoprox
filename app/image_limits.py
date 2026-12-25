"""Bilder oberhalb der Pixelgrenze des Zielmodells vor dem Weiterreichen verkleinern.

OVH lehnt fuer qwen3-vl Bilder ueber 40 Megapixel mit 400 ab (gemessen 2026-12-25);
48-MP-Handyfotos liegen darueber. Nur ``data:``-URLs werden geprueft: http(s)-URLs
holt der Proxy nicht selbst (SSRF), sie gehen unveraendert weiter.

Die Pixelzahl kommt aus dem Bildkopf, BEVOR dekodiert wird; ueber ``hard_max_pixels``
wird nie dekodiert (Dekompressionsbombe). Modelle ohne Grenze bleiben unberuehrt.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import math
import warnings
from typing import Any

from PIL import Image, ImageOps

from app.providers.base import ProviderError

_JPEG_QUALITY = 90
# Dekodieren grosser Bilder kostet je nach Format bis einige hundert MB.
_DECODE_SLOTS = asyncio.Semaphore(2)


def parse_model_pixel_limits(raw: str) -> dict[str, int]:
    """``"modell=pixel,modell=pixel"`` → Map; Modellname ohne ``provider/``, klein."""
    limits: dict[str, int] = {}
    for entry in raw.split(","):
        if not entry.strip():
            continue
        model, _, pixels = entry.partition("=")
        if not model.strip() or not pixels.strip().isdigit() or int(pixels) <= 0:
            raise ValueError(f"IMAGE_MAX_PIXELS: ungueltiger Eintrag {entry.strip()!r}")
        limits[model.strip().rsplit("/", 1)[-1].lower()] = int(pixels)
    return limits


def _invalid(reason: str) -> ProviderError:
    return ProviderError(
        f"invalid image: {reason}", status_code=400, code="invalid_image", retryable=False
    )


def _too_large(width: int | str, height: int | str, hard_max: int) -> ProviderError:
    return ProviderError(
        f"image too large: {width}x{height} pixels, hard limit is {hard_max}",
        status_code=413,
        code="image_too_large",
        retryable=False,
    )


def fit_data_url(url: str, *, max_pixels: int, hard_max_pixels: int) -> str:
    """Data-URL zurueck: unveraendert bis ``max_pixels``, darueber als kleineres JPEG."""
    if not url.startswith("data:"):
        return url
    header, sep, encoded = url.partition(",")
    if not sep or not header.endswith(";base64"):
        raise _invalid("data URL must be base64 encoded")
    try:
        raw = base64.b64decode(encoded)
    except (binascii.Error, ValueError) as exc:
        raise _invalid("base64 is broken") from exc
    try:
        with warnings.catch_warnings():
            # Die eigene Grenze unten gilt, nicht Pillows Warnschwelle.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(raw))
    except Image.DecompressionBombError as exc:
        raise _too_large("?", "?", hard_max_pixels) from exc
    except Exception as exc:  # noqa: BLE001 — Pillow wirft je Format andere Typen
        raise _invalid("not a readable image") from exc
    width, height = image.size
    if width * height > hard_max_pixels:
        raise _too_large(width, height, hard_max_pixels)
    if width * height <= max_pixels:
        return url
    scale = math.sqrt(max_pixels / (width * height))
    target = (max(1, int(width * scale)), max(1, int(height * scale)))
    try:
        # JPEG skaliert schon beim Dekodieren (spart Speicher); andere Formate ignorieren das.
        image.draft("RGB", target)
        image.thumbnail(target, Image.Resampling.LANCZOS)
        # EXIF-Drehung in die Pixel uebernehmen: das neue JPEG traegt kein EXIF.
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, (255, 255, 255))
            image.paste(rgba, mask=rgba.getchannel("A"))
        out = io.BytesIO()
        image.convert("RGB").save(out, format="JPEG", quality=_JPEG_QUALITY)
    except Exception as exc:  # noqa: BLE001 — abgeschnittene/kaputte Pixeldaten
        raise _invalid("image data is damaged") from exc
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


async def fit_payload_images(
    payload: dict[str, Any], *, model: str, limits: str, hard_max_pixels: int
) -> dict[str, Any]:
    """Payload mit passenden Bildern fuer ``model``; das Original bleibt unveraendert."""
    max_pixels = parse_model_pixel_limits(limits).get(model.rsplit("/", 1)[-1].lower())
    messages = payload.get("messages")
    if max_pixels is None or not isinstance(messages, list):
        return payload

    async def fit(url: str) -> str:
        async with _DECODE_SLOTS:
            return await asyncio.to_thread(
                fit_data_url, url, max_pixels=max_pixels, hard_max_pixels=hard_max_pixels
            )

    new_messages: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            new_messages.append(message)
            continue
        parts: list[Any] = []
        for part in content:
            image = part.get("image_url") if isinstance(part, dict) else None
            if isinstance(image, str):
                part = {**part, "image_url": await fit(image)}
            elif isinstance(image, dict) and isinstance(image.get("url"), str):
                part = {**part, "image_url": {**image, "url": await fit(image["url"])}}
            parts.append(part)
        new_messages.append({**message, "content": parts})
    return {**payload, "messages": new_messages}
