"""Downscale images above the target model's pixel limit before forwarding.

OVH rejects images above 40 megapixels for qwen3-vl with 400; 48 MP phone
photos are above that. Only ``data:`` URLs are inspected: the proxy does not
fetch http(s) URLs itself (SSRF), they pass through unchanged.

The pixel count is read from the image header BEFORE decoding; above
``hard_max_pixels`` nothing is ever decoded (decompression bomb). Models without
a limit are left alone.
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
# Decoding large images costs up to a few hundred MB depending on the format.
_DECODE_SLOTS = asyncio.Semaphore(2)


def parse_model_pixel_limits(raw: str) -> dict[str, int]:
    """``"model=pixels,model=pixels"`` → map; model name without ``provider/``, lowercase."""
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
    """Return a data URL: unchanged up to ``max_pixels``, above it as a smaller JPEG."""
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
            # Our own limit below applies, not Pillow's warning threshold.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(raw))
    except Image.DecompressionBombError as exc:
        raise _too_large("?", "?", hard_max_pixels) from exc
    except Exception as exc:  # noqa: BLE001 — Pillow raises different types per format
        raise _invalid("not a readable image") from exc
    width, height = image.size
    if width * height > hard_max_pixels:
        raise _too_large(width, height, hard_max_pixels)
    if width * height <= max_pixels:
        return url
    scale = math.sqrt(max_pixels / (width * height))
    target = (max(1, int(width * scale)), max(1, int(height * scale)))
    try:
        # JPEG can scale while decoding (saves memory); other formats ignore this.
        image.draft("RGB", target)
        image.thumbnail(target, Image.Resampling.LANCZOS)
        # Apply the EXIF rotation to the pixels: the new JPEG carries no EXIF.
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
    """Payload with images that fit ``model``; the original is not modified."""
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
