"""Eingangsbilder ueber der Modellgrenze werden verkleinert (app/image_limits.py)."""

from __future__ import annotations

import asyncio
import base64
import io

import pytest
from PIL import Image

from app.config import Settings
from app.image_limits import fit_data_url, fit_payload_images, parse_model_pixel_limits
from app.providers.base import ProviderError

LIMITS = {"max_pixels": 10_000, "hard_max_pixels": 100_000}


def _url(width: int, height: int, *, fmt: str = "JPEG", mode: str = "RGB", **save) -> str:
    out = io.BytesIO()
    Image.new(mode, (width, height), 0).save(out, format=fmt, **save)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(out.getvalue()).decode()


def _open(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_within_limit_passes_through_unchanged():
    url = _url(100, 100)
    assert fit_data_url(url, **LIMITS) is url


def test_http_url_is_not_touched():
    assert fit_data_url("https://example.com/a.jpg", **LIMITS) == "https://example.com/a.jpg"


def test_oversized_is_downscaled_below_limit():
    image = _open(fit_data_url(_url(300, 200), **LIMITS))
    assert image.width * image.height <= 10_000
    assert image.width / image.height == pytest.approx(1.5, rel=0.05)


def test_exif_rotation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # 90 Grad: quer gespeichert, hochkant gemeint
    image = _open(fit_data_url(_url(300, 200, exif=exif.tobytes()), **LIMITS))
    assert image.height > image.width
    assert image.getexif().get(0x0112) in (None, 1)


def test_transparency_becomes_white():
    image = _open(fit_data_url(_url(200, 200, fmt="PNG", mode="RGBA"), **LIMITS))
    assert image.getpixel((5, 5))[0] > 250


def test_hard_limit_rejects_before_decoding():
    with pytest.raises(ProviderError) as err:
        fit_data_url(_url(400, 400, fmt="PNG"), **LIMITS)
    assert (err.value.status_code, err.value.code) == (413, "image_too_large")


@pytest.mark.parametrize(
    "url",
    [
        "data:image/png;base64,abc",
        "data:image/png;base64," + base64.b64encode(b"kein bild").decode(),
        "data:image/png,roh",
    ],
)
def test_damaged_image_is_a_clear_400(url: str):
    with pytest.raises(ProviderError) as err:
        fit_data_url(url, **LIMITS)
    assert (err.value.status_code, err.value.code) == (400, "invalid_image")


def test_truncated_oversized_image_is_a_clear_400():
    header, data = _url(300, 200, fmt="PNG").split(",", 1)
    cut = base64.b64encode(base64.b64decode(data)[:60]).decode()
    with pytest.raises(ProviderError) as err:
        fit_data_url(f"{header},{cut}", **LIMITS)
    assert err.value.code == "invalid_image"


def test_payload_only_models_with_limit_and_original_untouched():
    url = _url(300, 200)
    payload = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]},
            {"role": "user", "content": [{"type": "input_image", "image_url": url}]},
        ]
    }

    def run(model: str):
        return asyncio.run(
            fit_payload_images(payload, model=model, limits="m=10000", hard_max_pixels=100_000)
        )

    assert run("other") is payload
    fitted = run("ovh/M")["messages"]
    assert fitted[1]["content"][0]["image_url"]["url"] != url
    assert fitted[2]["content"][0]["image_url"] != url
    assert payload["messages"][1]["content"][0]["image_url"]["url"] == url


def test_default_limits_cover_the_vision_aliases():
    settings = Settings()
    limits = parse_model_pixel_limits(settings.image_max_pixels)
    for target in (settings.model_alias_ocr, settings.model_alias_vision):
        assert limits[target.split("/", 1)[1].lower()] == 40_000_000


def test_broken_limit_config_is_rejected():
    with pytest.raises(ValueError):
        parse_model_pixel_limits("modell=viel")
