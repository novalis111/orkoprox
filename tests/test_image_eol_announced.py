"""The SDXL end of life (OVH 2027-02-10, no image successor) is visible and honest.

Without a replacement /v1/images fails. This checks that the end does not reach
clients as a silent 404/502.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import httpx
import pytest

from app.providers.ovh_catalog import OVH_ANNOUNCED_EOL, eol_reached, find_announced_eol

SDXL = "stable-diffusion-xl-base-v10"
HEADERS = {"x-api-key": "test-key"}


def test_sdxl_eol_is_registered_without_successor() -> None:
    entry = find_announced_eol(f"ovh/{SDXL}")
    assert entry is not None
    assert entry.eol == date(2027, 2, 10)
    assert find_announced_eol("ovh/gpt-oss-120b") is None
    assert find_announced_eol(None) is None
    assert SDXL in OVH_ANNOUNCED_EOL


def test_eol_reached_boundary_is_inclusive() -> None:
    entry = find_announced_eol(SDXL)
    assert entry is not None
    assert not eol_reached(entry, date(2027, 2, 9))
    assert eol_reached(entry, date(2027, 2, 10))


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


def _patch_ovh(monkeypatch: pytest.MonkeyPatch, response: _FakeResponse) -> None:
    class _Client:
        def __init__(self, *a: Any, **k: Any) -> None: ...

        async def __aenter__(self) -> "_Client":
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

        async def post(self, *a: Any, **k: Any) -> _FakeResponse:
            return response

    monkeypatch.setattr(httpx, "AsyncClient", _Client)


def test_image_call_carries_sunset_header_before_eol(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_ovh(monkeypatch, _FakeResponse(200, {"created": 1, "data": [{"b64_json": "x"}]}))
    resp = client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "ein Baum"})
    assert resp.status_code == 200
    assert resp.headers["sunset"] == "Wed, 10 Feb 2027 00:00:00 GMT"
    assert resp.headers["x-orkoprox-model-deprecated"] == f"{SDXL}; successor=none; eol=2027-02-10"


def test_image_404_after_removal_is_503_with_stable_code(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_ovh(monkeypatch, _FakeResponse(404, {"error": {"code": "model_not_found"}}))
    resp = client.post("/v1/images/generations", headers=HEADERS, json={"prompt": "ein Baum"})
    assert resp.status_code == 503
    assert resp.json()["code"] == "image_generation_unavailable"
    assert "2027-02-10" in resp.json()["message"]
    assert resp.headers["sunset"] == "Wed, 10 Feb 2027 00:00:00 GMT"


def test_image_404_for_model_without_eol_stays_404(client, monkeypatch: pytest.MonkeyPatch) -> None:
    """Counter check: the special 503 applies only to EOL-listed models."""
    _patch_ovh(monkeypatch, _FakeResponse(404, {"error": {"code": "model_not_found"}}))
    resp = client.post(
        "/v1/images/generations",
        headers=HEADERS,
        json={"prompt": "x", "model": "irgendein-anderes-modell"},
    )
    assert resp.status_code == 404
    assert "sunset" not in resp.headers
