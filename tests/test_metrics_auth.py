"""/metrics liegt auf der Admin-Plane und traegt kein Schluessel-Material (0.3.3)."""

from __future__ import annotations

import re

ADMIN = {"x-api-key": "test-admin-key"}
DATA_KEY = "test-key"


def _chat(client) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-api-key": DATA_KEY},
        json={"model": "mock/test-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200, resp.text


def test_metrics_ohne_schluessel_ist_401(client):
    resp = client.get("/metrics")
    assert resp.status_code == 401


def test_metrics_mit_daten_schluessel_ist_403(client):
    resp = client.get("/metrics", headers={"x-api-key": DATA_KEY})
    assert resp.status_code == 403


def test_metrics_mit_falschem_schluessel_ist_403(client):
    resp = client.get("/metrics", headers={"x-api-key": "garbage"})
    assert resp.status_code == 403


def test_metrics_mit_admin_schluessel_ist_200_header_und_bearer(client):
    assert client.get("/metrics", headers=ADMIN).status_code == 200
    resp = client.get("/metrics", headers={"authorization": "Bearer test-admin-key"})
    assert resp.status_code == 200
    assert "llm_proxy_requests_total" in resp.text or resp.text.startswith("#")


def test_metrics_ohne_admin_konfiguration_ist_aus_403(client, monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "admin_api_keys", "")
    assert client.get("/metrics", headers=ADMIN).status_code == 403
    assert client.get("/metrics").status_code == 403


def test_provider_usage_braucht_admin_schluessel(client):
    assert client.get("/metrics/provider-usage").status_code == 401
    assert client.get("/metrics/provider-usage", headers={"x-api-key": DATA_KEY}).status_code == 403
    assert client.get("/metrics/provider-usage", headers=ADMIN).status_code == 200


def test_kein_schluessel_praefix_in_metriken_und_admin_stats(client):
    _chat(client)
    body = client.get("/metrics", headers=ADMIN).text
    assert "llm_proxy_per_key_requests_total" in body
    # Kein Klartext-Praefix des Daten-Schluessels, weder 8 noch 4 Zeichen.
    assert DATA_KEY not in body
    assert "test-key" not in body
    assert "test-ke" not in body
    assert 'api_key="' not in body
    m = re.search(r'llm_proxy_per_key_requests_total\{key_ref="(k_[0-9a-f]{8})"\} 1', body)
    assert m, body
    stats = client.get("/admin/stats", headers=ADMIN)
    assert stats.status_code == 200
    assert DATA_KEY not in stats.text
    assert m.group(1) in stats.json()["per_key_requests"]


def test_key_ref_ist_stabil_und_ohne_klartext():
    from app.metrics import key_ref

    assert key_ref("abcdefghijklmnop") == key_ref("abcdefghijklmnop")
    assert key_ref("abcdefghijklmnop") != key_ref("abcdefghijklmnoq")
    assert "abcdefgh" not in key_ref("abcdefghijklmnop")
    assert key_ref(None) == "anonymous"
    assert re.fullmatch(r"k_[0-9a-f]{8}", key_ref("x"))
