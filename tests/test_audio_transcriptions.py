"""Tests for POST /v1/audio/transcriptions — Whisper parameter pass-through.

Scope:
  - prompt, temperature, response_format are forwarded to the outgoing OVH HTTP
    call (mock only on httpx.AsyncClient.post).
  - Without the optional fields no extra overhead is sent upstream.
  - response_format=verbose_json returns segment fields (no_speech_prob,
    avg_logprob, compression_ratio) unchanged if the upstream delivers them.
"""
from __future__ import annotations

import importlib
import io
import struct
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def _minimal_wav() -> bytes:
    """Create a minimal valid WAV file (44 byte header, no samples), enough for the
    endpoint to accept it (size > 0).
    """
    num_samples = 0
    data_size = num_samples * 2  # 16-bit mono
    riff_size = 36 + data_size

    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", riff_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))       # Subchunk1Size
    buf.write(struct.pack("<H", 1))        # PCM
    buf.write(struct.pack("<H", 1))        # Mono
    buf.write(struct.pack("<I", 16000))    # SampleRate
    buf.write(struct.pack("<I", 32000))    # ByteRate
    buf.write(struct.pack("<H", 2))        # BlockAlign
    buf.write(struct.pack("<H", 16))       # BitsPerSample
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    return buf.getvalue()


def _make_ovh_response(
    text: str = "Hallo Welt",
    with_segments: bool = False,
) -> MagicMock:
    """Create a mock httpx response returning an OVH Whisper JSON."""
    segments: list[dict[str, Any]] = []
    if with_segments:
        segments = [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": 2.5,
                "text": text,
                "tokens": [50364, 2425],
                "temperature": 0.0,
                "avg_logprob": -0.23,
                "compression_ratio": 1.1,
                "no_speech_prob": 0.012,
            }
        ]

    response_data: dict[str, Any] = {
        "text": text,
        "language": "de",
        "duration": 2.5,
        "segments": segments,
        "words": [],
    }

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = MagicMock(return_value=response_data)
    return mock_resp


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def transcription_client(monkeypatch: pytest.MonkeyPatch):
    """TestClient with minimal env vars for the transcriptions endpoint.

    No PRIMARY_PROVIDER needed since _whisper_ovh calls httpx directly (no
    ProviderRegistry lookup). OVH credentials are dummies.
    """
    monkeypatch.setenv("PROXY_API_KEYS", "test-key")
    monkeypatch.setenv("OVH_BASE_URL", "https://fake-ovh.example.com/v1")
    monkeypatch.setenv("OVH_API_KEY", "fake-ovh-key")
    monkeypatch.setenv("PRIMARY_PROVIDER", "mock")
    monkeypatch.setenv("DEFAULT_PROVIDER", "mock")
    monkeypatch.setenv("FALLBACK_PROVIDERS", "mock")
    monkeypatch.setenv("METRICS_ENABLED", "false")
    monkeypatch.delenv("REDIS_URL", raising=False)

    import app.config
    import app.main

    importlib.reload(app.config)
    importlib.reload(app.main)

    from fastapi.testclient import TestClient

    with TestClient(app.main.app) as tc:
        yield tc


# ---------------------------------------------------------------------------
# Helper: POST /v1/audio/transcriptions with mocked httpx
# ---------------------------------------------------------------------------

def _post_transcription(
    client,
    *,
    prompt: str | None = None,
    temperature: float | None = None,
    response_format: str | None = None,
    language: str | None = None,
    captured: list[dict[str, Any]] | None = None,
):
    """Send a transcriptions request and return (response, captured_kwargs).

    ``captured`` is an out parameter: after the call it holds the kwargs of
    httpx.AsyncClient.post() so tests can inspect form_data.
    """
    audio = _minimal_wav()

    # Mock of the outgoing OVH HTTP call
    mock_resp = _make_ovh_response(with_segments=response_format == "verbose_json")

    async def fake_post(url, **kwargs):
        if captured is not None:
            captured.append({"url": url, **kwargs})
        return mock_resp

    mock_client_instance = AsyncMock()
    mock_client_instance.post = fake_post
    mock_client_instance.__aenter__ = AsyncMock(return_value=mock_client_instance)
    mock_client_instance.__aexit__ = AsyncMock(return_value=False)

    form: dict[str, Any] = {"model": "whisper-1"}
    if language is not None:
        form["language"] = language
    if prompt is not None:
        form["prompt"] = prompt
    if temperature is not None:
        form["temperature"] = str(temperature)
    if response_format is not None:
        form["response_format"] = response_format

    with patch("app.main.httpx.AsyncClient", return_value=mock_client_instance):
        resp = client.post(
            "/v1/audio/transcriptions",
            headers={"x-api-key": "test-key"},
            data=form,
            files={"file": ("test.wav", audio, "audio/wav")},
        )
    return resp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestWhisperParamsForwarding:
    """Prueft, dass prompt/temperature/response_format unveraendert an OVH gehen."""

    def test_prompt_forwarded_to_ovh(self, transcription_client):
        """prompt is sent upstream in form_data."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(
            transcription_client,
            prompt="Transkribiere auf Deutsch",
            captured=captured,
        )
        assert resp.status_code == 200, resp.text
        assert len(captured) == 1
        sent_data: dict[str, str] = captured[0]["data"]
        assert sent_data.get("prompt") == "Transkribiere auf Deutsch"

    def test_temperature_forwarded_to_ovh(self, transcription_client):
        """temperature != 0.0 is sent upstream in form_data."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(
            transcription_client,
            temperature=0.3,
            captured=captured,
        )
        assert resp.status_code == 200, resp.text
        assert len(captured) == 1
        sent_data: dict[str, str] = captured[0]["data"]
        assert sent_data.get("temperature") == "0.3"

    def test_response_format_forwarded_to_ovh(self, transcription_client):
        """response_format is always sent in form_data."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(
            transcription_client,
            response_format="verbose_json",
            captured=captured,
        )
        assert resp.status_code == 200, resp.text
        assert len(captured) == 1
        sent_data: dict[str, str] = captured[0]["data"]
        assert sent_data.get("response_format") == "verbose_json"

    def test_all_three_params_forwarded(self, transcription_client):
        """prompt + temperature + response_format gemeinsam werden alle gesendet."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(
            transcription_client,
            prompt="Fachbegriffe: Kalibrierung",
            temperature=0.2,
            response_format="verbose_json",
            captured=captured,
        )
        assert resp.status_code == 200, resp.text
        assert len(captured) == 1
        sent_data: dict[str, str] = captured[0]["data"]
        assert sent_data.get("prompt") == "Fachbegriffe: Kalibrierung"
        assert sent_data.get("temperature") == "0.2"
        assert sent_data.get("response_format") == "verbose_json"


class TestWhisperParamsNotSentWhenAbsent:
    """Without optional fields no overhead is sent upstream."""

    def test_prompt_absent_when_not_set(self, transcription_client):
        """No prompt field in the upstream request if no prompt was given."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(transcription_client, captured=captured)
        assert resp.status_code == 200, resp.text
        sent_data: dict[str, str] = captured[0]["data"]
        assert "prompt" not in sent_data

    def test_temperature_absent_at_default_zero(self, transcription_client):
        """temperature=0.0 (OpenAI default) is NOT sent upstream."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(transcription_client, temperature=0.0, captured=captured)
        assert resp.status_code == 200, resp.text
        sent_data: dict[str, str] = captured[0]["data"]
        assert "temperature" not in sent_data

    def test_response_format_default_json_sent(self, transcription_client):
        """response_format is always sent, also for 'json' (default)."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(transcription_client, captured=captured)
        assert resp.status_code == 200, resp.text
        sent_data: dict[str, str] = captured[0]["data"]
        # response_format is always sent (OVH expects it)
        assert sent_data.get("response_format") == "json"


class TestVerboseJsonSegmentFields:
    """verbose_json returns the segment fields unchanged."""

    def test_verbose_json_segments_contain_no_speech_prob(self, transcription_client):
        """no_speech_prob, avg_logprob, compression_ratio werden durchgereicht."""
        captured: list[dict[str, Any]] = []
        resp = _post_transcription(
            transcription_client,
            response_format="verbose_json",
            captured=captured,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        segments = body.get("segments")
        assert segments is not None and len(segments) > 0, "Keine Segmente in der Antwort"
        seg = segments[0]
        assert "no_speech_prob" in seg, "no_speech_prob fehlt im Segment"
        assert "avg_logprob" in seg, "avg_logprob fehlt im Segment"
        assert "compression_ratio" in seg, "compression_ratio fehlt im Segment"
        # values unchanged from the OVH mock
        assert seg["no_speech_prob"] == pytest.approx(0.012)
        assert seg["avg_logprob"] == pytest.approx(-0.23)
        assert seg["compression_ratio"] == pytest.approx(1.1)

    def test_non_verbose_json_has_no_segments(self, transcription_client):
        """Without verbose_json the endpoint returns no segments."""
        resp = _post_transcription(transcription_client, response_format="json")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # segments is None or absent when format != verbose_json
        assert body.get("segments") is None
