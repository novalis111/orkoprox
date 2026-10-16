"""Beweis: Der Antwort-Header `X-Orkoprox-Model-Deprecated` macht die Umleitung sichtbar."""

from __future__ import annotations

import pytest

from tests.mock_provider import TestMockProvider


@pytest.fixture()
def ovh_mock(client):  # noqa: ANN001
    import app.main as main

    main.provider_registry._providers["ovh"] = TestMockProvider(name="ovh")
    yield client
    main.provider_registry._providers.pop("ovh", None)


def _post(client, model: str, stream: bool = False):  # noqa: ANN001, ANN202
    return client.post(
        "/v1/chat/completions",
        headers={"x-api-key": "test-key"},
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream},
    )


def test_retired_model_answers_200_with_deprecation_header(ovh_mock) -> None:  # noqa: ANN001
    resp = _post(ovh_mock, "ovh/Qwen3-32B")
    assert resp.status_code == 200
    header = resp.headers["x-orkoprox-model-deprecated"]
    assert header.startswith("Qwen3-32B; successor=gpt-oss-120b; since=")
    assert resp.json()["model"] == "gpt-oss-120b"


def test_second_retired_model_also_redirected(ovh_mock) -> None:  # noqa: ANN001
    # Bare-Namen routen in der Test-Fixture (PRIMARY_PROVIDER=mock) an den Mock;
    # die Bare-Aufloesung gegen den echten Primary beweist test_ovh_catalog_deprecation.
    resp = _post(ovh_mock, "ovh/Llama-3.1-8B-Instruct")
    assert resp.status_code == 200
    assert "successor=Mistral-Nemo-Instruct-2407" in resp.headers["x-orkoprox-model-deprecated"]
    assert resp.json()["model"] == "Mistral-Nemo-Instruct-2407"


def test_retired_model_stream_carries_header(ovh_mock) -> None:  # noqa: ANN001
    resp = _post(ovh_mock, "ovh/Mistral-7B-Instruct-v0.3", stream=True)
    assert resp.status_code == 200
    assert "successor=Mistral-Nemo-Instruct-2407" in resp.headers["x-orkoprox-model-deprecated"]
    assert "[DONE]" in resp.text


def test_live_model_has_no_deprecation_header(ovh_mock) -> None:  # noqa: ANN001
    resp = _post(ovh_mock, "ovh/gpt-oss-120b")
    assert resp.status_code == 200
    assert "x-orkoprox-model-deprecated" not in resp.headers
