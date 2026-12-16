import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from dialogue_summarizer.api import create_app
from dialogue_summarizer.config import Settings
from dialogue_summarizer.model import Summarizer


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def test_health_and_ready(client):
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    assert client.get("/ready").json() == {"status": "ready"}


def test_summarize_ok_and_request_id(client):
    r = client.post(
        "/v1/summarize",
        json={"dialogue": "Anna: lunch tomorrow\nBen: yes at noon"},
        headers={"X-Request-ID": "abc"},
    )
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"summary", "truncated", "input_tokens", "latency_ms"}
    assert r.headers["X-Request-ID"] == "abc"


def test_request_id_generated(client):
    assert len(client.get("/health").headers["X-Request-ID"]) == 12


def test_validation_errors(client):
    assert client.post("/v1/summarize", json={"dialogue": ""}).status_code == 422
    assert client.post("/v1/summarize", json={}).status_code == 422
    assert client.post("/v1/summarize/batch", json={"dialogues": []}).status_code == 422


def test_batch_ok_and_limits(client):
    ok = client.post("/v1/summarize/batch", json={"dialogues": ["Anna: hi", "Ben: ok"]})
    assert ok.status_code == 200
    assert len(ok.json()["summaries"]) == 2
    too_many = client.post("/v1/summarize/batch", json={"dialogues": ["a"] * 4})
    assert too_many.status_code == 413


def test_input_too_long_is_413(client):
    assert client.post("/v1/summarize", json={"dialogue": "x" * 501}).status_code == 413


def test_api_key_enforced(settings):
    secured = settings.model_copy(update={"api_key": SecretStr("s3cret")})
    with TestClient(create_app(secured)) as c:
        body = {"dialogue": "Anna: hi"}
        assert c.post("/v1/summarize", json=body).status_code == 401
        assert c.post("/v1/summarize", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
        assert (
            c.post("/v1/summarize", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
        )
        assert c.get("/health").status_code == 200  # ops endpoints stay open


def test_missing_model_degrades_gracefully(tmp_path):
    cfg = Settings(model_path=tmp_path / "nope", device="cpu", _env_file=None)
    with TestClient(create_app(cfg, Summarizer.from_settings)) as c:
        assert c.get("/health").json()["model_loaded"] is False
        r = c.get("/ready")
        assert r.status_code == 503
        assert "DS_MODEL_PATH" in r.json()["detail"]
        assert c.post("/v1/summarize", json={"dialogue": "hi"}).status_code == 503


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"
