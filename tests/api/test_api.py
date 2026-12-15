import time

import fitz
import pytest
from api.main import create_app
from fastapi.testclient import TestClient

from textSummarizer.core.settings import get_settings

TEXT = " ".join(f"Sentence {i} discusses the city transit budget and the new bus routes in district {i % 4}."
                for i in range(30))


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    def build(**env):
        monkeypatch.setenv("SUMMARIZER_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setenv("SUMMARIZER_LOG_JSON", "false")
        for k, v in env.items():
            monkeypatch.setenv(f"SUMMARIZER_{k}", v)
        get_settings.cache_clear()
        return TestClient(create_app())
    yield build
    get_settings.cache_clear()


def test_health_models_and_headers(make_client):
    c = make_client()
    r = c.get("/health")
    assert r.status_code == 200 and r.headers["x-content-type-options"] == "nosniff" and "x-request-id" in r.headers
    names = {m["name"]: m for m in c.get("/v1/models").json()}
    assert "textrank" in names and names["textrank"]["available"] and names["llm"]["external"] is True


def test_summarize_text_structure_and_disclosure(make_client):
    r = make_client().post("/v1/summarize/text", json={"text": TEXT, "method": "textrank",
                                                        "options": {"length": "short", "output_format": "bullets"}})
    assert r.status_code == 200
    j = r.json()
    assert j["verbatim"] is True and j["ai_generated"] is False and j["sources"] and j["extraction"]["status"] == "ok"
    assert all(TEXT[s["start_char"]:s["end_char"]] == s["text"] for s in j["sources"])
    assert j["summary"].startswith("- ") and len(j["summary"].split()) <= 80 + 2 * len(j["sources"])


@pytest.mark.parametrize("body,code", [
    ({"text": "   "}, 422), ({"text": ""}, 422), ({}, 422), ({"text": "ok text. more", "method": "nope"}, 422),
    ({"text": "ok text. more", "options": {"length": "huge"}}, 422), ({"text": "ok", "options": {"temperature": 9}}, 422),
])
def test_invalid_inputs(make_client, body, code):
    assert make_client().post("/v1/summarize/text", json=body).status_code == code


def test_auth_and_rate_limit(make_client):
    c = make_client(API_KEYS='["secret-key-1"]', API_RATE_LIMIT_PER_MINUTE="3")
    assert c.get("/v1/models").status_code == 401
    assert c.get("/v1/models", headers={"x-api-key": "wrong"}).status_code == 401
    ok = {"x-api-key": "secret-key-1"}
    assert [c.get("/v1/models", headers=ok).status_code for _ in range(3)] == [200, 200, 200]
    r = c.get("/v1/models", headers=ok)
    assert r.status_code == 429 and "retry-after" in r.headers
    assert c.get("/health").status_code == 200  # health stays open for orchestrators


def test_upload_pdf_txt_and_rejections(make_client):
    c = make_client(MAX_UPLOAD_MB="1")
    d = fitz.open()
    p = d.new_page()
    y = 80
    for line in TEXT.split(". ")[:20]:
        p.insert_text((40, y), line[:90]); y += 14
    r = c.post("/v1/summarize/upload", files={"file": ("a.pdf", d.tobytes(), "application/pdf")})
    assert r.status_code == 200 and r.json()["extraction"]["pages"] == 1
    assert c.post("/v1/summarize/upload", files={"file": ("a.txt", TEXT.encode(), "text/plain")}).status_code == 200
    assert c.post("/v1/summarize/upload", files={"file": ("x.txt", b"MZ\x90\x00bin", "text/plain")}).status_code == 415
    assert c.post("/v1/summarize/upload", files={"file": ("big.txt", b"a " * 800_000, "text/plain")}).status_code == 413
    assert c.post("/v1/summarize/upload", files={"file": ("e.txt", b"   \n ", "text/plain")}).status_code == 422


def test_url_ssrf_blocked_and_fetch_mocked(make_client, monkeypatch):
    c = make_client()
    for bad in ("http://127.0.0.1/", "http://169.254.169.254/", "file:///etc/passwd", "http://localhost:8080/x"):
        r = c.post("/v1/summarize/url", json={"url": bad})
        assert r.status_code == 400 and r.json()["error"] == "UnsafeURLError", bad
    from textSummarizer.ingestion import ingest_text
    monkeypatch.setattr("api.main.ingest_url", lambda url, settings=None: ingest_text(TEXT, name=url))
    assert c.post("/v1/summarize/url", json={"url": "https://example.com/a"}).status_code == 200


def test_multi_document_job_lifecycle_and_delete(make_client):
    c = make_client()
    files = [("files", ("a.txt", TEXT.encode(), "text/plain")),
             ("files", ("b.txt", (TEXT.replace("bus", "rail")).encode(), "text/plain")),
             ("files", ("bad.exe", b"MZ00", "application/octet-stream"))]
    r = c.post("/v1/jobs/summarize/multi", files=files)
    assert r.status_code == 202
    jid = r.json()["job_id"]
    for _ in range(100):
        j = c.get(f"/v1/jobs/{jid}").json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j
    res = j["result"]
    assert len(res["documents"]) == 2 and res["overall"]["metadata"]["n_documents"] == 2
    assert any(rp["status"] == "failed" and rp["file_name"] == "bad.exe" for rp in res["reports"])
    assert c.delete(f"/v1/jobs/{jid}").status_code == 204 and c.get(f"/v1/jobs/{jid}").status_code == 404
    assert c.get("/v1/jobs/nonexistent").status_code == 404


def test_jobs_are_isolated_per_api_key(make_client):
    c = make_client(API_KEYS='["key-aaaa","key-bbbb"]')
    files = [("files", ("a.txt", TEXT.encode(), "text/plain"))]
    jid = c.post("/v1/jobs/summarize/multi", files=files, headers={"x-api-key": "key-aaaa"}).json()["job_id"]
    assert c.get(f"/v1/jobs/{jid}", headers={"x-api-key": "key-bbbb"}).status_code == 404


def test_llm_without_model_and_evaluate_endpoint(make_client):
    c = make_client()
    r = c.post("/v1/summarize/text", json={"text": TEXT, "method": "llm"})
    assert r.status_code == 503
    ev = c.post("/v1/evaluate", json={"summary": "The council approved a budget.", "reference": "A budget was approved.",
                                      "source": TEXT, "metrics": ["rouge1", "compression_ratio", "bertscore"]})
    assert ev.status_code == 200
    vals = {v["name"]: v for v in ev.json()["values"]} if isinstance(ev.json().get("values"), list) else ev.json()
    assert "rouge1" in str(vals) and "bertscore" in str(vals)


def test_errors_never_leak_internals(make_client):
    r = make_client().post("/v1/summarize/upload", files={"file": ("a.pdf", b"%PDF-1.4 garbage", "application/pdf")})
    assert r.status_code == 422 and "Traceback" not in r.text and "/home/" not in r.text
