import json

import pytest
from app.services.ui_logic import (
    History,
    benchmark_tables,
    build_report,
    compare,
    export_summary,
    load_inputs,
    make_options,
    provenance_notice,
    reports_table,
    source_html,
    usage_line,
)

from textSummarizer.core.settings import Settings
from textSummarizer.core.types import Document
from textSummarizer.service import SummarizationService

TEXT = " ".join(f"Sentence {i} discusses the city transit budget and bus routes in district {i % 4}." for i in range(25))
S = Settings(respect_robots_txt=False, _env_file=None)


@pytest.fixture(scope="module")
def svc():
    return SummarizationService(S)


def test_load_inputs_reports_failures_instead_of_hiding_them(tmp_path):
    good, bad, empty = tmp_path / "a.txt", tmp_path / "b.exe", tmp_path / "c.txt"
    good.write_text(TEXT)
    bad.write_bytes(b"MZ\x90\x00")
    empty.write_text("   ")
    out = load_inputs("pasted text here.", [str(good), str(bad), str(empty)], None, S)
    assert [d.name for d in out.docs] == ["pasted-text", "a.txt"]
    assert any("b.exe" in e for e in out.errors) and any("c.txt" in e for e in out.errors)
    assert len(out.reports) == 4  # pasted text + every uploaded file, including the rejected one
    assert {r['file_name']: r['status'] for r in out.reports}['b.exe'] == 'failed'
    rows = reports_table(out.reports)
    assert rows[0][0] == "pasted-text" and rows[0][4] == "ok"


def test_url_failure_is_a_message_not_a_crash():
    out = load_inputs(url="http://127.0.0.1/secret", settings=S)
    assert not out.docs and out.errors and "not allowed" in out.errors[0].lower()
    assert out.reports and out.reports[0]["status"] == "failed"


def test_summary_provenance_and_source_highlighting(svc):
    doc = Document.from_text(TEXT)
    res = svc.summarize(doc, "textrank", make_options("short", "general", "paragraph", "", "", False, False,
                                                      False, False, 0.2, None))
    assert "verbatim" in provenance_notice(res) and "<mark>" in source_html(doc, res)
    assert "textrank" in usage_line(res)
    res.verbatim, res.sources = False, []
    assert "AI-generated" in provenance_notice(res) and "<mark>" not in source_html(doc, res)


def test_compare_runs_same_input_and_isolates_failures(svc):
    doc = Document.from_text(TEXT)
    opts = make_options("short", "general", "paragraph", "", "", False, False, False, False, 0.0, None)
    rows = compare(doc, ["textrank", "lsa", "definitely-not-a-method"], opts, svc)
    assert [r["method"] for r in rows] == ["textrank", "lsa", "definitely-not-a-method"]
    assert rows[0]["summary"] and rows[1]["summary"] and rows[2]["error"] and not rows[2]["summary"]


def test_exports_contain_expected_content_and_are_valid(svc):
    doc = Document.from_text(TEXT)
    res = svc.summarize(doc, "tfidf", make_options("short", "general", "bullets", "", "", False, False, False,
                                                   False, 0.0, None))
    md = open(export_summary(res, doc, "md"), encoding="utf-8").read()
    assert "# Summary report" in md and doc.report.sha256 in md and "Supporting source passages" in md
    assert open(export_summary(res, doc, "txt")).read().strip() == res.text.strip()
    j = json.load(open(export_summary(res, doc, "json")))
    assert j["method"] == "tfidf" and j["verbatim"] is True and j["extraction"]["status"] == "ok"
    assert "Warnings" not in build_report(res, None) or res.warnings


def test_history_keeps_metadata_only(svc):
    doc, h = Document.from_text(TEXT, name="secret-doc.txt"), History()
    res = svc.summarize(doc, "frequency", make_options("short", "general", "paragraph", "", "", False, False,
                                                       False, False, 0.0, None))
    h.add(res, doc.name)
    flat = json.dumps(h.rows)
    assert "secret-doc.txt" in flat and "Sentence 3" not in flat and res.text[:30] not in flat


def test_benchmark_tables_never_invents_results(tmp_path):
    assert benchmark_tables(tmp_path) == {}
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "results.md").write_text("# real table")
    assert benchmark_tables(tmp_path) == {"demo": "# real table"}


def test_service_catalogue_flags_unavailable_methods_and_rejects_unknown(svc):
    info = {m.name: m for m in svc.methods()}
    assert info["textrank"].available and info["llm"].external
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        assert not info["abstractive:bart-large-cnn"].available and "torch" in info["abstractive:bart-large-cnn"].note
    from textSummarizer.core.errors import SummarizerError
    with pytest.raises(SummarizerError):
        svc.summarize(Document.from_text(TEXT), "nope")
    with pytest.raises(SummarizerError):
        svc.summarize(Document.from_text("   "), "textrank")


def test_collection_summary_returns_per_document_results(svc):
    docs = [Document.from_text(TEXT, name="a"), Document.from_text(TEXT.replace("bus", "rail"), name="b")]
    out = svc.summarize_collection(docs, "textrank", make_options("short", "general", "paragraph", "", "", False,
                                                                  False, False, False, 0.0, None))
    assert [n for n, _ in out["documents"]] == ["a", "b"] and out["overall"].metadata["n_documents"] == 2
    assert out["overall"].usage.calls >= 3
