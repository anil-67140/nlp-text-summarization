import numpy as np
import pytest

from textSummarizer.core.types import Document, SummaryOptions
from textSummarizer.summarization.base import available_methods, create
from textSummarizer.summarization.extractive import EXTRACTIVE_METHODS
from textSummarizer.summarization.extractive._text import pagerank

DOC = (
    "The city council approved the new transit budget on Monday. The budget adds twelve bus routes and extends "
    "train service to the northern suburbs. Council members said the transit budget responds to years of "
    "complaints about slow commutes. Opponents argued the budget raises taxes on small businesses. "
    "A local baker said she worried about the new tax. Weather on Monday was sunny with light wind. "
    "Construction of the northern train extension will begin next spring. The transit agency expects "
    "ridership to grow by a third once the new bus routes open. Funding for the train extension comes "
    "from a regional grant and a bond measure. The council will review the budget again in October."
)
OPTS = SummaryOptions(max_words=50)


def test_registry_has_all_ten():
    assert set(EXTRACTIVE_METHODS) <= set(available_methods())
    assert len(EXTRACTIVE_METHODS) == 10


@pytest.mark.parametrize("name", EXTRACTIVE_METHODS)
def test_verbatim_offsets_order_budget_determinism(name):
    doc = Document.from_text(DOC)
    r1 = create(name).summarize(doc, OPTS)
    r2 = create(name).summarize(doc, OPTS)
    assert r1.text == r2.text and r1.verbatim
    starts = [s.start_char for s in r1.sources]
    assert starts == sorted(starts) and r1.sources
    for s in r1.sources:
        assert doc.text[s.start_char:s.end_char] == s.text
    assert len(r1.text.split()) <= 50


@pytest.mark.parametrize("name", EXTRACTIVE_METHODS)
def test_degenerate_inputs(name):
    m = create(name)
    one = m.summarize(Document.from_text("Just one sentence here."), OPTS)
    assert one.text == "Just one sentence here."
    dup = m.summarize(Document.from_text(("Same sentence again. " * 30).strip()), SummaryOptions(max_words=10))
    assert dup.text.count("Same sentence again.") == 1 or len(dup.text.split()) <= 10
    with pytest.raises(Exception):
        m.summarize(Document.from_text("   "), OPTS)


@pytest.mark.parametrize("name", EXTRACTIVE_METHODS)
def test_non_english_does_not_crash(name):
    text = ("یہ ایک تجرباتی جملہ ہے۔ دوسرا جملہ مختلف موضوع پر ہے۔ تیسرا جملہ پھر پہلے موضوع سے متعلق ہے۔ "
            "چوتھا جملہ آخری ہے۔ پانچواں جملہ بھی شامل ہے۔ چھٹا جملہ طویل ہے اور کئی الفاظ پر مشتمل ہے۔")
    r = create(name).summarize(Document.from_text(text), SummaryOptions(max_words=12))
    assert r.text


def test_bullets_format():
    r = create("textrank").summarize(Document.from_text(DOC), SummaryOptions(max_words=50, output_format="bullets"))
    assert all(line.startswith("- ") for line in r.text.splitlines())


def test_pagerank_matches_independent_numpy():
    w = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0]], float)
    got = pagerank(w, damping=0.85, tol=1e-12, max_iter=1000)
    trans = w / w.sum(axis=1, keepdims=True)
    google = 0.85 * trans.T + 0.15 / 4
    vals, vecs = np.linalg.eig(google)
    ref = np.real(vecs[:, np.argmax(np.real(vals))])
    ref = ref / ref.sum()
    assert np.allclose(got, ref, atol=1e-6)


def test_pagerank_disconnected_graph_sums_to_one():
    w = np.zeros((4, 4)); w[0, 1] = w[1, 0] = 1
    r = pagerank(w)
    assert r.shape == (4,) and abs(r.sum() - 1) < 1e-9


def test_embedding_fallback_is_disclosed_and_injectable_embedder_is_used():
    doc = Document.from_text(DOC)
    assert any("fallback" in w for w in create("embedding").summarize(doc, OPTS).warnings)
    calls = []
    def emb(texts):
        calls.append(len(texts)); return np.random.default_rng(0).random((len(texts), 8))
    r = create("embedding", embedder=emb).summarize(doc, OPTS)
    assert calls and not any("fallback" in w for w in r.warnings)


def test_position_prefers_lead():
    r = create("position").summarize(Document.from_text(DOC), SummaryOptions(max_words=20))
    assert r.sources[0].start_char == 0


def test_mmr_reduces_duplicates():
    text = ("The budget raises taxes. " * 4) + "Trains will run north. Buses will run south. Parks will open in May."
    plain = create("frequency").summarize(Document.from_text(text), SummaryOptions(max_words=12))
    mmr = create("frequency", redundancy_lambda=0.5).summarize(Document.from_text(text), SummaryOptions(max_words=12))
    assert mmr.text.count("budget raises taxes") <= plain.text.count("budget raises taxes")
