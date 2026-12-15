from __future__ import annotations

import random

import numpy as np
import pytest

from textSummarizer.chunking import (
    STRATEGIES,
    chunk_document,
    chunk_text,
    chunk_text_with_report,
    compare_strategies,
)
from textSummarizer.core.errors import ChunkingError
from textSummarizer.core.types import Document, ExtractionReport, Page
from textSummarizer.preprocessing import split_sentences
from textSummarizer.utils.tokens import heuristic_token_count

PARA = (
    "Cats sleep a lot. They purr when happy. Dr. Brown studies felines at 3.5 hours per day.\n\n"
    "Stock markets fell today. Investors sold bonds. Analysts expect more volatility next week.\n\n"
    "Photosynthesis converts light to energy. Plants need water. Leaves contain chlorophyll."
)


def wc(t: str) -> int:
    return len(t.split())


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_exact_offsets_and_bound(strategy: str) -> None:
    chunks = chunk_text(PARA, strategy, max_tokens=20, doc_id="d")
    assert chunks
    for i, c in enumerate(chunks):
        assert PARA[c.start_char:c.end_char] == c.text
        assert c.token_count == heuristic_token_count(c.text) <= 20
        assert c.chunk_id == i and c.doc_id == "d"


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_empty_input(strategy: str) -> None:
    chunks, rep = chunk_text_with_report("  \n ", strategy)
    assert chunks == [] and rep.n_chunks == 0 and rep.mean_tokens == 0.0


def test_token_bound_property_random_text() -> None:
    rng = random.Random(7)
    words = ["alpha", "beta.", "Gamma", "δ", "x" * 40, "。", "یہ", "end!", "\n\n", "\n", "3.5", "Dr."]
    for trial in range(60):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 120)))
        mx = rng.choice([3, 5, 8, 16, 40])
        counter = heuristic_token_count if trial % 2 else wc
        for strategy in STRATEGIES:
            for ov in (0, mx // 3):
                for c in chunk_text(text, strategy, mx, ov, counter):
                    assert c.token_count <= mx
                    assert counter(c.text) == c.token_count
                    assert text[c.start_char:c.end_char] == c.text


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
def test_whole_sentences_preserved(strategy: str) -> None:
    chunks, rep = chunk_text_with_report(PARA, strategy, max_tokens=60, token_counter=wc)
    assert rep.sentences_split_across_chunks == 0 and rep.oversized_sentence_splits == 0
    for s in split_sentences(PARA):
        assert any(c.start_char <= s.start and s.end <= c.end_char for c in chunks)


def test_oversized_sentence_split_counted() -> None:
    text = "Short one. " + " ".join(f"w{i}" for i in range(50)) + ". Tail."
    chunks, rep = chunk_text_with_report(text, "sentence", max_tokens=10, token_counter=wc)
    assert rep.oversized_sentence_splits == 1 and rep.sentences_split_across_chunks >= 1
    assert all(c.token_count <= 10 for c in chunks)
    assert any("exceeded" in w for w in rep.warnings)
    assert all(not c.text.startswith(" ") and not c.text.endswith(" ") for c in chunks)


def test_overlap() -> None:
    text = " ".join(f"Sentence number {i} here." for i in range(12))
    plain = chunk_text(text, "sentence", 12, 0, wc)
    over = chunk_text(text, "sentence", 12, 4, wc)
    assert all(a.end_char <= b.start_char for a, b in zip(plain, plain[1:], strict=False))
    assert any(a.end_char > b.start_char for a, b in zip(over, over[1:], strict=False))
    assert over[-1].end_char == len(text)
    assert all(c.token_count <= 12 for c in over)


@pytest.mark.parametrize(
    "text",
    [
        "یہ پہلا جملہ ہے۔ یہ دوسرا جملہ ہے۔ یہ تیسرا جملہ ہے۔ " * 6,
        "هذه جملة أولى. وهذه جملة ثانية؟ وهذه ثالثة. " * 6,
        "今日は晴れです。明日は雨です。明後日は曇りです。" * 8,
    ],
)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_multilingual(text: str, strategy: str) -> None:
    chunks = chunk_text(text, strategy, max_tokens=15)
    assert len(chunks) > 1
    assert all(c.token_count <= 15 and text[c.start_char:c.end_char] == c.text for c in chunks)


def test_cjk_without_spaces_character_split() -> None:
    text = "漢" * 100
    chunks = chunk_text(text, "token", 10, token_counter=len)
    assert [c.text for c in chunks] == ["漢" * 10] * 10


def test_semantic_with_embedder_and_fallback() -> None:
    topics = ["cats purr softly", "stocks fell sharply", "plants need water"]
    text = " ".join(f"{t} number {i}." for t in topics for i in range(6))

    def embedder(sents: list[str]) -> np.ndarray:
        return np.array([[float(t.split()[0] == w) for w in ("cats", "stocks", "plants")] for t in sents])

    chunks, rep = chunk_text_with_report(text, "semantic", 40, token_counter=wc, embedder=embedder)
    assert rep.warnings == [] and len(chunks) >= 3
    _, rep2 = chunk_text_with_report(text, "semantic", 40, token_counter=wc)
    assert any("TF-IDF" in w for w in rep2.warnings)

    def bad(_: list[str]) -> np.ndarray:
        raise RuntimeError("boom")

    _, rep3 = chunk_text_with_report(text, "semantic", 40, token_counter=wc, embedder=bad)
    assert any("Embedder failed" in w for w in rep3.warnings)


def test_invalid_args() -> None:
    with pytest.raises(ChunkingError):
        chunk_text("x", "nope")
    with pytest.raises(ChunkingError):
        chunk_text("x", "token", max_tokens=0)
    with pytest.raises(ChunkingError):
        chunk_text("x", "token", max_tokens=5, overlap_tokens=5)


def _doc(pages: list[str], sections: list[dict] | None = None, source: str = "pdf") -> Document:
    rep = ExtractionReport("f", source, len(pages), 0, "ok")
    meta = {"sections": sections} if sections else {}
    return Document("abc", "f", source, [Page(i + 1, t) for i, t in enumerate(pages)], rep, meta)


def test_chunk_document_pages_and_sections() -> None:
    p1 = "Intro sentence one. Intro sentence two."
    p2 = "Methods sentence one. Methods sentence two."
    doc_text = p1 + "\n\n" + p2
    doc = _doc([p1, p2], [
        {"title": "Intro", "start_char": 0, "end_char": len(p1) + 2, "page": 1},
        {"title": "Methods", "start_char": len(p1) + 2, "end_char": len(doc_text), "page": 2},
    ])
    assert doc.text == doc_text
    chunks = chunk_document(doc, "sentence", max_tokens=6, token_counter=wc)
    assert chunks[0].page_start == 1 and chunks[0].section == "Intro"
    assert chunks[-1].page_end == 2 and chunks[-1].section == "Methods"
    assert doc.text[chunks[0].start_char:chunks[0].end_char] == chunks[0].text


def test_chunk_document_no_pages_or_sections() -> None:
    doc = Document.from_text("One. Two. Three.")
    for c in chunk_document(doc, "sentence", max_tokens=3, token_counter=wc):
        assert c.page_start is None and c.page_end is None and c.section is None
    assert chunk_document(_doc(["A b. C d."]), max_tokens=50)[0].section is None


def test_compare_strategies() -> None:
    rows = compare_strategies(PARA, 20)
    assert [r["strategy"] for r in rows] == list(STRATEGIES)
    assert all(r["seconds"] >= 0 and r["max_tokens"] <= 20 for r in rows)
