import pytest
from tests.helpers import FakeGen, make_text

from textSummarizer.core.errors import ContextOverflowError
from textSummarizer.core.types import Document
from textSummarizer.summarization.long_document import LongDocSummarizer, choose_strategy
from textSummarizer.summarization.long_document import strategies as S


def doc(n=60, sections=False):
    d = Document.from_text(make_text(n))
    if sections:
        t = d.text
        mid = t.index("Sentence30")
        d.metadata["sections"] = [{"title": "A", "start_char": 0, "end_char": mid, "page": None},
                                  {"title": "B", "start_char": mid, "end_char": len(t), "page": None}]
    return d


def test_stuff_fits_and_overflows(opts):
    short = Document.from_text("one two three four five")
    assert S.stuff(short, FakeGen(), opts).metadata["n_chunks"] == 1
    with pytest.raises(ContextOverflowError):
        S.stuff(doc(), FakeGen(max_input_tokens=60), opts)


def test_map_reduce_covers_whole_document_no_truncation(opts):
    g, d = FakeGen(max_input_tokens=60), doc(60)
    r = S.map_reduce(d, g, opts)
    seen = " ".join(c[1] for c in g.calls if c[0] == "map")
    assert all(f"Sentence{i} " in seen for i in range(60))  # every sentence reached the model
    assert r.metadata["n_chunks"] == len([c for c in g.calls if c[0] == "map"]) > 1
    assert len(r.metadata["chunk_summaries"]) == r.metadata["n_chunks"]
    assert r.method == "longdoc:map_reduce" and r.usage.calls == len(g.calls)


def test_map_reduce_collapses_recursively(opts):
    g = FakeGen(max_input_tokens=40, ratio=0.5)  # halves text -> several collapse levels needed
    r = S.map_reduce(doc(80), g, opts)
    assert r.metadata["depth"] >= 1 and any(c[0] == "reduce" for c in g.calls)


def test_map_reduce_convergence_guard(opts):
    g = FakeGen(max_input_tokens=40, keep=1000)  # identity "summarizer": never shrinks
    with pytest.raises(ContextOverflowError, match="not shrinking|depth"):
        S.map_reduce(doc(80), g, opts)


def test_map_reduce_parallel_matches_sequential(opts):
    a = S.map_reduce(doc(60), FakeGen(), opts, max_workers=1).metadata["chunk_summaries"]
    b = S.map_reduce(doc(60), FakeGen(), opts, max_workers=4).metadata["chunk_summaries"]
    assert a == b


def test_refine_is_sequential_and_size_guarded(opts):
    g = FakeGen(max_input_tokens=80)
    r = S.refine(doc(40), g, opts)
    assert g.calls[0][0] == "map" and all(c[0] == "refine" for c in g.calls[1:])
    assert all(c[2] is not None for c in g.calls[1:]) and r.metadata["n_chunks"] == len(g.calls)
    # a generator whose summary never shrinks eventually cannot fit summary + next chunk
    class Growing(FakeGen):  # "summary" keeps everything seen so far, so it eventually cannot fit
        def __call__(self, text, options, stage="single", previous_summary=None):
            out, u = super().__call__(text, options, stage, previous_summary)
            return ((previous_summary or "") + " " + text).strip(), u

    with pytest.raises(ContextOverflowError):
        S.refine(doc(40), Growing(max_input_tokens=80), opts)


def test_hierarchical_with_and_without_sections(opts):
    with_secs = S.hierarchical(doc(60, sections=True), FakeGen(), opts)
    assert with_secs.metadata["used_document_sections"] and [s["title"] for s in
                                                              with_secs.metadata["section_summaries"]] == ["A", "B"]
    without = S.hierarchical(doc(60), FakeGen(), opts)
    assert not without.metadata["used_document_sections"] and without.metadata["n_chunks"] >= 2


def test_oversized_section_is_still_fully_summarized(opts):
    g = FakeGen(max_input_tokens=40)
    d = doc(60)
    d.metadata["sections"] = [{"title": "All", "start_char": 0, "end_char": len(d.text), "page": None}]
    S.hierarchical(d, g, opts)
    seen = " ".join(c[1] for c in g.calls)
    assert all(f"Sentence{i} " in seen for i in range(60))


def test_choose_strategy_and_wrapper(opts):
    g = FakeGen(max_input_tokens=60)
    assert choose_strategy(10, g) == "stuff" and choose_strategy(999, g) == "map_reduce"
    assert choose_strategy(999, g, has_sections=True) == "hierarchical"
    assert choose_strategy(999, g, order_matters=True) == "refine"
    r = LongDocSummarizer(g, "auto").summarize(doc(60), opts)
    assert r.method.startswith("longdoc:") and r.text
    with pytest.raises(ValueError):
        LongDocSummarizer(g, "bogus")
