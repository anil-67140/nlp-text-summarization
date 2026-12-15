import pytest
from tests.helpers import make_text

from textSummarizer.core.errors import SummarizerError
from textSummarizer.core.types import Document, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.summarization.base import Summarizer, available_methods, create
from textSummarizer.summarization.hybrid import STRATEGIES, HybridSummarizer


class StubGen(Summarizer):
    name, category = "stub-gen", "abstractive"

    def __init__(self):
        self.inputs = []

    def summarize(self, document, options=None):
        self.inputs.append(document.text)
        return SummaryResult(text=" ".join(document.text.split()[:6]), method=self.name, category="abstractive",
                             usage=UsageStats(input_tokens=len(document.text.split()), output_tokens=6, calls=1))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_runs_with_stubs(strategy):
    g = StubGen()
    r = HybridSummarizer(generator=g, strategy=strategy, extract_words=120).summarize(
        Document.from_text(make_text(60)), SummaryOptions(max_words=30))
    assert r.category == "hybrid" and r.method == f"hybrid:{strategy}" and r.text and g.inputs
    assert r.usage.calls >= 1 and r.metadata["strategy"] == strategy


def test_extract_then_abstract_shrinks_generator_input_and_keeps_sources():
    g = StubGen()
    doc = Document.from_text(make_text(80))
    r = HybridSummarizer(generator=g, strategy="extract_then_abstract", extract_words=100).summarize(doc)
    assert len(g.inputs[0].split()) <= 100 < len(doc.text.split())
    assert r.sources and all(doc.text[s.start_char:s.end_char] == s.text for s in r.sources)


def test_topic_based_makes_several_topic_calls_and_tiny_docs_fall_back():
    g = StubGen()
    r = HybridSummarizer(generator=g, strategy="topic_based").summarize(Document.from_text(make_text(60)))
    assert r.metadata["n_topics"] >= 2 and len(g.inputs) == r.metadata["n_topics"] + 1
    g2 = StubGen()
    r2 = HybridSummarizer(generator=g2, strategy="topic_based").summarize(Document.from_text("One. Two. Three."))
    assert any("Too few sentences" in w for w in r2.warnings)


def test_hierarchical_uses_document_sections():
    g, d = StubGen(), Document.from_text(make_text(40))
    mid = d.text.index("Sentence20")
    d.metadata["sections"] = [{"title": "A", "start_char": 0, "end_char": mid},
                              {"title": "B", "start_char": mid, "end_char": len(d.text)}]
    r = HybridSummarizer(generator=g, strategy="hierarchical").summarize(d)
    assert r.metadata["n_sections"] == 2 and len(g.inputs) == 3


def test_requires_generator_and_validates_strategy():
    with pytest.raises(SummarizerError):
        HybridSummarizer(strategy="topic_based").summarize(Document.from_text("Some text here."))
    with pytest.raises(ValueError):
        HybridSummarizer(strategy="nope")
    assert all(f"hybrid:{s}" in available_methods() for s in STRATEGIES)
    assert isinstance(create("hybrid:multi_stage"), HybridSummarizer)
