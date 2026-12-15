import pytest
from tests.helpers import make_text

from textSummarizer.core.errors import ConfigurationError, ContextOverflowError
from textSummarizer.core.types import Document, SummaryOptions
from textSummarizer.summarization.abstractive import MODEL_SPECS, HFSeq2SeqSummarizer, get_spec
from textSummarizer.summarization.abstractive.backend import ModelCache
from textSummarizer.summarization.base import available_methods, create


class FakeBackend:
    def __init__(self):
        self.generated: list[list[str]] = []

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, texts, *, min_new_tokens, max_new_tokens, num_beams=4, **kw):
        self.generated.append(list(texts))
        self.bounds = (min_new_tokens, max_new_tokens)
        return [" ".join(t.split()[:5]) for t in texts]


def test_single_pass_and_bounds_mapping():
    b = FakeBackend()
    s = HFSeq2SeqSummarizer("t5-base", backend=b, max_input_tokens=200)
    r = s.summarize(Document.from_text("alpha beta gamma delta epsilon zeta eta"), SummaryOptions(max_words=50))
    assert r.metadata["path"] == "single-pass" and b.generated[0][0].startswith("summarize: ")
    assert b.bounds[1] > b.bounds[0] > 0 and r.category == "abstractive" and r.usage.calls == 1


def test_long_input_uses_chunks_and_covers_everything():
    b = FakeBackend()
    s = HFSeq2SeqSummarizer("distilbart-cnn-12-6", backend=b, max_input_tokens=80)
    r = s.summarize(Document.from_text(make_text(60)), SummaryOptions(max_words=20))
    assert r.metadata["path"] == "long:map_reduce" and any("exceeds the model window" in w for w in r.warnings)
    seen = " ".join(t for batch in b.generated for t in batch)
    assert all(f"Sentence{i} " in seen for i in range(60)) and r.usage.chunks > 1


def test_on_overflow_error_raises():
    s = HFSeq2SeqSummarizer("bart-large-cnn", backend=FakeBackend(), max_input_tokens=50, on_overflow="error")
    with pytest.raises(ContextOverflowError):
        s.summarize(Document.from_text(make_text(30)))


def test_t5_prefix_applied_in_long_path():
    b = FakeBackend()
    HFSeq2SeqSummarizer("t5-base", backend=b, max_input_tokens=80).summarize(Document.from_text(make_text(60)),
                                                                              SummaryOptions(max_words=20))
    assert all(t.startswith("summarize: ") for batch in b.generated for t in batch)


def test_registry_specs_and_no_loading_at_import():
    for key in MODEL_SPECS:
        assert f"abstractive:{key}" in available_methods()
    s = create("abstractive:flan-t5-base")
    assert s._backend is None  # lazy: nothing loaded until used
    assert get_spec("local:artifacts/my-model").hf_id == "artifacts/my-model"
    with pytest.raises(ConfigurationError):
        get_spec("nope")
    assert all(sp.license == "UNVERIFIED" for sp in MODEL_SPECS.values())  # licences live in configs/licenses.yaml


def test_missing_torch_gives_clear_error():
    s = HFSeq2SeqSummarizer("distilbart-cnn-12-6")
    with pytest.raises(ConfigurationError, match="textSummarizer\\[ml\\]"):
        s.summarize(Document.from_text("some text to summarise here"))


def test_model_cache_counts():
    c, loads = ModelCache(max_items=2), []
    for k in ("a", "a", "b", "a", "c", "a"):
        c.get_or_load(k, lambda k=k: loads.append(k) or k)
    info = c.cache_info()
    assert info["hits"] >= 2 and info["misses"] == len(loads)
