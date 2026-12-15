import pytest

from textSummarizer.benchmarking.models import entail_index, make_embedder, make_nli
from textSummarizer.core.errors import ConfigurationError


def test_entail_index_variants_and_failure():
    assert entail_index({0: "contradiction", 1: "neutral", 2: "entailment"}) == 2
    assert entail_index({"0": "ENTAILMENT", "1": "not_entailment"}) == 0
    with pytest.raises(ConfigurationError):
        entail_index({0: "yes", 1: "no"})


def test_heavy_helpers_fail_clearly_without_ml_extras():
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ConfigurationError, match="textSummarizer\\[ml\\]"):
            make_nli("any/model")
    if importlib.util.find_spec("sentence_transformers") is None:
        with pytest.raises(ConfigurationError, match="textSummarizer\\[ml\\]"):
            make_embedder("any/model")
