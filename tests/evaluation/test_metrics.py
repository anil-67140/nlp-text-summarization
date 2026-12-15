from __future__ import annotations

import pytest

from textSummarizer.core.errors import ConfigurationError
from textSummarizer.evaluation.metrics import (
    ALL_METRICS,
    MetricReport,
    evaluate_summary,
    factual_consistency,
)

SRC = (
    "The city council met on Monday in Paris. It approved a budget of 5 million euros for new parks. "
    "Mayor Dupont said the plan would create 200 jobs. Critics argued the budget was too high. "
    "The vote was 7 to 3. Work on the parks starts in June."
)


def val(rep: MetricReport, name: str):
    v = rep.get(name)
    assert v is not None, name
    return v


def test_rouge_hand_computed():
    rep = evaluate_summary("the cat sat", reference="the cat sat down", metrics={"rouge1", "rouge2", "rougeL"})
    # unigram: P=3/3, R=3/4 -> F=2*1*.75/1.75 ; bigram: P=2/2, R=2/3 -> F=0.8 ; LCS=3 -> same as rouge1
    assert val(rep, "rouge1").value == pytest.approx(6 / 7)
    assert val(rep, "rouge2").value == pytest.approx(0.8)
    assert val(rep, "rougeL").value == pytest.approx(6 / 7)
    assert val(rep, "rouge1").kind == "reference"
    assert val(rep, "rouge1").detail == {"precision": pytest.approx(1.0), "recall": pytest.approx(0.75)}


def test_rougelsum_uses_newline_sentences_unlike_rougel():
    s = "Red fox runs. Blue bird flies."
    r = "Blue bird flies. Red fox runs."
    rep = evaluate_summary(s, reference=r, metrics={"rougeL", "rougeLsum"})
    assert val(rep, "rougeL").value == pytest.approx(0.5)  # flat LCS = 3 of 6 tokens
    assert val(rep, "rougeLsum").value == pytest.approx(1.0)  # sentence-level union LCS


def test_requested_subset_only():
    rep = evaluate_summary("x y z", reference="x y z", metrics={"rouge1"})
    assert [v.name for v in rep.values] == ["rouge1"]


def test_unknown_metric_rejected():
    with pytest.raises(ConfigurationError):
        evaluate_summary("a", metrics={"nope"})


def test_compression_ratio_and_length():
    rep = evaluate_summary("one two three four five", source=" ".join(["word"] * 20), metrics={"compression_ratio", "length_words"})
    assert val(rep, "compression_ratio").value == pytest.approx(0.25)
    assert val(rep, "length_words").value == 5
    assert val(rep, "compression_ratio").kind == "reference-free"


def test_redundancy_detects_duplicate_sentence():
    dup = evaluate_summary("The dog barked loudly. The dog barked loudly.", metrics={"redundancy"})
    assert val(dup, "redundancy").value == pytest.approx(1.0)
    assert val(dup, "distinct_1").value == pytest.approx(0.5)
    assert val(dup, "distinct_2").value < 1.0
    diff = evaluate_summary("The dog barked loudly. Rain fell yesterday.", metrics={"redundancy"})
    assert val(diff, "redundancy").value == pytest.approx(0.0)


def test_unsupported_content_proxy_flags_invented_number():
    ok = evaluate_summary("The council approved 5 million euros.", source=SRC, metrics={"unsupported_content_proxy"})
    bad = evaluate_summary("The council approved 9 million euros.", source=SRC, metrics={"unsupported_content_proxy"})
    assert val(ok, "unsupported_content_proxy").value == 0.0
    v = val(bad, "unsupported_content_proxy")
    assert v.value is not None and v.value > 0
    assert v.kind == "proxy" and "not factuality" in v.note.lower()
    assert v.detail and v.detail["n_unsupported"] >= 1


def test_unsupported_proxy_unavailable_without_checkable_items():
    v = val(evaluate_summary("it was fine", source=SRC, metrics={"unsupported_content_proxy"}), "unsupported_content_proxy")
    assert not v.available and v.value is None


def test_unavailable_paths_never_invent_scores():
    rep = evaluate_summary("The council approved a budget.")
    for name in ("rouge1", "bleu", "bertscore", "meteor", "semantic_similarity", "compression_ratio",
                 "coverage", "unsupported_content_proxy", "factual_consistency", "fluency"):
        v = val(rep, name)
        assert v.value is None and not v.available and v.note, name
    with_src = evaluate_summary("The council approved a budget.", source=SRC, metrics={"factual_consistency"})
    fc = val(with_src, "factual_consistency")
    assert fc.value is None and not fc.available and "needs an NLI model; run in Colab" in fc.note
    with_ref = evaluate_summary("The council approved a budget.", reference="A budget was approved.",
                                metrics={"bertscore"})
    assert "needs bert-score" in val(with_ref, "bertscore").note
    assert val(with_ref, "bertscore").kind == "model-based" and val(with_ref, "bertscore").value is None
    assert val(rep, "length_words").available


def test_meteor_unavailable_without_corpus_cleanly():
    v = val(evaluate_summary("a cat sat", reference="a cat sat", metrics={"meteor"}), "meteor")
    if not v.available:  # no wordnet offline
        assert v.value is None and "wordnet" in v.note or "nltk" in v.note


def test_bleu_note_mentions_poor_fit():
    v = val(evaluate_summary("the cat sat on the mat", reference="the cat sat on a mat", metrics={"bleu"}), "bleu")
    assert v.available and "poor fit" in v.note


def test_bertscore_injected_fake():
    def fake(s: str, r: str) -> dict[str, float]:
        return {"precision": 0.9, "recall": 0.8, "f1": 0.85}

    fake.model_name = "fake-model"  # type: ignore[attr-defined]
    rep = evaluate_summary("a b", reference="a c", metrics={"bertscore"}, bertscore_fn=fake)
    assert val(rep, "bertscore").value == 0.85
    assert "fake-model" in val(rep, "bertscore").note
    assert val(rep, "bertscore").kind == "model-based"


def test_semantic_similarity_embedder_vs_proxy():
    emb = lambda texts: [[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts]  # noqa: E731
    v = val(evaluate_summary("a cat", reference="the cat", metrics={"semantic_similarity"}, embedder=emb), "semantic_similarity")
    assert v.value == pytest.approx(1.0) and v.kind == "model-based"
    p = val(evaluate_summary("a cat", reference="the cat", metrics={"semantic_similarity"}), "semantic_similarity")
    assert p.kind == "proxy" and "PROXY" in p.note


def test_factual_consistency_windows_and_aggregation():
    calls: list[tuple[str, str]] = []

    def nli(premise: str, hyp: str) -> float:
        calls.append((premise, hyp))
        return 1.0 if "5 million" in premise and "5 million" in hyp else 0.1

    summ = "The council approved 5 million euros. The mayor resigned."
    vals = factual_consistency(summ, SRC, nli, max_premise_words=20)
    mean, mn = vals
    assert mean.kind == "model-based" and mean.available
    assert mean.detail["per_sentence"] == [1.0, 0.1]
    assert mean.value == pytest.approx(0.55) and mn.value == pytest.approx(0.1)
    assert mean.detail["n_windows"] > 1  # long source is windowed
    assert all(len(p.split()) <= 20 for p, _ in calls)


def test_factual_consistency_unavailable_without_nli():
    vals = factual_consistency("A.", SRC, None)
    assert all(not v.available and v.value is None for v in vals)


def test_fluency_injected_and_failure_isolation():
    rep = evaluate_summary("hello there world", metrics={"fluency"}, perplexity_fn=lambda s: 12.5)
    assert val(rep, "fluency").value == 12.5

    def boom(s: str) -> float:
        raise RuntimeError("secret text should not leak")

    rep = evaluate_summary("The council approved 5 million euros.", reference="x y", source=SRC, nli=lambda p, h: 1 / 0,
                           perplexity_fn=boom)
    assert not val(rep, "fluency").available and "RuntimeError" in val(rep, "fluency").note
    assert "secret" not in val(rep, "fluency").note
    assert not val(rep, "factual_consistency").available
    assert val(rep, "length_words").available  # others unaffected
    assert val(rep, "rouge1").available


def test_readability_english_guard():
    en = val(evaluate_summary("The council said that it was going to build the park in the city this year.",
                              metrics={"readability"}), "readability")
    assert en.available
    de = val(evaluate_summary("Der Stadtrat hat gestern einen neuen Haushalt für die Parks beschlossen.",
                              metrics={"readability"}), "readability")
    assert not de.available and "English" in de.note


def test_coverage_and_coherence_are_proxies():
    rep = evaluate_summary("The Paris council approved a 5 million euro budget for new parks. Mayor Dupont promised jobs.",
                           source=SRC, metrics={"coverage", "coherence_proxy"})
    assert val(rep, "coverage").kind == "proxy" and 0 <= val(rep, "coverage").value <= 1
    assert val(rep, "coherence_proxy").kind == "proxy"


def test_report_dicts_and_all_names_known():
    rep = evaluate_summary("The council approved a budget.", reference="The council approved it.", source=SRC)
    flat = rep.to_flat_dict()
    assert "rouge1" in flat and isinstance(rep.to_dict()["metrics"], list)
    assert set(ALL_METRICS) <= set(flat) | {"rouge"}
