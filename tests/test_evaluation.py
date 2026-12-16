import pytest

from dialogue_summarizer.evaluation import (
    bootstrap_ci,
    intervals_overlap,
    rouge_per_example,
    score_system,
)

pytest.importorskip("rouge_score")


def test_bootstrap_constant_values_have_zero_width():
    ci = bootstrap_ci([5.0] * 20)
    assert ci.mean == ci.low == ci.high == 5.0


def test_bootstrap_is_deterministic_and_ordered():
    vals = list(range(50))
    a, b = bootstrap_ci(vals, seed=1), bootstrap_ci(vals, seed=1)
    assert a == b
    assert a.low <= a.mean <= a.high


def test_bootstrap_empty_raises():
    with pytest.raises(ValueError, match="zero values"):
        bootstrap_ci([])


def test_rouge_identical_is_100_and_disjoint_is_0():
    per = rouge_per_example(["the cat sat"], ["the cat sat"])
    assert per["rouge1"][0] == pytest.approx(100.0)
    assert rouge_per_example(["alpha beta"], ["gamma delta"])["rouge1"][0] == 0.0


def test_rouge_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        rouge_per_example(["a"], ["a", "b"])


def test_score_system_and_overlap():
    good = score_system(["the cat sat on the mat"] * 10, ["the cat sat on the mat"] * 10)
    bad = score_system(["zzz"] * 10, ["the cat sat on the mat"] * 10)
    assert good["rougeL"].mean > bad["rougeL"].mean
    assert not intervals_overlap(good["rougeL"], bad["rougeL"])
    assert intervals_overlap(good["rougeL"], good["rougeL"])
