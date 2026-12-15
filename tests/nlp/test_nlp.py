from __future__ import annotations

import numpy as np
import pytest

from textSummarizer.core.errors import SummarizerError
from textSummarizer.core.types import Document
from textSummarizer.nlp import (
    analyze_sentiment,
    categorize,
    detect_language,
    document_insights,
    extract_entities,
    extract_keyphrases,
    extract_keywords,
    generate_questions,
    pairwise_similarity,
    readability_scores,
    semantic_similarity,
    topic_model,
)
from textSummarizer.nlp import insights as insights_mod

EN = (
    "Machine learning models learn patterns from data. Neural networks are a family of machine learning "
    "models inspired by the brain. Training neural networks requires large amounts of data and compute. "
    "Researchers evaluate the models on held-out data to measure how well they generalise. "
    "The results show significant gains from larger training data."
)


def test_keywords_and_keyphrases():
    kws = extract_keywords(EN, top_k=5)
    assert 0 < len(kws) <= 5
    assert kws == sorted(kws, key=lambda k: (-k.score, k.term))
    assert "the" not in {k.term for k in kws}
    phrases = extract_keyphrases(EN, top_k=5)
    assert phrases and all(p.method == "rake" for p in phrases)
    assert extract_keywords("") == [] and extract_keyphrases("   ") == []


def test_entities_heuristic_labels_and_offsets():
    text = ("Contact jane.doe@example.com or visit https://example.org/page on 12 March 2024 at 10:30 AM. "
            "The fee is $1,200.50, up 15% from last year, across 42 sites. Alice Johnson met Acme Corporation.")
    ents = extract_entities(text)
    by = {(e.label, e.text) for e in ents}
    assert ("EMAIL", "jane.doe@example.com") in by
    assert ("URL", "https://example.org/page") in by
    assert ("DATE", "12 March 2024") in by
    assert any(e.label == "TIME" for e in ents)
    assert ("MONEY", "$1,200.50") in by
    assert ("PERCENT", "15%") in by
    assert ("NUMBER", "42") in by
    assert any(e.text == "Alice Johnson" for e in ents)
    for e in ents:
        assert text[e.start:e.end] == e.text
    if not any(e.source == "spacy" for e in ents):
        assert all(e.source == "heuristic" for e in ents)
    assert extract_entities("") == []


def test_sentiment_baseline_is_labelled_and_handles_negation():
    pos = analyze_sentiment("The results were great and the team made excellent progress.")
    neg = analyze_sentiment("This was a terrible failure with serious problems.")
    neu = analyze_sentiment("The meeting is on Tuesday.")
    assert (pos.label, neg.label, neu.label) == ("positive", "negative", "neutral")
    assert "approximate" in pos.note and "English-only" in pos.note
    assert analyze_sentiment("This is not good at all").label == "negative"


def test_sentiment_classifier_hook_and_failure_fallback():
    r = analyze_sentiment("x", classifier=lambda t: ("positive", 5.0))
    assert (r.method, r.score) == ("classifier", 1.0)

    def boom(t: str) -> tuple[str, float]:
        raise RuntimeError("secret document text")

    r2 = analyze_sentiment("great", classifier=boom)
    assert r2.method == "lexicon-baseline" and "secret" not in r2.note


def test_language_detection():
    en = detect_language(EN)
    assert en.code == "en" and en.reliable
    assert not detect_language("Hi").reliable
    assert detect_language("").code == "unknown"
    assert detect_language(EN) == en  # deterministic


def test_readability_english_guard():
    assert readability_scores(EN)["applicable"] is True
    es = ("El gobierno anunció nuevas medidas económicas para reducir la inflación durante el próximo año, "
          "según informaron fuentes oficiales en una conferencia de prensa celebrada ayer por la tarde.")
    assert readability_scores(es)["applicable"] is False
    assert readability_scores("Too short.", language="en")["applicable"] is False


@pytest.mark.parametrize("method", ["nmf", "lda"])
def test_topic_model(method):
    texts = [
        "stock market investors shares trading profit earnings",
        "market shares investors earnings quarterly profit trading",
        "football match goal team players coach season league",
        "team players season league coach football goal match",
    ]
    topics = topic_model(texts, n_topics=2, method=method)
    assert len(topics) == 2 and all(t.terms for t in topics)
    assert sorted(i for t in topics for i in t.doc_indices) == [0, 1, 2, 3]
    assert topic_model(["only one"], 3, method) == []
    with pytest.raises(SummarizerError):
        topic_model(texts, method="bogus")


def test_categorize_rules_and_hook():
    legal = categorize("The plaintiff and the defendant agreed pursuant to this agreement; the court has jurisdiction.")
    assert legal.label == "legal" and legal.method == "keyword-rules" and legal.matched["legal"]
    assert categorize("Nice weather today.").label == "other"
    dialogue = categorize("Alice: Hi there\nBob: Hello\nAlice: How are you?\nBob: Fine")
    assert dialogue.label == "dialogue"
    assert categorize("x", zero_shot=lambda t, labels: ("business", 0.9)).label == "business"
    assert categorize("Nice weather.", zero_shot=lambda t, labels: ("bogus", 1.0)).label == "other"


def test_similarity_fallback_and_embedder(caplog):
    s = semantic_similarity("cats chase mice", "cats chase mice")
    assert s == pytest.approx(1.0)
    assert semantic_similarity("cats chase mice", "stock market crash") < 0.2
    m = pairwise_similarity(["cats chase mice", "cats chase birds", "stock market crash"])
    assert m.shape == (3, 3) and m[0, 1] > m[0, 2]

    def emb(texts):
        return np.array([[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts])

    assert semantic_similarity("cat one", "cat two", emb) == pytest.approx(1.0)
    assert semantic_similarity("cat", "dog", emb) == pytest.approx(0.0)
    assert pairwise_similarity([]).shape == (0, 0)


def test_similarity_fallback_warning_logged(caplog):
    from textSummarizer.nlp.similarity import FALLBACK_WARNING, embed_or_tfidf

    _, warns = embed_or_tfidf(["a b", "c d"], None)
    assert warns == [FALLBACK_WARNING] == ["embedding fallback: TF-IDF vectors"]
    _, warns = embed_or_tfidf(["a b", "c d"], lambda t: (_ for _ in ()).throw(ValueError("x")))
    assert warns[-1] == FALLBACK_WARNING and "embedder failed" in warns[0]


def test_questions_rule_based_and_hook():
    qs = generate_questions(EN + " Backpropagation is a method for computing gradients in neural networks.", n=4)
    assert 0 < len(qs) <= 4
    assert all(q.method == "rule-based" and "heuristic" in q.note and q.question.endswith("?") for q in qs)
    assert any(q.question == "What is Backpropagation?" for q in qs)
    g = generate_questions("whatever", 2, generator=lambda t, n: ["Q1?", "Q2?", "Q3?"])
    assert [q.question for q in g] == ["Q1?", "Q2?"] and g[0].method == "generator"
    assert generate_questions("", 3) == []
    fallback = generate_questions(EN, 2, generator=lambda t, n: 1 / 0)
    assert fallback and fallback[0].method == "rule-based"


def test_insights_isolates_failures(monkeypatch):
    doc = Document.from_text(EN)
    res = document_insights(doc)
    assert set(res) == set(insights_mod.FEATURES)
    assert res["language"]["code"] == "en" and isinstance(res["keywords"], list)

    def boom(t: str):
        raise ValueError("document text must not leak")

    monkeypatch.setitem(insights_mod.FEATURES, "keywords", boom)
    res = document_insights(doc, features=["keywords", "language", "nope"])
    assert res["keywords"] == {"error": "ValueError"}
    assert res["language"]["code"] == "en"
    assert "error" in res["nope"]
