"""Topic modelling over a small list of texts with scikit-learn (NMF on TF-IDF, or LDA on counts)."""
from __future__ import annotations

from dataclasses import dataclass, field

from textSummarizer.core.errors import SummarizerError


@dataclass
class Topic:
    topic_id: int
    terms: list[str]
    weights: list[float]
    doc_indices: list[int] = field(default_factory=list)  # texts whose dominant topic this is


def topic_model(texts: list[str], n_topics: int = 5, method: str = "nmf", top_terms: int = 8) -> list[Topic]:
    """Topics are unlabelled term lists. ``n_topics`` is capped by the number of usable texts/terms."""
    if method not in ("nmf", "lda"):
        raise SummarizerError(f"Unknown topic method {method!r}; use 'nmf' or 'lda'.")
    docs = [t for t in texts if t and t.strip()]
    idx = [i for i, t in enumerate(texts) if t and t.strip()]
    if len(docs) < 2:
        return []
    from sklearn.decomposition import NMF, LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    word_re = r"(?u)\b[^\W\d_]{3,}\b"
    vec_cls = TfidfVectorizer if method == "nmf" else CountVectorizer
    vec = vec_cls(stop_words="english", token_pattern=word_re)
    try:
        x = vec.fit_transform(docs)
    except ValueError:  # empty vocabulary
        return []
    k = max(1, min(n_topics, len(docs), x.shape[1]))
    model = (NMF(n_components=k, init="nndsvda", random_state=0, max_iter=400) if method == "nmf"
             else LatentDirichletAllocation(n_components=k, random_state=0, max_iter=20))
    w = model.fit_transform(x)
    vocab = vec.get_feature_names_out()
    topics = []
    for t, comp in enumerate(model.components_):
        top = comp.argsort()[::-1][:top_terms]
        topics.append(Topic(t, [str(vocab[i]) for i in top], [float(comp[i]) for i in top]))
    for row, orig in zip(w, idx, strict=True):
        if row.sum() > 0:
            topics[int(row.argmax())].doc_indices.append(orig)
    return topics
