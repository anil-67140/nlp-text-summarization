"""Summary evaluation metrics with explicit provenance.

Every value carries a ``kind`` so automatic reference metrics, reference-free metrics, proxies,
model-based metrics and LLM judgements can never be confused (LLM-as-judge lives in
``llm_judge.py`` and is never ground truth; human ratings live in ``human_eval.py``).

Nothing here invents a score: when a metric cannot be computed (missing reference, missing model,
missing corpus) the value is ``None`` with ``available=False`` and a note saying why.
Heavy-model metrics take injectable callables so they are unit-tested with fakes and run for real
in Colab.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from textSummarizer.core.errors import ConfigurationError
from textSummarizer.evaluation import _text as T
from textSummarizer.utils.logging import get_logger
from textSummarizer.utils.tokens import heuristic_token_count

log = get_logger("evaluation.metrics")

Kind = Literal["reference", "reference-free", "proxy", "model-based", "llm_judge"]

ROUGE_USE_STEMMER = True
NLI_MAX_PREMISE_WORDS = 350  # ~450-500 tokens: fits a 512-token NLI model with the hypothesis

NLIFn = Callable[[str, str], float]  # (premise, hypothesis) -> P(entailment)
Embedder = Callable[[list[str]], Sequence[Sequence[float]]]
# (summary, reference) -> {"precision","recall","f1"}; may carry attributes model_name / rescale_with_baseline
BertScoreFn = Callable[[str, str], dict[str, float]]
PerplexityFn = Callable[[str], float]


@dataclass
class MetricValue:
    name: str
    value: float | None
    kind: Kind
    available: bool
    note: str = ""
    detail: dict[str, Any] | None = None  # numeric breakdowns only, never source text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MetricReport:
    values: list[MetricValue] = field(default_factory=list)

    def get(self, name: str) -> MetricValue | None:
        return next((v for v in self.values if v.name == name), None)

    def to_flat_dict(self) -> dict[str, float | None]:
        """name -> value (None where unavailable)."""
        return {v.name: v.value for v in self.values}

    def to_dict(self) -> dict[str, Any]:
        return {"metrics": [v.to_dict() for v in self.values]}


def _na(name: str, kind: Kind, note: str) -> MetricValue:
    return MetricValue(name, None, kind, False, note)


def _ok(
    name: str, value: float, kind: Kind, note: str = "", detail: dict[str, Any] | None = None
) -> MetricValue:
    return MetricValue(name, float(value), kind, True, note, detail)


# --------------------------------------------------------------------------- reference-based
ROUGE_NAMES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


def _newline_sentences(text: str) -> str:
    return "\n".join(T.split_sentences(text))


def rouge_metrics(summary: str, reference: str) -> list[MetricValue]:
    """ROUGE F-measures via ``rouge_score``. rougeLsum expects one sentence per line, so both texts are
    re-split into sentences joined by newlines (otherwise it degenerates to rougeL)."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return [_na(n, "reference", "rouge-score is not installed") for n in ROUGE_NAMES]
    scorer = rouge_scorer.RougeScorer(list(ROUGE_NAMES), use_stemmer=ROUGE_USE_STEMMER)
    scores = scorer.score(_newline_sentences(reference), _newline_sentences(summary))
    note = (
        f"F-measure; use_stemmer={ROUGE_USE_STEMMER} (Porter, English); tokenizer lowercases and drops "
        "non-alphanumerics; rougeLsum uses newline-separated sentences. Lexical overlap, not quality."
    )
    out = []
    for n in ROUGE_NAMES:
        s = scores[n]
        out.append(_ok(n, s.fmeasure, "reference", note, {"precision": s.precision, "recall": s.recall}))
    return out


def bleu_metric(summary: str, reference: str) -> MetricValue:
    try:
        import sacrebleu
    except ImportError:
        return _na("bleu", "reference", "sacrebleu is not installed")
    res = sacrebleu.sentence_bleu(summary, [reference])
    return _ok(
        "bleu",
        res.score,
        "reference",
        "sacreBLEU sentence-level, 0-100. BLEU is precision-oriented and a poor fit for summarization "
        "(ignores recall/compression); reported for completeness only.",
    )


def make_bertscore_fn(
    model_type: str = "roberta-large",
    lang: str = "en",
    rescale_with_baseline: bool = False,
    device: str | None = None,
) -> BertScoreFn | None:
    """Lazy real BERTScore (needs ``bert-score``, torch and a model download); None if not installed."""
    try:
        import bert_score  # type: ignore[import-not-found]
    except ImportError:
        return None
    scorer = bert_score.BERTScorer(
        model_type=model_type, lang=lang, rescale_with_baseline=rescale_with_baseline, device=device
    )

    def fn(summary: str, reference: str) -> dict[str, float]:
        p, r, f = scorer.score([summary], [reference])
        return {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f[0])}

    fn.model_name = model_type  # type: ignore[attr-defined]
    fn.rescale_with_baseline = rescale_with_baseline  # type: ignore[attr-defined]
    return fn


def bertscore_metrics(summary: str, reference: str, bertscore_fn: BertScoreFn | None) -> list[MetricValue]:
    names = ("bertscore", "bertscore_precision", "bertscore_recall")
    fn = bertscore_fn or make_bertscore_fn()
    if fn is None:
        return [_na(n, "model-based", "needs bert-score and a model; run in Colab") for n in names]
    res = fn(summary, reference)
    model = getattr(fn, "model_name", "unknown")
    rescale = getattr(fn, "rescale_with_baseline", "unknown")
    note = f"model={model}; rescale_with_baseline={rescale}; bertscore = F1"
    return [
        _ok("bertscore", res["f1"], "model-based", note),
        _ok("bertscore_precision", res["precision"], "model-based", note),
        _ok("bertscore_recall", res["recall"], "model-based", note),
    ]


def meteor_metric(summary: str, reference: str) -> MetricValue:
    try:
        import nltk
        from nltk.translate import meteor_score

        nltk.data.find("corpora/wordnet")
    except ImportError:
        return _na("meteor", "reference", "nltk is not installed")
    except LookupError:
        return _na(
            "meteor", "reference", "NLTK wordnet corpus not available (offline); download it to enable METEOR"
        )
    score = meteor_score.meteor_score([T.lower_words(reference)], T.lower_words(summary))
    return _ok("meteor", score, "reference", "NLTK METEOR with wordnet synonyms; English only.")


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def semantic_similarity_metric(summary: str, reference: str, embedder: Embedder | None) -> MetricValue:
    if embedder is not None:
        va, vb = embedder([summary, reference])
        return _ok(
            "semantic_similarity", _cosine(va, vb), "model-based", "cosine of injected sentence embeddings"
        )
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        m = TfidfVectorizer(sublinear_tf=True).fit_transform([summary, reference])
    except ValueError:  # empty vocabulary
        return _na("semantic_similarity", "proxy", "no vocabulary to compare")
    sim = float((m[0].multiply(m[1])).sum())
    return _ok(
        "semantic_similarity",
        sim,
        "proxy",
        "TF-IDF cosine fitted on the (summary, reference) pair: a lexical PROXY for semantic similarity, "
        "not an embedding model.",
    )


# --------------------------------------------------------------------------- reference-free
def length_metric(summary: str) -> MetricValue:
    return _ok("length_words", len(T.words(summary)), "reference-free", "word count of the summary")


def compression_metrics(summary: str, source: str) -> list[MetricValue]:
    sw, tw = len(T.words(source)), len(T.words(summary))
    if sw == 0:
        return [_na("compression_ratio", "reference-free", "empty source")]
    st, tt = heuristic_token_count(source), heuristic_token_count(summary)
    return [
        _ok("compression_ratio", tw / sw, "reference-free", "summary words / source words (lower = shorter)"),
        _ok(
            "compression_ratio_tokens",
            tt / st if st else 0.0,
            "reference-free",
            "heuristic token estimate (utils.tokens), not a model tokenizer",
        ),
    ]


def redundancy_metrics(summary: str) -> list[MetricValue]:
    toks = T.lower_words(summary)
    if not toks:
        return [_na(n, "reference-free", "empty summary") for n in ("distinct_1", "distinct_2", "redundancy")]
    d1 = len(set(toks)) / len(toks)
    bigrams = list(zip(toks, toks[1:], strict=False))
    d2 = len(set(bigrams)) / len(bigrams) if bigrams else 1.0
    sents = T.split_sentences(summary)
    vecs = [Counter(T.lower_words(s)) for s in sents]
    sims = [T.bow_cosine(vecs[i], vecs[j]) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    out = [
        _ok("distinct_1", d1, "reference-free", "unique unigrams / unigrams (higher = less repetition)"),
        _ok("distinct_2", d2, "reference-free", "unique bigrams / bigrams (higher = less repetition)"),
    ]
    if sims:
        out.append(
            _ok(
                "redundancy",
                max(sims),
                "reference-free",
                "max pairwise bag-of-words cosine between summary sentences (1.0 = duplicate sentence)",
            )
        )
    else:
        out.append(_ok("redundancy", 0.0, "reference-free", "single sentence: no pairs to compare"))
    return out


_EN_HINT_MIN_SHARE = 0.25  # English prose is ~40-50% stopwords; non-English text scores near 0


def readability_metric(summary: str) -> MetricValue:
    toks = T.lower_words(summary)
    if len(toks) < 5:
        return _na("readability", "reference-free", "too short for a readability formula")
    if sum(t in T.STOPWORDS for t in toks) / len(toks) < _EN_HINT_MIN_SHARE:
        return _na(
            "readability", "reference-free", "text does not look English; Flesch formulas are English-only"
        )
    from textSummarizer.utils.readability import readability_scores

    sc = readability_scores(summary)
    fre, grade = sc["flesch_reading_ease"], sc["flesch_kincaid_grade"]
    return _ok(
        "readability",
        fre,
        "reference-free",
        f"Flesch reading ease (higher = easier); Flesch-Kincaid grade {grade:.1f}; English only; native approximate syllable counts",
        {"flesch_kincaid_grade": float(grade)},
    )


_MONTHS = (
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec"
).split()
_ACRONYM = re.compile(r"\b[A-Z]{2,}\b")
_CAP = re.compile(r"\b[A-Z][a-z]+\b")


def _entities(text: str) -> list[str]:
    """Capitalised words not at sentence start, plus acronyms (lower-cased)."""
    out: list[str] = []
    for s in T.split_sentences(text):
        out.extend(a.lower() for a in _ACRONYM.findall(s))
        caps = [(m.start(), m.group()) for m in _CAP.finditer(s)]
        first = re.search(r"[A-Za-z0-9]", s)
        start = first.start() if first else 0
        out.extend(c.lower() for pos, c in caps if pos > start)
    return out


def _numbers(text: str) -> list[str]:
    return [T.norm_number(m) for m in T.NUMBER.findall(text)]


def _dates(text: str) -> list[str]:
    return [w.lower() for w in T.words(text) if w.lower() in _MONTHS]


def _specifics(text: str) -> list[str]:
    return _numbers(text) + _dates(text) + _entities(text)


def coverage_metrics(summary: str, source: str) -> list[MetricValue]:
    """PROXY for content coverage. Construction:
    (1) terms: source content words ranked by frequency (K = min(20, max(5, 5% of unique words))), plus
        capitalised entities, numbers and month names that occur >= 2 times (top 10/5/5); share found
        in the summary (light plural normalisation).
    (2) sentences: the top max(1, min(5, round(15% of sentences))) source sentences by mean term frequency of
        their content words; a sentence counts as covered if some summary sentence has content-word
        cosine >= 0.35 with it.
    ``coverage`` is the unweighted mean of (1) and (2)."""
    src_tokens = T.content_tokens(source)
    if len(src_tokens) < 10:
        return [_na("coverage", "proxy", "source too short for a coverage estimate")]
    tf = Counter(src_tokens)
    k = min(20, max(5, len(tf) // 20))
    terms = {t for t, _ in sorted(tf.items(), key=lambda kv: (-kv[1], kv[0]))[:k]}
    for items, top in ((_entities(source), 10), (_numbers(source) + _dates(source), 5)):
        c = Counter(items)
        terms |= {t for t, n in c.most_common(top) if n >= 2}
    sum_tokens = (
        set(T.content_tokens(summary)) | {T.norm_token(w) for w in T.words(summary)} | set(_numbers(summary))
    )
    sum_spec = set(_specifics(summary))
    found = sum(1 for t in terms if t in sum_tokens or t in sum_spec)
    term_cov = found / len(terms)

    s_sents = T.split_sentences(source)
    scored = []
    for i, s in enumerate(s_sents):
        toks = T.content_tokens(s)
        if toks:
            scored.append((sum(tf[t] for t in toks) / len(toks), i))
    n_top = max(1, min(5, round(0.15 * len(s_sents))))
    top = [i for _, i in sorted(scored, key=lambda x: (-x[0], x[1]))[:n_top]]
    sum_vecs = [Counter(T.content_tokens(s)) for s in T.split_sentences(summary)]
    covered = sum(
        1
        for i in top
        if any(T.bow_cosine(Counter(T.content_tokens(s_sents[i])), v) >= 0.35 for v in sum_vecs)
    )
    sent_cov = covered / len(top) if top else 0.0
    note = (
        f"PROXY: mean of salient-term share ({found}/{len(terms)}) and top-sentence share "
        f"({covered}/{len(top)}); see coverage_metrics docstring. Not a human judgement of completeness."
    )
    return [
        _ok("coverage", (term_cov + sent_cov) / 2, "proxy", note),
        _ok("coverage_terms", term_cov, "proxy", f"{found}/{len(terms)} salient source terms present"),
        _ok(
            "coverage_sentences",
            sent_cov,
            "proxy",
            f"{covered}/{len(top)} top source sentences have a counterpart",
        ),
    ]


def coherence_proxy_metric(summary: str, embedder: Embedder | None = None) -> MetricValue:
    sents = T.split_sentences(summary)
    if len(sents) < 2:
        return _na("coherence_proxy", "proxy", "needs at least 2 sentences")
    if embedder is not None:
        vecs = embedder(sents)
        sims = [_cosine(vecs[i], vecs[i + 1]) for i in range(len(sents) - 1)]
        how = "embedding cosine"
    else:
        bows = [Counter(T.content_tokens(s)) for s in sents]
        sims = [T.bow_cosine(bows[i], bows[i + 1]) for i in range(len(sents) - 1)]
        how = "content-word bag-of-words cosine"
    return _ok(
        "coherence_proxy",
        sum(sims) / len(sims),
        "proxy",
        f"PROXY: mean adjacent-sentence {how}. Topical continuity only, not discourse coherence.",
    )


def unsupported_content_proxy(summary: str, source: str) -> MetricValue:
    """Share of checkable summary items (numbers, month names, capitalised non-initial words, acronyms)
    that never appear in the source. A cheap PROXY for invented specifics; it is NOT a factuality metric
    (paraphrase, abstraction and correct world knowledge also trigger it; subtle errors do not)."""
    items = set(_specifics(summary))
    if not items:
        return _na(
            "unsupported_content_proxy", "proxy", "summary has no numbers, dates or named items to check"
        )
    src_items = (
        set(_specifics(source))
        | {w.lower() for w in T.words(source)}
        | {T.norm_number(n) for n in T.NUMBER.findall(source)}
    )
    missing = sorted(i for i in items if i not in src_items)
    return _ok(
        "unsupported_content_proxy",
        len(missing) / len(items),
        "proxy",
        f"PROXY, not factuality: {len(missing)}/{len(items)} numbers/dates/names in the summary "
        "not found in the source (lower is better).",
        {"n_items": len(items), "n_unsupported": len(missing)},
    )


# --------------------------------------------------------------------------- model-based (injectable)
def _windows(sentences: list[str], max_words: int) -> list[str]:
    """Greedy windows of consecutive source sentences, each <= max_words (long sentences stand alone)."""
    wins: list[str] = []
    cur: list[str] = []
    n = 0
    for s in sentences:
        w = len(s.split())
        if cur and n + w > max_words:
            wins.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        wins.append(" ".join(cur))
    return wins


def factual_consistency(
    summary: str, source: str, nli: NLIFn | None, max_premise_words: int = NLI_MAX_PREMISE_WORDS
) -> list[MetricValue]:
    """SummaC-style: each summary sentence is the hypothesis; the premise is every window of source sentences;
    a sentence's score is its max entailment over windows. Reports mean and min over summary sentences."""
    names = ("factual_consistency", "factual_consistency_min")
    if nli is None:
        return [_na(n, "model-based", "needs an NLI model; run in Colab") for n in names]
    hyps, wins = T.split_sentences(summary), _windows(T.split_sentences(source), max_premise_words)
    if not hyps or not wins:
        return [_na(n, "model-based", "empty summary or source") for n in names]
    per = [max(float(nli(w, h)) for w in wins) for h in hyps]
    detail = {"per_sentence": per, "n_windows": len(wins), "max_premise_words": max_premise_words}
    note = (
        "SummaC-style sentence-level NLI entailment (max over source windows); model-based, not ground truth"
    )
    return [
        _ok("factual_consistency", sum(per) / len(per), "model-based", note, detail),
        _ok(
            "factual_consistency_min",
            min(per),
            "model-based",
            "minimum sentence entailment (weakest link)",
            detail,
        ),
    ]


def fluency_metric(summary: str, perplexity_fn: PerplexityFn | None) -> MetricValue:
    if perplexity_fn is None:
        return _na("fluency", "model-based", "needs a language model for perplexity; run in Colab")
    return _ok(
        "fluency",
        float(perplexity_fn(summary)),
        "model-based",
        "language-model perplexity of the summary (lower = more fluent); depends on the LM used",
    )


# --------------------------------------------------------------------------- orchestrator
REFERENCE_METRICS = (*ROUGE_NAMES, "bleu", "bertscore", "meteor", "semantic_similarity")
SOURCE_METRICS = ("compression_ratio", "coverage", "unsupported_content_proxy", "factual_consistency")
FREE_METRICS = ("length_words", "redundancy", "readability", "coherence_proxy", "fluency")
ALL_METRICS = (*REFERENCE_METRICS, *SOURCE_METRICS, *FREE_METRICS)


def _group(name: str) -> list[str]:
    return {
        "rouge": list(ROUGE_NAMES),
        "compression_ratio": ["compression_ratio", "compression_ratio_tokens"],
        "redundancy": ["distinct_1", "distinct_2", "redundancy"],
        "coverage": ["coverage", "coverage_terms", "coverage_sentences"],
        "bertscore": ["bertscore", "bertscore_precision", "bertscore_recall"],
        "factual_consistency": ["factual_consistency", "factual_consistency_min"],
    }.get(name, [name])


def evaluate_summary(
    summary: str,
    *,
    reference: str | None = None,
    source: str | None = None,
    metrics: set[str] | None = None,
    embedder: Embedder | None = None,
    nli: NLIFn | None = None,
    bertscore_fn: BertScoreFn | None = None,
    perplexity_fn: PerplexityFn | None = None,
) -> MetricReport:
    """Compute the requested metrics (default: all). A failing metric becomes an unavailable value with the
    exception type in the note; it never aborts the others. Unknown metric names raise ConfigurationError."""
    wanted = set(ALL_METRICS) if metrics is None else set(metrics)
    unknown = wanted - set(ALL_METRICS)
    if unknown:
        raise ConfigurationError(f"Unknown metrics {sorted(unknown)}. Known: {list(ALL_METRICS)}")

    ref_kind: Kind = "reference"

    def run(
        name: str, need: str | None, thunk: Callable[[], MetricValue | list[MetricValue]], kind: Kind
    ) -> list[MetricValue]:
        names = _group(name)
        if need == "reference" and not (reference or "").strip():
            return [_na(n, kind, "needs a reference summary") for n in names]
        if need == "source" and not (source or "").strip():
            return [_na(n, kind, "needs the source text") for n in names]
        try:
            res = thunk()
        except Exception as exc:  # noqa: BLE001 - isolation is the contract; type recorded, text never logged
            log.warning("metric failed", extra={"metric": name, "error_type": type(exc).__name__})
            return [_na(n, kind, f"computation failed: {type(exc).__name__}") for n in names]
        return res if isinstance(res, list) else [res]

    ref, src = reference or "", source or ""
    plan: list[tuple[str, str | None, Callable[[], Any], Kind]] = [
        ("rouge", "reference", lambda: rouge_metrics(summary, ref), ref_kind),
        ("bleu", "reference", lambda: bleu_metric(summary, ref), ref_kind),
        ("bertscore", "reference", lambda: bertscore_metrics(summary, ref, bertscore_fn), "model-based"),
        ("meteor", "reference", lambda: meteor_metric(summary, ref), ref_kind),
        (
            "semantic_similarity",
            "reference",
            lambda: semantic_similarity_metric(summary, ref, embedder),
            "proxy",
        ),
        ("compression_ratio", "source", lambda: compression_metrics(summary, src), "reference-free"),
        ("length_words", None, lambda: length_metric(summary), "reference-free"),
        ("redundancy", None, lambda: redundancy_metrics(summary), "reference-free"),
        ("readability", None, lambda: readability_metric(summary), "reference-free"),
        ("coverage", "source", lambda: coverage_metrics(summary, src), "proxy"),
        ("coherence_proxy", None, lambda: coherence_proxy_metric(summary, embedder), "proxy"),
        ("unsupported_content_proxy", "source", lambda: unsupported_content_proxy(summary, src), "proxy"),
        ("factual_consistency", "source", lambda: factual_consistency(summary, src, nli), "model-based"),
        ("fluency", None, lambda: fluency_metric(summary, perplexity_fn), "model-based"),
    ]
    out: list[MetricValue] = []
    for name, need, thunk, kind in plan:
        group = ROUGE_NAMES if name == "rouge" else tuple(_group(name))
        if not wanted.intersection(group if name == "rouge" else {name}):
            continue
        vals = run(name, need, thunk, kind)
        out.extend(v for v in vals if name != "rouge" or v.name in wanted)
    return MetricReport(out)
