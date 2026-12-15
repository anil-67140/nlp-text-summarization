"""Human evaluation: rubric, rating storage, aggregation and inter-rater agreement.

Ratings reference documents/methods by id only (no source or summary text is stored). Human ratings are the
only thing aggregated here; LLM-judge scores (``llm_judge.py``) are deliberately a separate type and can
never be written to a ``RatingStore``.
"""

from __future__ import annotations

import csv
import io
import math
import sqlite3
import statistics
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from textSummarizer.core.errors import ConfigurationError
from textSummarizer.utils.io import atomic_write_text

SCALE = (1, 2, 3, 4, 5)

RUBRIC: dict[str, dict[str, object]] = {
    "faithfulness": {
        "question": "Does the summary state only what the source supports?",
        "anchors": {
            1: "Mostly invented or contradicted",
            3: "Some unsupported details",
            5: "Fully supported",
        },
    },
    "coverage": {
        "question": "Does the summary include the source's most important points?",
        "anchors": {
            1: "Misses almost everything important",
            3: "Covers about half",
            5: "Covers all key points",
        },
    },
    "coherence": {
        "question": "Does the summary read as a logically connected whole?",
        "anchors": {1: "Disjointed", 3: "Understandable but choppy", 5: "Clear and well organised"},
    },
    "conciseness": {
        "question": "Is the summary free of redundancy and filler?",
        "anchors": {1: "Very repetitive or padded", 3: "Some redundancy", 5: "Tight, no redundancy"},
    },
    "fluency": {
        "question": "Is the language grammatical and natural?",
        "anchors": {1: "Many errors", 3: "Minor errors", 5: "Native-quality"},
    },
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class HumanRating(BaseModel):
    """One rater's 1-5 score for one (item, method, dimension). Ids only: no free text field on purpose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str = Field(min_length=1, max_length=128, pattern=r"^[\w.:\-]+$")
    method: str = Field(min_length=1, max_length=128, pattern=r"^[\w.:\-]+$")
    rater_id: str = Field(min_length=1, max_length=64, pattern=r"^[\w.\-]+$")
    dimension: str
    score: int = Field(ge=1, le=5)
    created_at: str = Field(default_factory=_now)

    @field_validator("dimension")
    @classmethod
    def _known_dimension(cls, v: str) -> str:
        if v not in RUBRIC:
            raise ValueError(f"unknown rubric dimension {v!r}; known: {sorted(RUBRIC)}")
        return v


_SCHEMA = """
CREATE TABLE IF NOT EXISTS ratings (
    item_id TEXT NOT NULL, method TEXT NOT NULL, rater_id TEXT NOT NULL, dimension TEXT NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5), created_at TEXT NOT NULL,
    PRIMARY KEY (item_id, method, rater_id, dimension)
)
"""


class RatingStore:
    """SQLite (WAL) store; every statement is parameterised. Re-rating the same key overwrites it."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def add(self, rating: HumanRating) -> None:
        self.add_many([rating])

    def add_many(self, ratings: Iterable[HumanRating]) -> int:
        rows = [(r.item_id, r.method, r.rater_id, r.dimension, r.score, r.created_at) for r in ratings]
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT INTO ratings VALUES (?,?,?,?,?,?) ON CONFLICT(item_id, method, rater_id, dimension) "
                "DO UPDATE SET score=excluded.score, created_at=excluded.created_at",
                rows,
            )
        return len(rows)

    def ratings(self, *, method: str | None = None, dimension: str | None = None) -> list[HumanRating]:
        sql, args = "SELECT item_id, method, rater_id, dimension, score, created_at FROM ratings", []
        clauses = []
        if method is not None:
            clauses.append("method = ?")
            args.append(method)
        if dimension is not None:
            clauses.append("dimension = ?")
            args.append(dimension)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY item_id, method, dimension, rater_id"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [
            HumanRating(item_id=a, method=b, rater_id=c, dimension=d, score=e, created_at=f)
            for a, b, c, d, e, f in rows
        ]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> RatingStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def aggregate_ratings(ratings: Iterable[HumanRating]) -> dict[str, dict[str, dict[str, float | int | None]]]:
    """method -> dimension -> {mean, std, n_ratings, n_raters, n_items}; std is sample std (None if n<2)."""
    buckets: dict[tuple[str, str], list[HumanRating]] = {}
    for r in ratings:
        buckets.setdefault((r.method, r.dimension), []).append(r)
    out: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for (method, dim), rs in sorted(buckets.items()):
        scores = [r.score for r in rs]
        out.setdefault(method, {})[dim] = {
            "mean": statistics.fmean(scores),
            "std": statistics.stdev(scores) if len(scores) > 1 else None,
            "n_ratings": len(scores),
            "n_raters": len({r.rater_id for r in rs}),
            "n_items": len({r.item_id for r in rs}),
        }
    return out


def export_csv(ratings: Iterable[HumanRating], path: str | Path) -> Path:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["item_id", "method", "rater_id", "dimension", "score", "created_at"])
    for r in ratings:
        w.writerow([r.item_id, r.method, r.rater_id, r.dimension, r.score, r.created_at])
    return atomic_write_text(path, buf.getvalue())


# --------------------------------------------------------------------------- agreement statistics
def weighted_cohens_kappa(
    a: Sequence[int], b: Sequence[int], categories: Sequence[int] = SCALE, weights: str = "quadratic"
) -> float | None:
    """Weighted Cohen's kappa for two raters on an ordinal scale: 1 - observed/expected weighted disagreement.
    Quadratic weights w_ij = ((i-j)/(k-1))^2 (``linear`` also supported). Returns None when undefined
    (no items, or zero expected disagreement because both raters used a single category)."""
    if len(a) != len(b):
        raise ConfigurationError("rating sequences must have equal length")
    if not a:
        return None
    cats = sorted(categories)
    k = len(cats)
    if k < 2:
        raise ConfigurationError("need at least two categories")
    idx = {c: i for i, c in enumerate(cats)}
    if weights not in ("quadratic", "linear"):
        raise ConfigurationError("weights must be 'quadratic' or 'linear'")
    try:
        ia, ib = [idx[x] for x in a], [idx[x] for x in b]
    except KeyError as exc:
        raise ConfigurationError(f"rating {exc.args[0]!r} not in categories") from exc

    def w(i: int, j: int) -> float:
        d = abs(i - j) / (k - 1)
        return d * d if weights == "quadratic" else d

    n = len(a)
    obs = sum(w(i, j) for i, j in zip(ia, ib, strict=True)) / n
    pa = [ia.count(i) / n for i in range(k)]
    pb = [ib.count(i) / n for i in range(k)]
    exp = sum(pa[i] * pb[j] * w(i, j) for i in range(k) for j in range(k))
    if exp == 0:
        return None
    return 1.0 - obs / exp


def krippendorff_alpha_ordinal(data: Sequence[Sequence[int | None]]) -> float | None:
    """Krippendorff's alpha, ordinal metric. ``data`` is raters x units; None = missing. Units with fewer than
    two values are ignored. Returns None when undefined (no pairable values, or no variation)."""
    n_units = max((len(r) for r in data), default=0)
    coinc: dict[tuple[int, int], float] = {}
    for u in range(n_units):
        vals = [r[u] for r in data if u < len(r) and r[u] is not None]
        m = len(vals)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    key = (vals[i], vals[j])  # type: ignore[assignment]
                    coinc[key] = coinc.get(key, 0.0) + 1.0 / (m - 1)
    cats = sorted({c for pair in coinc for c in pair})
    if not coinc or len(cats) < 2:
        return None
    n_c = {c: sum(v for (c1, _), v in coinc.items() if c1 == c) for c in cats}
    n = sum(n_c.values())

    def delta2(c: int, k: int) -> float:
        lo, hi = (c, k) if c <= k else (k, c)
        s = sum(n_c[g] for g in cats if lo <= g <= hi) - (n_c[c] + n_c[k]) / 2
        return s * s

    d_obs = sum(v * delta2(c, k) for (c, k), v in coinc.items()) / n
    d_exp = sum(n_c[c] * n_c[k] * delta2(c, k) for c in cats for k in cats if c != k) / (n * (n - 1))
    if math.isclose(d_exp, 0.0):
        return None
    return 1.0 - d_obs / d_exp
