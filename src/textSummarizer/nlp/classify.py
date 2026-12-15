"""Transparent keyword-rule document categorisation (heuristic) with a zero-shot hook."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

CATEGORIES = ("news", "legal", "scientific", "technical", "business", "dialogue", "other")
Category = str

RULES: dict[str, tuple[str, ...]] = {
    "news": ("reported", "according to", "officials", "said on", "announced", "press", "spokesperson",
             "breaking"),
    "legal": ("hereby", "pursuant", "plaintiff", "defendant", "court", "agreement", "liability", "clause",
              "jurisdiction", "statute", "whereas"),
    "scientific": ("abstract", "hypothesis", "methodology", "participants", "results show", "study",
                   "experiment", "et al", "significant", "p <", "data were"),
    "technical": ("api", "function", "server", "install", "configuration", "algorithm", "database", "error",
                  "version", "software", "deploy"),
    "business": ("revenue", "profit", "quarter", "market", "customers", "stakeholders", "strategy", "budget",
                 "sales", "invest", "shareholders"),
}
MIN_HITS = 2  # a category needs at least this many keyword hits, else "other"


@dataclass
class CategoryResult:
    label: str
    method: str  # "keyword-rules" | "zero-shot"
    scores: dict[str, float] = field(default_factory=dict)
    matched: dict[str, list[str]] = field(default_factory=dict)
    note: str = "heuristic keyword rules; not a trained classifier"


_DIALOGUE = re.compile(r"(?m)^\s*(?:[A-Z][\w .]{0,20}|Q|A)\s*:\s+\S")


ZeroShot = Callable[[str, list[str]], tuple[str, float]]


def categorize(text: str, zero_shot: ZeroShot | None = None) -> CategoryResult:
    """``zero_shot(text, labels) -> (label, score)`` is used when given; unknown labels are rejected."""
    note = CategoryResult("other", "keyword-rules").note
    if zero_shot is not None:
        try:
            label, score = zero_shot(text, list(CATEGORIES))
            if label in CATEGORIES:
                return CategoryResult(label, "zero-shot", {label: float(score)}, {},
                                      "injected zero-shot classifier")
            note = "zero-shot returned an unknown label; used keyword rules. " + note
        except Exception as exc:  # noqa: BLE001
            note = f"zero-shot failed ({type(exc).__name__}); used keyword rules. " + note
    low = text.lower()
    matched: dict[str, list[str]] = {}
    for cat, kws in RULES.items():
        hits = [k for k in kws if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", low)]
        if hits:
            matched[cat] = hits
    if len(_DIALOGUE.findall(text)) >= 3 or text.count('"') >= 8 and "said" in low:
        matched["dialogue"] = ["speaker turns"]
        if len(_DIALOGUE.findall(text)) >= 3:
            return CategoryResult("dialogue", "keyword-rules", {"dialogue": 1.0}, matched, note)
    scores = {c: float(len(h)) for c, h in matched.items() if c != "dialogue"}
    best = max(scores, key=lambda c: (scores[c], -CATEGORIES.index(c)), default=None)
    if best is None or scores[best] < MIN_HITS:
        return CategoryResult("other", "keyword-rules", scores, matched, note)
    return CategoryResult(best, "keyword-rules", scores, matched, note)
