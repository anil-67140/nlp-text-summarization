"""Text cleaning that keeps non-Latin scripts intact and never fabricates content."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Zero-width / bidi-control / BOM characters that carry no visible content.
_ZERO_WIDTH = dict.fromkeys(
    map(ord, "​⁠﻿­‪‫‬‭‮⁦⁧⁨⁩‎‏"), None
)
# NB: U+200C (ZWNJ) and U+200D (ZWJ) are kept: they are meaningful in Persian/Urdu/Indic scripts.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HYPHEN_BREAK = re.compile(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[^\W\d_])")
_PAGE_NUM = re.compile(
    r"^\s*(?:page\s+)?[-–—\[(]?\s*\d{1,5}\s*[-–—\])]?(?:\s*(?:of|/)\s*\d{1,5})?\s*$", re.I
)


def _normalise_unicode(text: str) -> str:
    # NFKC folds ligatures/full-width forms/compat chars; it leaves Arabic, Devanagari, CJK intact.
    return unicodedata.normalize("NFKC", text)


def clean_text(text: str) -> str:
    """Normalise unicode, drop control/zero-width chars, join hyphenated line breaks, collapse whitespace,
    keep paragraph breaks (blank lines -> exactly one blank line)."""
    if not text:
        return ""
    t = _normalise_unicode(text)
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace(" ", "\n").replace(" ", "\n\n")
    t = t.translate(_ZERO_WIDTH)
    t = t.replace("\xa0", " ")  # tabs are kept: they carry table-cell structure
    t = _CONTROL.sub("", t)
    t = _HYPHEN_BREAK.sub("", t)
    t = re.sub(r"[  -   　]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def is_page_number_line(line: str) -> bool:
    return bool(_PAGE_NUM.match(line))


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_headers_footers(
    pages: list[str], min_fraction: float = 0.5, edge_lines: int = 3
) -> tuple[list[str], list[str]]:
    """Remove lines that repeat (digits normalised) in the first/last ``edge_lines`` lines of at least
    ``min_fraction`` of pages, plus bare page-number lines at page edges. Needs >= 3 pages for the
    repetition rule (a 2-page doc cannot establish repetition). Returns (cleaned pages, removed lines);
    ``removed`` lists each distinct removed line once per page it was removed from."""
    removed: list[str] = []
    n = len(pages)
    split = [p.split("\n") for p in pages]

    def edge_idx(lines: list[str]) -> list[int]:
        nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
        return nonblank[:edge_lines] + nonblank[-edge_lines:]

    counts: Counter[str] = Counter()
    for lines in split:
        keys = {_norm_line(lines[i]) for i in edge_idx(lines)}
        counts.update(k for k in keys if k)
    repeated = {k for k, c in counts.items() if n >= 3 and c / n >= min_fraction}

    cleaned: list[str] = []
    for lines in split:
        drop = set()
        edges = edge_idx(lines)
        for i in set(edges):
            if _norm_line(lines[i]) in repeated or is_page_number_line(lines[i]):
                drop.add(i)
        for i in sorted(drop):
            removed.append(lines[i].strip())
        cleaned.append("\n".join(ln for i, ln in enumerate(lines) if i not in drop).strip("\n"))
    return cleaned, removed
