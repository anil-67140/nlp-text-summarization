"""Span-based packing primitives shared by all chunking strategies.

Everything works on ``(start, end)`` character spans into the *original* text, so every chunk's offsets are
exact by construction (``chunk.text == text[start:end]``). Token counts are always measured on the actual
chunk text with the caller's counter (counters need not be additive), and the hard bound
``token_count <= max_tokens`` is enforced by construction (``fit``) and re-verified by the caller.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from textSummarizer.core.errors import ChunkingError

Span = tuple[int, int]
Counter = Callable[[str], int]

_WORD = re.compile(r"\S+")


def word_spans(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    end = len(text) if end is None else end
    return [(start + m.start(), start + m.end()) for m in _WORD.finditer(text[start:end])]


def trim_span(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def char_pieces(text: str, s: int, e: int, max_tokens: int, counter: Counter) -> list[Span]:
    """Greedy maximal character pieces of text[s:e], each with counter(piece) <= max_tokens."""
    out: list[Span] = []
    p = s
    while p < e:
        if counter(text[p:p + 1]) > max_tokens:
            raise ChunkingError(f"A single character exceeds max_tokens={max_tokens}; cannot chunk.")
        lo, hi = p + 1, e  # lo is known-good; find the largest good q in [lo, hi]
        step = 1
        while lo < hi:  # gallop
            probe = min(lo + step, hi)
            if counter(text[p:probe]) <= max_tokens:
                lo = probe
                step *= 2
            else:
                hi = probe - 1
                break
        while lo < hi:  # binary search on (lo, hi]
            mid = (lo + hi + 1) // 2
            if counter(text[p:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        out.append((p, lo))
        p = lo
    return out


def expand_oversize(text: str, unit: Span, max_tokens: int, counter: Counter) -> list[Span]:
    """Return [unit] if it fits, else its words (and character pieces for words that still do not fit)."""
    s, e = unit
    if counter(text[s:e]) <= max_tokens:
        return [unit]
    out: list[Span] = []
    for ws, we in word_spans(text, s, e):
        if counter(text[ws:we]) <= max_tokens:
            out.append((ws, we))
        else:
            out.extend(char_pieces(text, ws, we, max_tokens, counter))
    return out


def _fit(units: list[Span], i: int, last: int, text: str, max_tokens: int, counter: Counter) -> int:
    """Largest j in [i, last] with counter(text[units[i].start:units[j].end]) <= max_tokens.
    Assumes units[i] alone fits. Gallop + binary search (O(log n) counter calls)."""
    s = units[i][0]

    def ok(j: int) -> bool:
        return counter(text[s:units[j][1]]) <= max_tokens

    lo, step = i, 1
    hi = last
    while lo < hi:
        probe = min(lo + step, hi)
        if ok(probe):
            lo = probe
            step *= 2
        else:
            hi = probe - 1
            break
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def pack(
    units: list[Span],
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    counter: Counter,
    forced_breaks: frozenset[int] | set[int] = frozenset(),
) -> list[Span]:
    """Greedily pack consecutive units into chunk spans. Every unit must individually fit.
    ``overlap_tokens``: the next chunk starts with the longest run of trailing units whose text is
    <= overlap_tokens (and that still leaves room for the next new unit). ``forced_breaks`` holds unit
    indices that must begin a new chunk (no overlap is carried across them)."""
    n = len(units)
    out: list[Span] = []
    brk = sorted(forced_breaks)
    i = 0
    while i < n:
        limit = n - 1
        for b in brk:
            if b > i:
                limit = b - 1
                break
        j = _fit(units, i, limit, text, max_tokens, counter)
        out.append((units[i][0], units[j][1]))
        if j == n - 1:
            break
        nxt = j + 1
        if overlap_tokens > 0 and nxt not in forced_breaks:
            lo, hi = i + 1, j + 1  # smallest k in [i+1, j+1] with count(k..j) <= overlap (k=j+1: none)
            while lo < hi:
                mid = (lo + hi) // 2
                if counter(text[units[mid][0]:units[j][1]]) <= overlap_tokens:
                    hi = mid
                else:
                    lo = mid + 1
            k = lo
            while k <= j and counter(text[units[k][0]:units[nxt][1]]) > max_tokens:
                k += 1
            nxt = k
        i = nxt
    return out
