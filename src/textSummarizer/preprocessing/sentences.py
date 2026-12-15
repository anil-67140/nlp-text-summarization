"""Sentence segmentation with exact offsets into the original text.

Primary engine: ``pysbd`` (pure Python, rule based, no corpus downloads). If pysbd is unavailable, does not
support the language, or returns spans that do not map back onto the input, a regex splitter is used.
Invariant for every returned sentence: ``text[s.start:s.end] == s.text`` and ``s.text`` has no
leading/trailing whitespace.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from textSummarizer.utils.logging import get_logger

log = get_logger("preprocessing.sentences")


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


_BULLET = re.compile(r"^[ \t]*(?:[-*•●▪◦‣–]|\d{1,3}[.)]|\(?[a-zA-Z][.)])[ \t]+\S")
_TERMINAL = ".!?…。！？؟۔।॥"
_CLOSERS = "\"')]}”’»」』）"
_CJK_END = "。！？"

_NON_LATIN = re.compile(r"[\u0600-\u06ff\u0900-\u097f\u3000-\u9fff\u3040-\u30ff\uac00-\ud7af]")

_ABBREVIATIONS = frozenset(
    """mr mrs ms dr prof sr jr st mt vs etc inc ltd co corp dept est fig figs no nos vol vols pp ed eds
    gen col lt sgt capt cmdr gov sen rep rev hon jan feb mar apr jun jul aug sep sept oct nov dec
    e.g i.e a.m p.m u.s u.k u.n e.u ph.d cf al approx ca ref sec ch eq""".split()
)

_SUPPORTED = {
    "en", "hi", "mr", "zh", "es", "am", "ar", "hy", "bg", "ur", "ru", "pl", "fa", "nl", "da", "fr", "my",
    "el", "it", "ja", "de", "kk", "sk",
}


def _heading_like(line: str) -> bool:
    s = line.strip()
    if not s or s[-1] in _TERMINAL + ",;" or len(s) > 80:
        return False
    words = s.split()
    if len(words) > 10 or not (s[0].isupper() or s[0].isdigit()):
        return False
    if s.endswith(":") or s.isupper():
        return True
    caps = sum(1 for w in words if w[0].isupper() or w[0].isdigit())
    return len(words) <= 8 and caps / len(words) >= 0.7 and len(words) >= 1


def _blocks(text: str) -> list[tuple[int, int]]:
    """Split into independent blocks (paragraphs, bullet lines, heading-like lines) as (start, end)."""
    lines: list[tuple[int, int]] = []
    pos = 0
    for raw in text.split("\n"):
        lines.append((pos, pos + len(raw)))
        pos += len(raw) + 1
    blocks: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    prev_blank = True
    for idx, (s, e) in enumerate(lines):
        line = text[s:e]
        if not line.strip():
            if cur:
                blocks.append(cur)
                cur = None
            prev_blank = True
            continue
        nxt = text[lines[idx + 1][0]:lines[idx + 1][1]] if idx + 1 < len(lines) else ""
        starts_new = prev_blank or bool(_BULLET.match(line))
        if cur and not starts_new:
            cur = (cur[0], e)
        else:
            if cur:
                blocks.append(cur)
            cur = (s, e)
        # A heading-like line followed by a capitalised line stays on its own.
        if _heading_like(line) and nxt.strip() and (cur[0] == s) and not _BULLET.match(nxt):
            blocks.append(cur)
            cur = None
            prev_blank = True
            continue
        prev_blank = False
    if cur:
        blocks.append(cur)
    return blocks


@lru_cache(maxsize=16)
def _segmenter(lang: str) -> Any | None:
    try:
        import pysbd
    except ImportError:  # pragma: no cover - pysbd is a declared dependency of this module
        return None
    try:
        return pysbd.Segmenter(language=lang, clean=False, char_span=True)
    except Exception as exc:  # unsupported language etc.
        log.warning("pysbd segmenter unavailable for language=%s (%s); using regex splitter", lang, exc)
        return None


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _pysbd_block(text: str, bs: int, be: int, seg: Any) -> list[tuple[int, int]] | None:
    block = text[bs:be].replace("\n", " ")  # same length: offsets preserved
    try:
        spans = seg.segment(block)
    except Exception as exc:
        log.warning("pysbd failed on a block (%s); using regex splitter for it", type(exc).__name__)
        return None
    out: list[tuple[int, int]] = []
    cursor = 0
    for sp in spans:
        s, e = sp.start, sp.end
        if s < cursor or e > len(block) or block[s:e] != sp.sent:
            return None
        s, e = _trim(block, s, e)
        if e > s:
            out.append((bs + s, bs + e))
        cursor = max(cursor, sp.end)
    if "".join(block[s - bs:e - bs] for s, e in out).replace(" ", "") != block.replace(" ", ""):
        # coverage check: pysbd must not drop characters
        covered = sum(e - s for s, e in out)
        if covered < len(block.strip().replace("\n", " ")) * 0.9 - 8:
            return None
    return out


def _is_abbrev(text: str, dot_idx: int) -> bool:
    j = dot_idx
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "."):
        j -= 1
    token = text[j:dot_idx].lower()
    if not token:
        return False
    if token in _ABBREVIATIONS or token.rstrip(".") in _ABBREVIATIONS:
        return True
    # single capital initial ("J. Smith") or dotted acronym ("U.S")
    if len(token) == 1 and token.isalpha():
        return True
    return "." in token and all(len(p) <= 2 for p in token.split("."))


def _regex_block(text: str, bs: int, be: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = bs
    i = bs
    while i < be:
        ch = text[i]
        if ch in _TERMINAL:
            j = i + 1
            while j < be and (text[j] in _TERMINAL or text[j] in _CLOSERS):
                j += 1
            boundary = False
            if j >= be:
                boundary = True
            elif ch in _CJK_END or text[i] in "।॥۔":
                boundary = True
            elif text[j].isspace():
                k = j
                while k < be and text[k].isspace():
                    k += 1
                nxt = text[k] if k < be else ""
                decimal = ch == "." and i > bs and text[i - 1].isdigit() and nxt.isdigit()
                if decimal:
                    boundary = False
                elif ch == "." and j == i + 1 and _is_abbrev(text, i):
                    # abbreviation: only split if next token looks like a fresh sentence AND the
                    # abbreviation is a sentence-final one (etc., a.m.); titles never end sentences.
                    token_start = i
                    while token_start > bs and text[token_start - 1].isalnum():
                        token_start -= 1
                    word = text[token_start:i].lower()
                    boundary = word in {"etc", "al", "inc", "ltd", "co", "corp", "u.s", "u.k"} and (
                        nxt.isupper() or nxt in "\"'“(")
                else:
                    boundary = not nxt or nxt.isupper() or nxt.isdigit() or nxt in "\"'“‘([" \
                        or not nxt.isascii() and not nxt.islower() or ch in "!?" and not nxt.islower()
            if boundary:
                s, e = _trim(text, start, j)
                if e > s:
                    out.append((s, e))
                start = j
            i = j
            continue
        i += 1
    s, e = _trim(text, start, be)
    if e > s:
        out.append((s, e))
    return out


def split_sentences(text: str, language: str | None = None) -> list[Sentence]:
    """Split ``text`` into sentences; offsets index into ``text`` exactly. Empty input -> []."""
    if not text or not text.strip():
        return []
    lang = (language or "en").lower().split("-")[0].split("_")[0]
    # With no explicit language, text containing non-Latin terminators (Urdu/Arabic/CJK/Devanagari) goes
    # to the regex splitter, which knows those terminators; pysbd would be running its English rules.
    use_pysbd = lang in _SUPPORTED and not (language is None and _NON_LATIN.search(text))
    seg = _segmenter(lang) if use_pysbd else None
    spans: list[tuple[int, int]] = []
    for bs, be in _blocks(text):
        got = _pysbd_block(text, bs, be, seg) if seg is not None else None
        spans.extend(got if got is not None else _regex_block(text, bs, be))
    return [Sentence(text[s:e], s, e) for s, e in spans]
