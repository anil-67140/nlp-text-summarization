"""Extraction quality checks. Heuristics — they raise warnings, never silently fix text."""
from __future__ import annotations


def quality_warnings(text: str) -> list[str]:
    if not text.strip():
        return []
    n = len(text)
    out: list[str] = []
    alpha = sum(c.isalpha() for c in text) / n
    if alpha < 0.4:
        out.append(f"Low share of letters ({alpha:.0%}); the extraction may be garbled or mostly numeric.")
    repl = text.count("�") / n
    if repl > 0.005:
        out.append(f"{repl:.1%} of characters are undecodable replacement marks; the source encoding may be wrong.")
    words = text.split()
    if words:
        avg = sum(len(w) for w in words) / len(words)
        if avg > 15 or avg < 2:
            out.append(f"Unusual average word length ({avg:.1f}); text may be missing spaces or fragmented.")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 20 and 1 - len(set(lines)) / len(lines) > 0.5:
        out.append("More than half of the lines are repeated; headers/footers or extraction loops may remain.")
    return out
