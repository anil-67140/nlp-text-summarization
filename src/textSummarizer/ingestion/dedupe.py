from __future__ import annotations

import re

from textSummarizer.core.types import Document, sha256_text


def content_hash(text: str) -> str:
    return sha256_text(re.sub(r"\s+", " ", text).strip().lower())


def _shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {hash(" ".join(words))} if words else set()
    return {hash(" ".join(words[i:i + k])) for i in range(len(words) - k + 1)}


def find_duplicates(docs: list[Document], threshold: float = 0.9) -> list[tuple[str, str, float]]:
    """Near-duplicate pairs by word-5-shingle Jaccard similarity. Returns (name_a, name_b, similarity)."""
    sh = [_shingles(d.text) for d in docs]
    out = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            if not sh[i] or not sh[j]:
                continue
            sim = len(sh[i] & sh[j]) / len(sh[i] | sh[j])
            if sim >= threshold:
                out.append((docs[i].name, docs[j].name, round(sim, 4)))
    return out
