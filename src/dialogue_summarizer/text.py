"""Input normalisation. Mirrors the cleaning applied to the training data in the notebook."""

from __future__ import annotations

import re

_WS = re.compile(r"[ \t]+")
_NL = re.compile(r"\n{2,}")


def normalize_dialogue(text: str | None) -> str:
    """Normalise newlines/whitespace so inference inputs look like training inputs."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = _NL.sub("\n", text)
    return text.strip()


def lead_k(dialogue: str, k: int = 3) -> str:
    """Rule-based baseline: the first ``k`` utterances."""
    return " ".join(normalize_dialogue(dialogue).split("\n")[:k])
