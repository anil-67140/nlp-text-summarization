from __future__ import annotations

import random

import pytest

from textSummarizer.preprocessing import Sentence, split_sentences
from textSummarizer.preprocessing import sentences as sent_mod


def _check_offsets(text: str) -> list[Sentence]:
    out = split_sentences(text)
    for s in out:
        assert text[s.start:s.end] == s.text
        assert s.text == s.text.strip() and s.text
    return out


def test_empty_and_whitespace() -> None:
    assert split_sentences("") == []
    assert split_sentences("  \n\t ") == []


def test_abbreviations_decimals_quotes() -> None:
    text = 'Dr. Smith paid $3.50 for it. He said "Go now." Then left! Really? Yes.'
    got = [s.text for s in _check_offsets(text)]
    assert got == ["Dr. Smith paid $3.50 for it.", 'He said "Go now."', "Then left!", "Really?", "Yes."]


def test_bullets_and_headings_are_separate() -> None:
    got = [s.text for s in _check_offsets("- one item\n- two item\n\nHeading\nBody text here.")]
    assert got == ["- one item", "- two item", "Heading", "Body text here."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("یہ پہلا جملہ ہے۔ یہ دوسرا ہے۔", 2),
        ("هذه جملة أولى؟ وهذه الثانية.", 2),
        ("今日は晴れです。明日は雨です。", 2),
        ("这是第一句。这是第二句！", 2),
    ],
)
def test_non_latin(text: str, expected: int) -> None:
    assert len(_check_offsets(text)) == expected


def test_regex_fallback_when_pysbd_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sent_mod, "_segmenter", lambda lang: None)
    text = "Mr. Jones arrived at 5.30 p.m. today. He sat down. Pi is 3.14."
    got = [s.text for s in _check_offsets(text)]
    assert got[0] == "Mr. Jones arrived at 5.30 p.m. today."
    assert got[-1] == "Pi is 3.14."


def test_random_text_offsets() -> None:
    rng = random.Random(1)
    alphabet = list("ab. !?\n-\"'0123 Dr.e.g.،۔。") + ["Hello", "world.", "A."]
    for _ in range(200):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))
        _check_offsets(text)
