import pytest

from dialogue_summarizer.text import lead_k, normalize_dialogue


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("   \n ", ""),
        ("A: hi\r\nB: yo", "A: hi\nB: yo"),
        ("A:   hi\t\tthere\n\n\nB: ok", "A: hi there\nB: ok"),
    ],
)
def test_normalize(raw, expected):
    assert normalize_dialogue(raw) == expected


def test_lead_k():
    d = "A: 1\nB: 2\nA: 3\nB: 4"
    assert lead_k(d, 2) == "A: 1 B: 2"
    assert lead_k(d) == "A: 1 B: 2 A: 3"
