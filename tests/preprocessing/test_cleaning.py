from __future__ import annotations

from textSummarizer.preprocessing import clean_text, is_page_number_line, remove_repeated_headers_footers


def test_clean_text_basics() -> None:
    assert clean_text("") == ""
    assert clean_text("a​b\x00c\r\n\r\n\r\n\r\nd  e f") == "abc\n\nd e f"
    assert clean_text("inter-\nnational") == "international"


def test_clean_text_keeps_scripts_and_zwnj() -> None:
    urdu = "یہ ‌متن ہے"
    assert clean_text(urdu) == urdu
    assert clean_text("今日は晴れです") == "今日は晴れです"
    assert clean_text("ﬁne") == "fine"


def test_page_number_lines() -> None:
    for line in ["12", "Page 3", "- 4 -", "5 of 10", "[7]"]:
        assert is_page_number_line(line)
    assert not is_page_number_line("In 2020 we grew.")


def test_remove_headers_footers() -> None:
    bodies = ["apples grow", "rivers flow", "stars burn", "winds blow"]
    pages = [
        f"ACME Report\n{b} unique text.\nMore {b} words.\nConfidential\n{i}"
        for i, b in enumerate(bodies, 1)
    ]
    cleaned, removed = remove_repeated_headers_footers(pages)
    assert all("ACME Report" not in p and "Confidential" not in p for p in cleaned)
    assert all("unique text" in p for p in cleaned)
    assert "ACME Report" in removed and len(removed) >= 8


def test_two_pages_only_page_numbers_removed() -> None:
    cleaned, removed = remove_repeated_headers_footers(["Head\nbody one\n1", "Head\nbody two\n2"])
    assert all("Head" in p for p in cleaned)
    assert removed == ["1", "2"]
