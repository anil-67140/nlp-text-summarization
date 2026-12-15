from textSummarizer.core.types import Document
from textSummarizer.explainability import align_summary_to_source, highlight_html, important_sentences

SRC = ("The council approved the transit budget on Monday. The budget adds twelve bus routes. "
       "Opponents said the budget raises taxes on small businesses. The weather was sunny. "
       "Construction on the northern train extension begins next spring.")


def test_supported_sentence_cites_real_offsets_unsupported_is_flagged_without_citation():
    d = Document.from_text(SRC)
    al = align_summary_to_source("The council approved a transit budget. Aliens landed on the moon.", d)
    assert al[0].supported and al[0].supports
    for ref in al[0].supports:
        assert d.text[ref.start_char:ref.end_char] == ref.text and ref.page is None
    assert not al[1].supported and al[1].supports == []


def test_important_sentences_are_verbatim_and_ordered():
    d = Document.from_text(SRC)
    refs = important_sentences(d, k=2)
    assert len(refs) == 2 and refs[0].start_char < refs[1].start_char
    assert all(d.text[r.start_char:r.end_char] == r.text for r in refs)


def test_highlight_is_xss_safe_and_merges_overlaps():
    d = Document.from_text("Hello <script>alert(1)</script> world & more")
    from textSummarizer.core.types import SourceRef
    out = highlight_html(d, [SourceRef(d.doc_id, "", 6, 20), SourceRef(d.doc_id, "", 10, 31)])
    assert "<script>" not in out and "&lt;script&gt;" in out and out.count("<mark>") == 1 and "&amp;" in out
