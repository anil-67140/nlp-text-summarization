"""Shared data contracts used by every module. Keep these dependency-free."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Length = Literal["short", "medium", "detailed"]
Style = Literal["general", "executive", "technical", "academic", "simplified", "news"]
OutputFormat = Literal["paragraph", "bullets"]
Category = Literal["extractive", "abstractive", "llm", "hybrid"]
ExtractionStatus = Literal["ok", "partial", "failed"]

# Target summary size as a fraction of the input words, with hard word bounds.
LENGTH_WORDS: dict[str, tuple[int, int]] = {
    "short": (30, 80),
    "medium": (80, 200),
    "detailed": (200, 450),
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass
class ExtractionReport:
    """Per-document ingestion report. Failures are never silent."""

    file_name: str
    file_type: str
    pages: int | None
    text_length: int
    status: ExtractionStatus
    extractor: str = ""
    sha256: str = ""
    empty_pages: list[int] = field(default_factory=list)
    ocr_used: bool = False
    tables_found: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Document:
    doc_id: str  # first 16 hex chars of the content hash
    name: str
    source_type: str  # txt | pdf | docx | html | url | text
    pages: list[Page]
    report: ExtractionReport
    # Conventions: metadata["sections"] = [{"title": str, "start_char": int, "end_char": int, "page": int|None}]
    # with offsets into `self.text`; metadata["title"|"author"|"created"] when the file provides them.
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if not p.is_empty)

    def page_spans(self) -> list[tuple[int, int, int]]:
        """(start_char, end_char, page_number) for each non-empty page, as offsets into `self.text`.
        Pages are joined with a 2-char separator, matching the `text` property."""
        spans, pos = [], 0
        for p in self.pages:
            if p.is_empty:
                continue
            spans.append((pos, pos + len(p.text), p.number))
            pos += len(p.text) + 2
        return spans

    def page_at(self, offset: int) -> int | None:
        """Page number containing `offset` in `self.text`, or None if unknown. Never guesses."""
        if self.source_type in ("text", "txt") and len(self.pages) == 1 and self.report.pages is None:
            return None  # plain text has no real pages
        for start, end, number in self.page_spans():
            if start <= offset < end + 2:
                return number
        return None

    @classmethod
    def from_text(cls, text: str, name: str = "pasted-text", source_type: str = "text") -> Document:
        digest = sha256_text(text)
        report = ExtractionReport(
            file_name=name, file_type=source_type, pages=None, text_length=len(text),
            status="ok" if text.strip() else "failed", extractor="direct", sha256=digest,
            errors=[] if text.strip() else ["Input text is empty."],
        )
        return cls(doc_id=digest[:16], name=name, source_type=source_type,
                   pages=[Page(1, text)], report=report)


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    text: str
    doc_id: str
    start_char: int  # offsets into the *source text passed to the chunker*
    end_char: int
    token_count: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None


@dataclass
class SummaryOptions:
    length: Length = "medium"
    style: Style = "general"
    output_format: OutputFormat = "paragraph"
    audience: str | None = None
    language: str | None = None  # None = same language as the source
    max_words: int | None = None  # overrides `length` when set
    key_takeaways: bool = False
    action_items: bool = False
    entities_and_dates: bool = False
    section_by_section: bool = False
    temperature: float = 0.2
    seed: int | None = 42

    def word_bounds(self) -> tuple[int, int]:
        if self.max_words:
            return (max(10, int(self.max_words * 0.6)), self.max_words)
        return LENGTH_WORDS[self.length]


@dataclass
class SourceRef:
    """A passage in the source that supports (or *is*) part of a summary.
    Offsets index into Document.text. `page` is None when unknown — never guessed."""

    doc_id: str
    text: str
    start_char: int
    end_char: int
    page: int | None = None
    score: float | None = None


@dataclass
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    chunks: int = 0
    elapsed_s: float = 0.0
    est_cost_usd: float = 0.0

    def add(self, other: UsageStats) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.chunks += other.chunks
        self.elapsed_s += other.elapsed_s
        self.est_cost_usd += other.est_cost_usd


@dataclass
class SummaryResult:
    text: str
    method: str
    category: Category
    model: str | None = None
    options: SummaryOptions = field(default_factory=SummaryOptions)
    sources: list[SourceRef] = field(default_factory=list)
    usage: UsageStats = field(default_factory=UsageStats)
    warnings: list[str] = field(default_factory=list)
    # True only for text copied verbatim from the source (extractive). Generated text is False.
    verbatim: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
