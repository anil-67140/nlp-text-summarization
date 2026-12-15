"""Versioned prompts. Untrusted text is always wrapped (nonce delimiters) and the system prompt carries the
injection guard. Bump PROMPT_VERSION whenever wording changes so tracked experiments stay comparable."""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError

from textSummarizer.core.errors import ProviderError
from textSummarizer.core.types import SummaryOptions
from textSummarizer.security.prompt_injection import SYSTEM_GUARD, wrap_untrusted
from textSummarizer.summarization.llm.client import ChatMessage

PROMPT_VERSION = "v1"

_STYLE = {
    "general": "clear, neutral prose",
    "executive": "an executive summary: lead with the conclusion, decisions needed and business impact",
    "technical": "a technical summary that keeps precise terminology, numbers and methods",
    "academic": "an academic summary: objective, method, findings and limitations",
    "simplified": "a plain-language explanation a non-expert can follow, avoiding jargon",
    "news": "a news-style summary answering who, what, when, where and why",
}


class SectionSummary(BaseModel):
    title: str
    summary: str


class StructuredSummary(BaseModel):
    summary: str
    key_takeaways: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    sections: list[SectionSummary] = Field(default_factory=list)


class StructuredOutputError(ProviderError):
    user_message = "The model did not return the expected structured output."


def _requirements(options: SummaryOptions, structured: bool) -> str:
    lo, hi = options.word_bounds()
    parts = [f"Write {_STYLE.get(options.style, _STYLE['general'])}.",
             f"Length: between {lo} and {hi} words (never exceed {hi})."]
    parts.append("Format: bullet points, one per line starting with '- '." if options.output_format == "bullets"
                 else "Format: flowing paragraph(s), no bullets.")
    if options.audience:
        parts.append(f"Audience: {options.audience}.")
    parts.append(f"Write in {options.language}." if options.language else "Write in the same language as the document.")
    parts.append("Use only facts stated in the document. Do not add outside knowledge. If something is unclear, "
                 "leave it out rather than guess.")
    if structured:
        keys = ["summary"]
        if options.key_takeaways:
            keys.append("key_takeaways (list of short strings)")
        if options.action_items:
            keys.append("action_items (list; empty if none are stated)")
        if options.entities_and_dates:
            keys += ["entities (list)", "dates (list)"]
        if options.section_by_section:
            keys.append("sections (list of {title, summary})")
        parts.append("Return ONLY a JSON object with keys: " + ", ".join(keys) + ". Unused keys may be omitted.")
    else:
        extras = []
        if options.key_takeaways:
            extras.append("a 'Key takeaways' list")
        if options.action_items:
            extras.append("an 'Action items' list (state 'None stated' if there are none)")
        if options.entities_and_dates:
            extras.append("a list of important entities and dates")
        if options.section_by_section:
            extras.append("a short summary per section")
        if extras:
            parts.append("After the summary also include: " + "; ".join(extras) + ".")
    return " ".join(parts)


def build_messages(text: str, options: SummaryOptions, stage: str = "single",
                   previous_summary: str | None = None, structured: bool = False) -> list[ChatMessage]:
    system = ("You are a careful summarization assistant. " + SYSTEM_GUARD)
    req = _requirements(options, structured)
    if stage in ("single", "final"):
        task = "Summarize the document below." if stage == "single" else (
            "The material below is a set of partial summaries of consecutive parts of one document. "
            "Merge them into one coherent summary of the whole document, removing repetition.")
        label = "DOCUMENT" if stage == "single" else "PARTIAL_SUMMARIES"
        user = f"{task}\n{req}\n\n{wrap_untrusted(text, label)}"
    elif stage == "map":
        user = (f"The text below is one part of a longer document. Summarize only this part, keeping names, numbers "
                f"and dates exact. Write in {_STYLE.get(options.style, 'clear prose')}; be concise.\n\n"
                f"{wrap_untrusted(text, 'DOCUMENT_PART')}")
    elif stage == "reduce":
        user = (f"The text below is a set of partial summaries. Combine them into a single shorter summary that "
                f"keeps every important fact and drops repetition.\n\n{wrap_untrusted(text, 'PARTIAL_SUMMARIES')}")
    elif stage == "refine":
        if previous_summary is None:
            raise ValueError("refine stage requires previous_summary")
        user = ("Below are the current summary of the earlier part of a document and the next part of the document. "
                "Update the summary so it also covers the new part. Keep it within the length limit, keep earlier "
                f"important facts, and do not invent anything.\n{req}\n\n"
                f"{wrap_untrusted(previous_summary, 'CURRENT_SUMMARY')}\n\n{wrap_untrusted(text, 'NEXT_PART')}")
    else:
        raise ValueError(f"Unknown stage '{stage}'")
    return [ChatMessage("system", system), ChatMessage("user", user)]


def repair_messages(bad_output: str) -> list[ChatMessage]:
    return [ChatMessage("system", "You fix JSON. Output only valid JSON, nothing else."),
            ChatMessage("user", "Rewrite this as one valid JSON object with the same content:\n\n" +
                        wrap_untrusted(bad_output, "BROKEN_JSON"))]


def parse_structured(text: str) -> StructuredSummary:
    candidate = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.S)
    if fenced:
        candidate = fenced.group(1)
    elif not candidate.startswith("{"):
        start, end = candidate.find("{"), candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start:end + 1]
    try:
        return StructuredSummary.model_validate(json.loads(candidate))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise StructuredOutputError(f"Could not parse structured output: {type(exc).__name__}") from exc
