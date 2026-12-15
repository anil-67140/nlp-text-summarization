"""LLM-as-judge. Scores are ``kind="llm_judge"`` and are NOT ground truth: they inherit the judge model's
biases (verbosity, position, self-preference) and are never merged with human ratings.

``chat_fn(system, user) -> str`` is injected, so this module makes no network calls itself and is tested with
fakes. Source and summary are untrusted: both are wrapped (``wrap_untrusted``) and the system prompt carries
``SYSTEM_GUARD``. Injection-like patterns are reported in ``JudgeResult.warnings``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from textSummarizer.evaluation.human_eval import RUBRIC
from textSummarizer.evaluation.metrics import MetricValue
from textSummarizer.security.prompt_injection import SYSTEM_GUARD, injection_warnings, wrap_untrusted

ChatFn = Callable[[str, str], str]  # (system_prompt, user_prompt) -> raw model text
JUDGE_PROMPT_VERSION = "judge-v1"
JUDGE_NOTE = "LLM-as-judge: NOT ground truth"


def _rubric_text() -> str:
    lines = []
    for dim, spec in RUBRIC.items():
        anchors = "; ".join(f"{k}={v}" for k, v in spec["anchors"].items())  # type: ignore[union-attr]
        lines.append(f"- {dim}: {spec['question']} (1-5; {anchors})")
    return "\n".join(lines)


@dataclass
class JudgeResult:
    scores: dict[str, int | None]
    metrics: list[MetricValue]
    warnings: list[str] = field(default_factory=list)
    prompt_version: str = JUDGE_PROMPT_VERSION


class LLMJudge:
    def __init__(
        self, chat_fn: ChatFn, *, model_name: str = "unknown", dimensions: tuple[str, ...] | None = None
    ):
        self.chat_fn = chat_fn
        self.model_name = model_name
        self.dimensions = tuple(dimensions or RUBRIC)
        unknown = set(self.dimensions) - set(RUBRIC)
        if unknown:
            raise ValueError(f"unknown rubric dimensions: {sorted(unknown)}")

    def system_prompt(self) -> str:
        return (
            "You are a strict summary evaluator.\n" + SYSTEM_GUARD + "\n"
            "Rate the SUMMARY against the SOURCE on each dimension with an integer from 1 to 5:\n"
            + _rubric_text()
            + "\nReply with ONLY a JSON object mapping each dimension name to its integer score."
        )

    def user_prompt(self, summary: str, source: str) -> str:
        return (
            "Dimensions: "
            + ", ".join(self.dimensions)
            + "\n\n"
            + wrap_untrusted(source, "SOURCE")
            + "\n\n"
            + wrap_untrusted(summary, "SUMMARY")
        )

    def judge(self, summary: str, source: str) -> JudgeResult:
        warnings = injection_warnings(source) + injection_warnings(summary)
        try:
            raw = self.chat_fn(self.system_prompt(), self.user_prompt(summary, source))
            parsed = _parse_scores(raw)
        except Exception as exc:  # noqa: BLE001 - one failed judgement must not abort a benchmark
            note = f"{JUDGE_NOTE}; judge call failed: {type(exc).__name__}"
            return self._unavailable(note, warnings)
        scores: dict[str, int | None] = {}
        metrics: list[MetricValue] = []
        for dim in self.dimensions:
            v = parsed.get(dim)
            ok = isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5
            scores[dim] = v if ok else None
            note = f"{JUDGE_NOTE}; judge={self.model_name}; prompt={JUDGE_PROMPT_VERSION}"
            if ok:
                metrics.append(MetricValue(f"llm_judge_{dim}", float(v), "llm_judge", True, note))  # type: ignore[arg-type]
            else:
                metrics.append(
                    MetricValue(
                        f"llm_judge_{dim}",
                        None,
                        "llm_judge",
                        False,
                        f"{JUDGE_NOTE}; missing or out-of-range score in judge reply",
                    )
                )
        return JudgeResult(scores, metrics, warnings)

    def _unavailable(self, note: str, warnings: list[str]) -> JudgeResult:
        metrics = [MetricValue(f"llm_judge_{d}", None, "llm_judge", False, note) for d in self.dimensions]
        return JudgeResult({d: None for d in self.dimensions}, metrics, warnings)


def _parse_scores(raw: str) -> dict[str, object]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no JSON object in judge reply")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("judge reply is not an object")
    return {str(k).lower(): v for k, v in obj.items()}
