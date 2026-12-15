import json

import httpx

from textSummarizer.core.types import UsageStats


class FakeGen:
    """Deterministic ChunkGenerator: 'summarizes' by keeping the first few words. Records every call."""

    name, model, category = "fake", "fake-model", "abstractive"
    cost_known = True

    def __init__(self, max_input_tokens=60, keep=4, ratio=None):
        self.max_input_tokens, self.keep, self.ratio, self.calls = max_input_tokens, keep, ratio, []

    def count_tokens(self, text):
        return len(text.split())

    def __call__(self, text, options, stage="single", previous_summary=None):
        n = self.count_tokens(text) + (self.count_tokens(previous_summary) if previous_summary else 0)
        assert n <= self.max_input_tokens, f"call of {n} tokens exceeds {self.max_input_tokens}"
        self.calls.append((stage, text, previous_summary))
        keep = max(1, int(len(text.split()) * self.ratio)) if self.ratio else self.keep
        out = " ".join(text.split()[:keep]) or "x"
        return out, UsageStats(input_tokens=n, output_tokens=len(out.split()), calls=1)


def make_text(n_sentences=60):
    return " ".join(f"Sentence{i} covers topic{i % 5} with detail{i} for the report." for i in range(n_sentences))


def openai_reply(text, pt=10, ct=5):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


class Recorder:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, request: httpx.Request):
        self.requests.append(request)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, httpx.Response):
            return r
        return httpx.Response(200, json=openai_reply(r) if isinstance(r, str) else r)

    @property
    def bodies(self):
        return [json.loads(r.content) for r in self.requests]
