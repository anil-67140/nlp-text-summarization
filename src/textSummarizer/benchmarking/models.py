"""Optional heavy evaluation models (embedder, NLI). All imports are lazy; nothing here runs without torch.
Model ids are caller-supplied: this module does not vouch for any particular checkpoint."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from textSummarizer.core.errors import ConfigurationError


def make_embedder(model_name: str, device: str | None = None) -> Callable[[list[str]], np.ndarray]:
    """sentence-transformers embedder: list[str] -> (n, d) array."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ConfigurationError("Embeddings need: pip install 'textSummarizer[ml]'") from exc
    model = SentenceTransformer(model_name, device=device)

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, convert_to_numpy=True, show_progress_bar=False))

    embed.model_name = model_name  # type: ignore[attr-defined]
    return embed


def entail_index(id2label: dict[int | str, str]) -> int:
    """Index of the entailment class in an NLI model's label map (raises if it cannot be identified)."""
    for k, v in id2label.items():
        if "entail" in str(v).lower():
            return int(k)
    raise ConfigurationError(f"Could not find an 'entailment' label in {dict(id2label)}; pick another NLI model.")


def make_nli(model_name: str, device: str | None = None, max_length: int = 512) -> Callable[[str, str], float]:
    """(premise, hypothesis) -> P(entailment) from a sequence-pair NLI classifier."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ConfigurationError("NLI needs: pip install 'textSummarizer[ml]'") from exc
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev).eval()
    idx = entail_index(model.config.id2label)

    def nli(premise: str, hypothesis: str) -> float:
        enc = tok(premise, hypothesis, truncation="only_first", max_length=max_length, return_tensors="pt").to(dev)
        with torch.inference_mode():
            probs = torch.softmax(model(**enc).logits, dim=-1)[0]
        return float(probs[idx])

    nli.model_name = model_name  # type: ignore[attr-defined]
    return nli
