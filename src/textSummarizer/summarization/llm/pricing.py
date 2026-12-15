"""Per-model price table. Prices are NEVER invented: the YAML ships with null entries and an unknown
price is reported as unknown (None), not as zero."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from textSummarizer.core.errors import ConfigurationError

_DEFAULT_REL = Path("configs") / "llm_prices.yaml"


def default_prices_path() -> Path:
    cwd = Path.cwd() / _DEFAULT_REL
    if cwd.exists():
        return cwd
    return Path(__file__).resolve().parents[4] / _DEFAULT_REL


@lru_cache(maxsize=8)
def _load(path_str: str) -> dict[str, tuple[float | None, float | None]]:
    path = Path(path_str)
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid price table {path}: {exc}") from exc
    out: dict[str, tuple[float | None, float | None]] = {}
    for key, entry in (data.get("models") or {}).items():
        entry = entry or {}
        vals: list[float | None] = []
        for field in ("input_per_1m", "output_per_1m"):
            v = entry.get(field)
            if v is not None and (not isinstance(v, (int, float)) or v < 0):
                raise ConfigurationError(f"Price '{key}.{field}' must be a non-negative number or null.")
            vals.append(None if v is None else float(v))
        out[str(key)] = (vals[0], vals[1])
    return out


def load_prices(path: str | Path | None = None) -> dict[str, tuple[float | None, float | None]]:
    """{model_key: (usd_per_1m_input, usd_per_1m_output)}; either may be None (unknown)."""
    return dict(_load(str(Path(path) if path else default_prices_path())))


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    provider: str | None = None,
    prices: dict[str, tuple[float | None, float | None]] | None = None,
    path: str | Path | None = None,
) -> float | None:
    """USD estimate, or None when the model's price is unknown. Looks up `provider/model` then `model`."""
    table = prices if prices is not None else load_prices(path)
    entry = None
    if provider:
        entry = table.get(f"{provider}/{model}")
    if entry is None:
        entry = table.get(model)
    if entry is None or entry[0] is None or entry[1] is None:
        return None
    return (input_tokens * entry[0] + output_tokens * entry[1]) / 1_000_000
