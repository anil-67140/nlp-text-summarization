"""Typed, environment-driven configuration (12-factor style).

Every setting can be overridden with an environment variable prefixed ``DS_``,
e.g. ``DS_MODEL_PATH=/models/flan-t5-small-samsum``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DS_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),  # we deliberately have a field called model_path
    )

    # --- model ---------------------------------------------------------------------------------
    model_path: Path = Path("models/flan-t5-small-samsum")
    task_prefix: str = "Summarize this dialogue: "
    device: str = Field(default="auto", description="'auto', 'cpu' or 'cuda'")

    # --- generation (defaults match the evaluation in the training notebook) -------------------
    max_source_len: int = Field(default=512, ge=16, le=2048)
    max_new_tokens: int = Field(default=96, ge=8, le=512)
    num_beams: int = Field(default=4, ge=1, le=16)
    no_repeat_ngram_size: int = Field(default=3, ge=0, le=10)
    batch_size: int = Field(default=8, ge=1, le=128)
    torch_threads: int | None = Field(
        default=None, ge=1, description="CPU threads (None = torch default)"
    )

    # --- API -----------------------------------------------------------------------------------
    max_input_chars: int = Field(default=20_000, ge=100)
    max_batch_items: int = Field(default=32, ge=1, le=256)
    api_key: SecretStr | None = Field(
        default=None, description="If set, /v1 endpoints require X-API-Key"
    )
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
