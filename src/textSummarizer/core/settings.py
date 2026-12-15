"""Central configuration. Everything comes from environment variables (prefix SUMMARIZER_)
or an optional .env file. Secrets are SecretStr and never logged. Nothing is hard-coded."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SUMMARIZER_", env_file=".env", extra="ignore")

    # --- paths ---
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    cache_dir: Path = Path(".cache/summarizer")

    # --- upload / ingestion limits ---
    max_upload_mb: int = 25
    max_pages: int = 500
    max_extracted_chars: int = 3_000_000
    max_files_per_request: int = 20
    max_text_chars: int = 2_000_000
    retention_hours: int = 24

    # --- network safety ---
    fetch_timeout_s: float = 10.0
    fetch_max_bytes: int = 5_000_000
    fetch_max_redirects: int = 3
    respect_robots_txt: bool = True
    user_agent: str = "TextSummarizerBot/1.0 (+respects robots.txt)"

    # --- privacy: external providers are OFF unless explicitly enabled AND consented per request ---
    allow_external_providers: bool = False

    # --- LLM providers (OpenAI-compatible) ---
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434/v1"
    hf_token: SecretStr | None = None
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3
    llm_requests_per_minute: int = 30

    # --- API ---
    api_keys: list[SecretStr] = Field(default_factory=list)  # empty => auth disabled (dev only)
    api_rate_limit_per_minute: int = 60
    cors_origins: list[str] = Field(default_factory=list)
    log_level: str = "INFO"
    log_json: bool = True

    # --- tracking ---
    mlflow_tracking_uri: str = "file:./experiments/mlruns"
    log_document_content: bool = False  # never log source text unless explicitly enabled


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
