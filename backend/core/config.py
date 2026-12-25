"""Application settings, loaded from environment variables and `.env`.

All configuration lives here so that swapping a provider or database is a config change,
never a code change (spec rule 6). Secrets are only ever read from the environment (rule:
never hardcode secrets).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds docker-compose-only variables
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # psycopg 3 driver: the same driver is used later by LangGraph's Postgres checkpointer.
    database_url: str = "postgresql+psycopg://h0:h0@localhost:5433/h0"
    redis_url: str = "redis://localhost:6379/0"

    # Simple shared-secret API auth (enforced on mutating endpoints from Phase 4 onwards).
    api_key: SecretStr = SecretStr("change-me")

    data_dir: Path = Field(default=REPO_ROOT / "data")

    # --- Data ingestion
    # Use the OS certificate store for outbound HTTPS (see backend/core/http.py).
    use_system_certs: bool = True
    # Price sources in priority order; later ones are fallbacks (spec rule 6: swappable).
    # nselib first: it fetches a year per request, jugaad a month per request.
    price_sources: list[str] = Field(default=["nselib", "jugaad", "yfinance"])
    # Politeness delay between requests to NSE's servers (unofficial endpoints).
    nse_request_delay_s: float = 0.5

    # --- LLM (spec section 11). Ollama is the default: local, free, no key.
    llm_provider: Literal["ollama", "groq", "gemini"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    groq_model: str = "llama-3.3-70b-versatile"
    groq_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash"
    # Tried in order when the model above runs out of quota (quotas are per model).
    gemini_fallback_models: list[str] = Field(default=["gemini-3.5-flash-lite"])
    gemini_api_key: SecretStr = SecretStr("")
    llm_cache_enabled: bool = True
    llm_seed: int = 0

    # --- API
    cors_origins: list[str] = Field(default=["http://localhost:5173", "http://localhost:3000"])
    rate_limit_default: str = "120/minute"
    rate_limit_runs: str = "10/minute"  # endpoints that start an expensive run
    # "postgres" persists LangGraph checkpoints (runs survive restarts); "memory" for tests.
    checkpointer: Literal["postgres", "memory"] = "postgres"
    # Global random seed for bootstrap / placebo draws (stored with every result).
    engine_seed: int = 0
    # Wall-clock limit for each sandboxed run of user strategy code (Module B).
    sandbox_timeout_s: float = 120.0
    # When the worker runs its daily cycle (HH:MM, India time; NSE closes at 15:30).
    worker_run_at_ist: str = "16:30"

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def reference_data_dir(self) -> Path:
        return self.data_dir / "reference"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton. Tests can call `get_settings.cache_clear()` after
    changing environment variables."""
    return Settings()
