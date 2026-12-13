from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max"]
PersistenceBackend = Literal["memory", "sqlite"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCOUT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "SCOUT_ANTHROPIC_API_KEY"),
    )
    adzuna_app_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ADZUNA_APP_ID", "SCOUT_ADZUNA_APP_ID"),
    )
    adzuna_app_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ADZUNA_APP_KEY", "SCOUT_ADZUNA_APP_KEY"),
    )

    primary_model: str = "claude-opus-5-5"
    fallback_model: str = "claude-sonnet-5-5"
    reasoning_effort: ReasoningEffort = "medium"
    extraction_effort: ReasoningEffort = "low"
    server_side_fallbacks: bool = True
    llm_timeout_seconds: float = Field(default=180.0, gt=0)
    llm_sdk_retries: int = Field(default=2, ge=0)
    llm_parse_attempts: int = Field(default=2, ge=1)
    llm_max_output_tokens: int = Field(default=16000, ge=1024)

    adzuna_base_url: str = "https://api.adzuna.com/v1/api/jobs"
    adzuna_timeout_seconds: float = Field(default=20.0, gt=0)
    adzuna_max_attempts: int = Field(default=4, ge=1)
    adzuna_requests_per_minute: int = Field(default=20, ge=1)
    adzuna_results_per_page: int = Field(default=50, ge=1, le=50)

    fx_base_url: str = "https://api.frankfurter.dev/v1"
    fx_timeout_seconds: float = Field(default=10.0, gt=0)

    max_pages_per_query: int = Field(default=4, ge=1)
    max_tool_calls_per_turn: int = Field(default=6, ge=1)
    max_search_turns: int = Field(default=3, ge=1)
    max_broaden_retries: int = Field(default=2, ge=0)
    max_clarification_rounds: int = Field(default=2, ge=1)
    max_plan_revisions: int = Field(default=2, ge=0)
    min_relevant_postings: int = Field(default=25, ge=1)
    default_target_postings: int = Field(default=150, ge=10)
    max_target_postings: int = Field(default=400, ge=10)
    max_analysed_postings: int = Field(default=400, ge=10)
    analysis_batch_size: int = Field(default=50, ge=5)
    default_max_days_old: int = Field(default=30, ge=1, le=365)

    persistence: PersistenceBackend = "sqlite"
    data_dir: Path = Path(".scout")
    default_user_id: str = "default"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
