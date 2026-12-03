"""Configuration from environment variables (see .env.example).

Secrets are `SecretStr`, so they never appear in logs or reprs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["none", "anthropic", "openai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"

    # Storage
    database_url: str = "sqlite:///.decisense/metadata.db"
    storage_root: Path = Path(".decisense/objects")
    max_upload_mb: int = Field(default=50, ge=1)
    max_rows: int = Field(default=2_000_000, ge=1)
    max_columns: int = Field(default=200, ge=1)
    sample_data_dir: Path = Path("data/sample")

    # LLM
    llm_provider: LLMProviderName = "none"
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    llm_fallback_provider: LLMProviderName = "none"
    llm_fallback_model: str = ""
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # Tools / orchestration
    tool_transport: Literal["mcp", "inprocess"] = "mcp"
    tool_timeout_seconds: float = Field(default=30, gt=0)
    duckdb_memory_limit: str = Field(default="2GB", pattern=r"^\d+(\.\d+)?\s?(KB|MB|GB|TB)$")
    max_tool_calls: int = Field(default=24, ge=1)
    max_critic_loops: int = Field(default=2, ge=0)
    max_concurrent_analyses: int = Field(default=2, ge=1)
    run_analyses_inline: bool = False  # run in the request instead of in the background

    # API
    api_key: SecretStr = SecretStr("")
    cors_origins: str = "http://localhost:3000"
    # Per client address, in any rolling hour; 0 = no limit. Set on a public deployment.
    rate_limit_analyses_per_hour: int = Field(default=0, ge=0)
    rate_limit_datasets_per_hour: int = Field(default=0, ge=0)

    # Phase 2 (unused in the MVP)
    research_provider: str = ""
    research_api_key: SecretStr = SecretStr("")

    # Observability
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    otel_endpoint: str = ""

    @field_validator("llm_provider", "llm_fallback_provider", mode="before")
    @classmethod
    def _empty_provider_means_none(cls, value: object) -> object:
        return "none" if value in ("", None) else value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def database_kind(self) -> str:
        return self.database_url.split(":", 1)[0].split("+", 1)[0]
