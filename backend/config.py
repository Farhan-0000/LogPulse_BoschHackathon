"""Typed runtime configuration loaded from `.env` with immutable paths and zero import-time side effects."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ROOT_DIR: Path = PROJECT_ROOT


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    logpulse_host: str = Field(default="127.0.0.1", alias="LOGPULSE_HOST")
    logpulse_port: int = Field(default=8000, alias="LOGPULSE_PORT", ge=1, le=65535)

    air_gap_mode: bool = Field(default=False, alias="AIR_GAP_MODE")

    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen3.5:4b", alias="OLLAMA_MODEL")
    ollama_timeout_seconds: float = Field(default=10.0, alias="OLLAMA_TIMEOUT_SECONDS", gt=0.0)
    ollama_agent_timeout_seconds: float = Field(
        default=25.0, alias="OLLAMA_AGENT_TIMEOUT_SECONDS", gt=0.0
    )

    anomaly_alpha: float = Field(default=0.01, alias="ANOMALY_ALPHA", gt=0.0, lt=1.0)
    safety_confidence_clamp: float = Field(
        default=0.75, alias="SAFETY_CONFIDENCE_CLAMP", ge=0.0, le=1.0
    )
    restart_cooldown_minutes: int = Field(default=10, alias="RESTART_COOLDOWN_MINUTES", ge=0)

    project_root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_slices_dir(self) -> Path:
        return self.data_dir / "raw_slices"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed" / "v2"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "processed" / "logpulse_v2.db"

    @property
    def topology_path(self) -> Path:
        return self.data_dir / "topology" / "service_dependencies.yaml"

    @property
    def runbooks_path(self) -> Path:
        v2 = self.data_dir / "runbooks" / "incident_playbooks_v2.yaml"
        return v2 if v2.exists() else (self.data_dir / "runbooks" / "incident_playbooks.yaml")

    @property
    def runbooks_v2_path(self) -> Path:
        return self.data_dir / "runbooks" / "incident_playbooks_v2.yaml"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models" / "v2"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached immutable runtime settings."""
    return Settings()
