"""Typed runtime configuration loaded from environment / .env."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for LogPulse."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    logpulse_host: str = "127.0.0.1"
    logpulse_port: int = 8000

    air_gap_mode: bool = False
    use_int8_onnx: bool = True
    onnx_intra_op_threads: int = 2

    anomaly_score_threshold: float = 0.55
    safety_confidence_clamp: float = 0.78
    restart_cooldown_minutes: int = 10

    advisor_timeout_seconds: float = 2.5
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    groq_api_key: str = ""
    gemini_api_key: str = ""

    sqlite_path: Path = ROOT_DIR / "data" / "logpulse.db"
    topology_path: Path = ROOT_DIR / "data" / "topology" / "service_dependencies.yaml"
    runbooks_path: Path = ROOT_DIR / "data" / "runbooks" / "incident_playbooks.yaml"
    models_dir: Path = ROOT_DIR / "models"
    eval_results_path: Path = ROOT_DIR / "data" / "eval_results.json"


settings = Settings()
