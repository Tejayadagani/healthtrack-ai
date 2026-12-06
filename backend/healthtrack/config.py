"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Runtime settings for HealthTrack AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "HealthTrack AI"
    environment: str = "development"
    log_level: str = "INFO"

    cors_origins: str = "http://localhost:5173"

    model_path: str = str(BACKEND_DIR / "models" / "model.joblib")
    metrics_path: str = str(BACKEND_DIR / "models" / "metrics.json")
    symptoms_path: str = str(BACKEND_DIR / "data" / "processed" / "symptoms.json")
    database_url: str = f"sqlite:///{BACKEND_DIR / 'healthtrack.db'}"
    frontend_dist_dir: str = str(REPO_DIR / "frontend" / "dist")

    rate_limit_predict: str = "30/minute"

    session_secret: str = ""
    session_ttl_seconds: int = 604800
    cookie_secure: bool | None = None

    enable_ai_summary: bool = False
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve relative paths against backend directory."""
        path = Path(raw_path)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()
