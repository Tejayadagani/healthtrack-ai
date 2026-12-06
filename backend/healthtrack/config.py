"""Application configuration loaded from environment variables and root .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from limits import parse_many
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Runtime settings for HealthTrack AI."""

    model_config = SettingsConfigDict(
        env_file=(str(REPO_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "HealthTrack AI"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    cors_origins: str = "http://localhost:5173"

    model_path: str = str(BACKEND_DIR / "models" / "model.joblib")
    metrics_path: str = str(BACKEND_DIR / "models" / "metrics.json")
    symptoms_path: str = str(BACKEND_DIR / "data" / "processed" / "symptoms.json")
    database_url: str = f"sqlite:///{BACKEND_DIR / 'healthtrack.db'}"
    frontend_dist_dir: str = str(REPO_DIR / "frontend" / "dist")

    rate_limit_predict: str = "30/minute"

    session_secret: str = ""
    session_ttl_seconds: int = Field(default=604800, gt=0)
    cookie_secure: bool | None = None

    enable_ai_summary: bool = False
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"

    @field_validator("rate_limit_predict")
    @classmethod
    def validate_rate_limit(cls, value: str) -> str:
        """Verify rate_limit_predict parses as a valid SlowAPI/limits expression."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("rate_limit_predict cannot be empty")
        try:
            parse_many(cleaned)
        except Exception as exc:
            raise ValueError(f"Invalid rate_limit_predict expression: {value!r}") from exc
        return cleaned

    @model_validator(mode="after")
    def validate_production_secret(self) -> Settings:
        """Require a persistent SESSION_SECRET when running in production mode."""
        if self.environment == "production" and not self.session_secret.strip():
            raise ValueError("SESSION_SECRET must be set when ENVIRONMENT=production")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve relative paths against backend directory."""
        path = Path(raw_path)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()
