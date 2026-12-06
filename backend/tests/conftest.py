"""Shared pytest fixtures for HealthTrack AI tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from healthtrack.api import limiter
from healthtrack.config import BACKEND_DIR, Settings
from healthtrack.main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated test settings pointing to a temporary SQLite database."""
    db_path = tmp_path / "test_healthtrack.db"
    return Settings(
        environment="test",
        database_url=f"sqlite:///{db_path}",
        model_path=str(BACKEND_DIR / "models" / "model.joblib"),
        metrics_path=str(BACKEND_DIR / "models" / "metrics.json"),
        symptoms_path=str(BACKEND_DIR / "data" / "processed" / "symptoms.json"),
        frontend_dist_dir=str(tmp_path / "nonexistent_dist"),
    )


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Yield a FastAPI TestClient with lifespan initialized and rate limiter reset."""
    limiter.reset()
    app = create_app(test_settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
