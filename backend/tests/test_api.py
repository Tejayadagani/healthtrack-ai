"""API integration, validation, rate-limit, configuration, and failure-path tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from healthtrack.api import limiter
from healthtrack.config import BACKEND_DIR, Settings
from healthtrack.db.repositories import SavedResultRepository
from healthtrack.exceptions import (
    EMPTY_SYMPTOMS_MESSAGE,
    PREDICTION_UNAVAILABLE_MESSAGE,
    PredictionFailedError,
)
from healthtrack.main import create_app
from healthtrack.services.predictor import SymptomPredictor


def test_health_and_symptoms_endpoints(client: TestClient) -> None:
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["model_loaded"] is True
    assert health_data["symptom_count"] > 100

    assert health_resp.headers["x-content-type-options"] == "nosniff"
    assert health_resp.headers["x-frame-options"] == "DENY"
    assert "content-security-policy" in health_resp.headers

    symptoms_resp = client.get("/api/symptoms")
    assert symptoms_resp.status_code == 200
    symptoms = symptoms_resp.json()
    assert len(symptoms) == health_data["symptom_count"]
    assert {"id": "high_fever", "display_name": "High fever"} in symptoms


@pytest.mark.parametrize("bad_input", ["", "   ", ",,,", " , , ", []])
def test_predict_empty_input_returns_422_exact_message(
    client: TestClient,
    bad_input: str | list[str],
) -> None:
    resp = client.post("/api/predict", json={"symptoms": bad_input})
    assert resp.status_code == 422
    assert resp.json() == {
        "detail": EMPTY_SYMPTOMS_MESSAGE,
        "error_code": "empty_symptoms",
    }


def test_predict_missing_symptoms_field_returns_exact_message(client: TestClient) -> None:
    resp = client.post("/api/predict", json={})
    assert resp.status_code == 422
    assert resp.json() == {
        "detail": EMPTY_SYMPTOMS_MESSAGE,
        "error_code": "empty_symptoms",
    }


def test_predict_malformed_json_and_missing_body_return_422(client: TestClient) -> None:
    bad_json = client.post(
        "/api/predict",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 422
    assert bad_json.json()["error_code"] == "invalid_json"
    assert bad_json.json()["detail"] != EMPTY_SYMPTOMS_MESSAGE

    missing_body = client.post(
        "/api/predict",
        content=b"",
        headers={"Content-Type": "application/json"},
    )
    assert missing_body.status_code == 422
    assert missing_body.json()["error_code"] == "missing_body"
    assert missing_body.json()["detail"] != EMPTY_SYMPTOMS_MESSAGE


@pytest.mark.parametrize(
    "wrong_type",
    [None, 12345, True, {"symptom": "fever"}, ["fever", 42]],
)
def test_predict_wrong_symptom_types_return_422_type_error(
    client: TestClient,
    wrong_type: object,
) -> None:
    resp = client.post("/api/predict", json={"symptoms": wrong_type})
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "invalid_symptom_type"
    assert resp.json()["detail"] != EMPTY_SYMPTOMS_MESSAGE


def test_predict_length_and_count_limits_return_422(client: TestClient) -> None:
    too_long = client.post("/api/predict", json={"symptoms": "fever, " * 90})
    assert too_long.status_code == 422
    assert too_long.json()["error_code"] == "input_too_long"

    too_many = client.post("/api/predict", json={"symptoms": ["fever"] * 21})
    assert too_many.status_code == 422
    assert too_many.json()["error_code"] == "input_too_long"


def test_predict_valid_input_returns_conditions_and_unrecognised(client: TestClient) -> None:
    resp = client.post(
        "/api/predict",
        json={"symptoms": "itching, skin rash, nodal skin eruptions, mystery_symptom"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["conditions"]) >= 3
    assert data["unrecognised"] == ["mystery_symptom"]
    assert data["urgent"] is False
    assert "not medical advice" in data["disclaimer"].lower()


@pytest.mark.parametrize(
    "unpredictable_input",
    [
        "qwerty_not_a_symptom",
        "without chest pain",
        "not sure if fever",
    ],
)
def test_predict_input_failures_return_422_exact_failure_message(
    client: TestClient,
    unpredictable_input: str,
) -> None:
    # Input-level failures (unrecognised, negated-only, ambiguous-only) return 422, not 503.
    resp = client.post("/api/predict", json={"symptoms": unpredictable_input})
    assert resp.status_code == 422
    body = resp.json()
    assert body["detail"] == PREDICTION_UNAVAILABLE_MESSAGE
    assert body["error_code"] == "prediction_unavailable"


def test_predict_missing_and_corrupted_model_return_503(
    tmp_path: Path,
) -> None:
    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_bytes(b"corrupted-not-joblib")

    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'corrupt.db'}",
        model_path=str(corrupt_path),
        metrics_path=str(BACKEND_DIR / "models" / "metrics.json"),
        symptoms_path=str(BACKEND_DIR / "data" / "processed" / "symptoms.json"),
        frontend_dist_dir=str(tmp_path / "no_dist"),
    )
    limiter.reset()
    with TestClient(create_app(settings), raise_server_exceptions=False) as corrupt_client:
        health = corrupt_client.get("/api/health").json()
        assert health["status"] == "degraded"
        assert health["model_loaded"] is False

        resp = corrupt_client.post("/api/predict", json={"symptoms": "fever, cough"})
        assert resp.status_code == 503
        assert resp.json() == {
            "detail": PREDICTION_UNAVAILABLE_MESSAGE,
            "error_code": "prediction_unavailable",
        }

        save_resp = corrupt_client.post("/api/results", json={"symptoms_input": "fever, cough"})
        assert save_resp.status_code == 503


def test_predict_unexpected_exception_returns_500_without_trace(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def inference_boom(*_args: object, **_kwargs: object) -> None:
        raise PredictionFailedError(PREDICTION_UNAVAILABLE_MESSAGE)

    monkeypatch.setattr(SymptomPredictor, "predict", inference_boom)
    resp = client.post("/api/predict", json={"symptoms": "fever"})
    assert resp.status_code == 500
    assert resp.json() == {
        "detail": PREDICTION_UNAVAILABLE_MESSAGE,
        "error_code": "prediction_unavailable",
    }

    def unexpected_boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("sensitive internal trace")

    monkeypatch.setattr(SymptomPredictor, "predict", unexpected_boom)
    resp2 = client.post("/api/predict", json={"symptoms": "fever"})
    assert resp2.status_code == 500
    assert resp2.json() == {
        "detail": PREDICTION_UNAVAILABLE_MESSAGE,
        "error_code": "prediction_unavailable",
    }
    assert "sensitive internal trace" not in resp2.text


def test_database_error_returns_500_without_raw_sql_details(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def db_boom(*_args: object, **_kwargs: object) -> None:
        raise SQLAlchemyError("sqlite internal path /secret/file.db locked")

    monkeypatch.setattr(SavedResultRepository, "list_all", db_boom)
    # Trigger existing session first so list_all is queried.
    client.post("/api/results", json={"symptoms_input": "itching"})
    resp = client.get("/api/results")
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Database request failed", "error_code": "database_error"}
    assert "/secret/file.db" not in resp.text


def test_predict_negation_and_save_consistency(client: TestClient) -> None:
    # Negated-only input returns 422 prediction_unavailable and cannot be saved.
    neg_resp = client.post("/api/predict", json={"symptoms": "without chest pain"})
    assert neg_resp.status_code == 422
    assert neg_resp.json()["detail"] == PREDICTION_UNAVAILABLE_MESSAGE
    assert "hint" in neg_resp.json()

    save_neg = client.post("/api/results", json={"symptoms_input": "without chest pain"})
    assert save_neg.status_code == 422
    assert client.get("/api/results").json() == []

    # Mixed negation + positive red flag ("no chest pain but shortness of breath").
    mixed = client.post(
        "/api/predict",
        json={"symptoms": "no chest pain but shortness of breath"},
    )
    assert mixed.status_code == 200
    mixed_data = mixed.json()
    assert mixed_data["urgent"] is True
    assert mixed_data["negated"] == ["chest pain"]

    # Body ache maps cleanly to Muscle pain, consistent between predict and save.
    body_ache = client.post("/api/predict", json={"symptoms": "fever, cough, body ache"})
    assert body_ache.status_code == 200
    body_data = body_ache.json()
    assert body_data["unrecognised"] == []

    saved = client.post(
        "/api/results",
        json={
            "symptoms_input": "fever, cough, body ache",
            "model_version": body_data["model_version"],
        },
    )
    assert saved.status_code == 201
    assert saved.json()["conditions"] == body_data["conditions"]
    assert saved.json()["urgent"] == body_data["urgent"]


def test_configurable_rate_limit_enforces_429_with_retry_after(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        rate_limit_predict="2/minute",
        database_url=f"sqlite:///{tmp_path / 'ratelimit.db'}",
        model_path=str(BACKEND_DIR / "models" / "model.joblib"),
        metrics_path=str(BACKEND_DIR / "models" / "metrics.json"),
        symptoms_path=str(BACKEND_DIR / "data" / "processed" / "symptoms.json"),
        frontend_dist_dir=str(tmp_path / "no_dist"),
    )
    limiter.reset()
    with TestClient(create_app(settings), raise_server_exceptions=False) as rl_client:
        assert rl_client.get("/api/health").status_code == 200
        assert rl_client.post("/api/predict", json={"symptoms": "itching"}).status_code == 200
        assert rl_client.post("/api/predict", json={"symptoms": "itching"}).status_code == 200

        # Untrusted X-Forwarded-For header does not bypass client-host rate limit.
        third = rl_client.post(
            "/api/predict",
            json={"symptoms": "itching"},
            headers={"X-Forwarded-For": "203.0.113.99"},
        )
        assert third.status_code == 429
        assert third.json()["error_code"] == "rate_limited"
        assert int(third.headers["retry-after"]) >= 1

        # Health endpoint remains available when /api/predict is rate-limited.
        assert rl_client.get("/api/health").status_code == 200
    limiter.reset()


def test_settings_validation_and_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("RATE_LIMIT_PREDICT=12/minute\n", encoding="utf-8")

    # Root/explicit .env is loaded, and OS env vars override .env values.
    loaded = Settings(_env_file=str(env_file))  # type: ignore[call-arg]
    assert loaded.rate_limit_predict == "12/minute"

    monkeypatch.setenv("RATE_LIMIT_PREDICT", "45/minute")
    overridden = Settings(_env_file=str(env_file))  # type: ignore[call-arg]
    assert overridden.rate_limit_predict == "45/minute"

    with pytest.raises(ValidationError):
        Settings(rate_limit_predict="invalid_expression")

    with pytest.raises(ValidationError):
        Settings(environment="production", session_secret="")


def test_corrupted_model_metadata_marks_predictor_unloaded(tmp_path: Path) -> None:
    bad_bundle = {"model": object(), "symptom_ids": ["itching"], "classes": ["A", "B"]}
    bad_path = tmp_path / "bad_meta.joblib"
    joblib.dump(bad_bundle, bad_path)

    predictor = SymptomPredictor()
    predictor.load(bad_path)
    assert predictor.is_loaded is False
