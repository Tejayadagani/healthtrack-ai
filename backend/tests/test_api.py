"""API integration and failure-path tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from healthtrack.exceptions import PREDICTION_UNAVAILABLE_MESSAGE, NoPredictionError
from healthtrack.services.predictor import SymptomPredictor


def test_health_and_symptoms_endpoints(client: TestClient) -> None:
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["model_loaded"] is True
    assert health_data["symptom_count"] > 100

    # Security headers present on responses.
    assert health_resp.headers["x-content-type-options"] == "nosniff"
    assert health_resp.headers["x-frame-options"] == "DENY"
    assert "content-security-policy" in health_resp.headers

    symptoms_resp = client.get("/api/symptoms")
    assert symptoms_resp.status_code == 200
    symptoms = symptoms_resp.json()
    assert len(symptoms) == health_data["symptom_count"]
    assert {"id": "high_fever", "display_name": "High fever"} in symptoms


@pytest.mark.parametrize("bad_input", ["", "   ", ",,,", " , , "])
def test_predict_empty_input_returns_exact_message(client: TestClient, bad_input: str) -> None:
    resp = client.post("/api/predict", json={"symptoms": bad_input})
    assert resp.status_code == 422
    assert resp.json()["detail"] == "Please enter at least one symptom"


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


def test_predict_missing_model_returns_exact_failure_message(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client.app.state.predictor, "_model", None)  # type: ignore[attr-defined]
    resp = client.post("/api/predict", json={"symptoms": "fever, cough"})
    assert resp.status_code == 503
    assert resp.json() == {
        "detail": PREDICTION_UNAVAILABLE_MESSAGE,
        "error_code": "prediction_unavailable",
    }


def test_predict_unrecognised_symptoms_returns_exact_failure_message(client: TestClient) -> None:
    resp = client.post("/api/predict", json={"symptoms": "qwerty_not_a_symptom"})
    assert resp.status_code == 503
    assert resp.json() == {
        "detail": PREDICTION_UNAVAILABLE_MESSAGE,
        "error_code": "prediction_unavailable",
    }


def test_predict_unexpected_exception_returns_safe_message(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise NoPredictionError(PREDICTION_UNAVAILABLE_MESSAGE)

    monkeypatch.setattr(SymptomPredictor, "predict", boom)
    resp = client.post("/api/predict", json={"symptoms": "fever"})
    assert resp.status_code == 503
    assert resp.json() == {
        "detail": PREDICTION_UNAVAILABLE_MESSAGE,
        "error_code": "prediction_unavailable",
    }

    def unexpected_boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("sensitive internal trace")

    monkeypatch.setattr(SymptomPredictor, "predict", unexpected_boom)
    resp2 = client.post("/api/predict", json={"symptoms": "fever"})
    assert resp2.status_code == 503
    assert resp2.json() == {
        "detail": PREDICTION_UNAVAILABLE_MESSAGE,
        "error_code": "prediction_unavailable",
    }
    assert "sensitive internal trace" not in resp2.text


def test_predict_negation_and_save_consistency(client: TestClient) -> None:
    # Negated-only input returns exact prediction_unavailable message and cannot be saved.
    neg_resp = client.post("/api/predict", json={"symptoms": "without chest pain"})
    assert neg_resp.status_code == 503
    assert neg_resp.json()["detail"] == PREDICTION_UNAVAILABLE_MESSAGE
    assert "hint" in neg_resp.json()

    save_neg = client.post("/api/results", json={"symptoms_input": "without chest pain"})
    assert save_neg.status_code == 503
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
