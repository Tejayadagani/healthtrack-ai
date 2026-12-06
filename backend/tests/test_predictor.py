"""Tests for SymptomPredictor, explainer, negation safety, and red-flag detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from healthtrack.config import BACKEND_DIR
from healthtrack.exceptions import (
    PREDICTION_UNAVAILABLE_MESSAGE,
    ModelNotLoadedError,
    NoPredictionError,
    PredictionFailedError,
)
from healthtrack.services.predictor import SymptomPredictor


@pytest.fixture
def loaded_predictor() -> SymptomPredictor:
    predictor = SymptomPredictor()
    predictor.load(
        model_path=BACKEND_DIR / "models" / "model.joblib",
        symptoms_path=BACKEND_DIR / "data" / "processed" / "symptoms.json",
    )
    return predictor


def test_predictor_returns_sorted_valid_probabilities(loaded_predictor: SymptomPredictor) -> None:
    result = loaded_predictor.predict("itching, skin rash, nodal skin eruptions")

    assert len(result.conditions) >= 3
    assert result.urgent is False
    confidences = [c.confidence for c in result.conditions]
    assert all(0.0 <= score <= 1.0 for score in confidences)
    assert confidences == sorted(confidences, reverse=True)
    assert 0.85 <= sum(confidences) <= 1.01
    assert len(result.conditions[0].explanation) > 0


@pytest.mark.parametrize(
    "urgent_input",
    [
        "chest pain, sweating",
        "breathlessness, cough",
        "weakness of one side, headache",
        "loss of consciousness",
        "severe headache and vomiting",
        "no chest pain but shortness of breath",
        "no fever, chest pain",
    ],
)
def test_red_flags_trigger_urgent_flag(
    loaded_predictor: SymptomPredictor,
    urgent_input: str,
) -> None:
    result = loaded_predictor.predict(urgent_input)
    assert result.urgent is True


def test_negated_red_flags_do_not_trigger_urgent_warning(
    loaded_predictor: SymptomPredictor,
) -> None:
    with pytest.raises(NoPredictionError) as exc_info:
        loaded_predictor.predict("no chest pain")
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE

    # Mixed: negated chest pain + positive cough should predict without urgent=True.
    result = loaded_predictor.predict("no chest pain, cough")
    assert result.urgent is False
    assert result.negated == ["chest pain"]
    assert "Chest pain" not in result.conditions[0].explanation


def test_negated_fever_plus_cough_excludes_high_fever(
    loaded_predictor: SymptomPredictor,
) -> None:
    result = loaded_predictor.predict("no high fever, cough")
    assert result.negated == ["high fever"]
    for cond in result.conditions:
        assert "High fever" not in cond.explanation


def test_missing_model_raises_model_not_loaded_error(tmp_path: Path) -> None:
    predictor = SymptomPredictor()
    predictor.load(model_path=tmp_path / "does_not_exist.joblib")
    assert predictor.is_loaded is False

    with pytest.raises(ModelNotLoadedError) as exc_info:
        predictor.predict("fever, cough")
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE


def test_classifier_runtime_error_raises_prediction_failed_error(
    loaded_predictor: SymptomPredictor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_proba(_x: object) -> object:
        raise ValueError("unexpected numpy error")

    monkeypatch.setattr(loaded_predictor._model, "predict_proba", broken_proba)
    with pytest.raises(PredictionFailedError) as exc_info:
        loaded_predictor.predict("itching, skin rash")
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE
