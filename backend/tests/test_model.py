"""Model sanity, metrics threshold, and zero-leakage tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from healthtrack.config import BACKEND_DIR
from healthtrack.services.predictor import SymptomPredictor
from scripts.train import verify_no_leakage

METRICS_PATH = BACKEND_DIR / "models" / "metrics.json"
MODEL_PATH = BACKEND_DIR / "models" / "model.joblib"
SYMPTOMS_PATH = BACKEND_DIR / "data" / "processed" / "symptoms.json"


def test_metrics_file_exists_and_meets_partial_threshold() -> None:
    assert METRICS_PATH.is_file()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    assert metrics["split"]["zero_leakage_verified"] is True
    selected = metrics["selected_model"]
    partial_top3 = metrics["model_comparison"]["with_augmentation"][selected]["holdout_partial"][
        "top3_accuracy"
    ]
    calibrated_partial_top3 = metrics["calibration_comparison"]["calibrated_sigmoid"]["partial"][
        "top3_accuracy"
    ]

    assert partial_top3 >= 0.90
    assert calibrated_partial_top3 >= 0.90


@pytest.mark.parametrize(
    ("symptoms", "expected_condition"),
    [
        ("itching, skin rash, nodal skin eruptions", "Fungal infection"),
        ("continuous sneezing, shivering, chills", "Allergy"),
        ("burning micturition, bladder discomfort, foul smell of urine", "Urinary tract infection"),
    ],
)
def test_model_sanity_cases_rank_expected_in_top3(symptoms: str, expected_condition: str) -> None:
    predictor = SymptomPredictor()
    predictor.load(model_path=MODEL_PATH, symptoms_path=SYMPTOMS_PATH)
    result = predictor.predict(symptoms)

    top3_names = [cond.name for cond in result.conditions[:3]]
    assert expected_condition in top3_names


def test_verify_no_leakage_detects_identical_rows() -> None:
    x_train = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int64)
    x_test_clean = np.array([[0, 0, 1]], dtype=np.int64)
    verify_no_leakage(x_train, x_test_clean)

    x_test_leaked = np.array([[1, 0, 1]], dtype=np.int64)
    with pytest.raises(RuntimeError, match="Data leakage detected"):
        verify_no_leakage(x_train, x_test_leaked)
