"""ML evaluation, metric correctness, calibration, explainability, and leakage tests."""

from __future__ import annotations

import hashlib
import json
import math

import joblib
import numpy as np
import pytest

from healthtrack.config import BACKEND_DIR
from healthtrack.services.predictor import SymptomPredictor
from scripts.train import (
    evaluate_predictions,
    make_grouped_augmentation,
    make_grouped_cv_splits,
    measure_feature_overlap,
    select_calibration_strategy,
    verify_no_leakage,
)

METRICS_PATH = BACKEND_DIR / "models" / "metrics.json"
MODEL_PATH = BACKEND_DIR / "models" / "model.joblib"
SYMPTOMS_PATH = BACKEND_DIR / "data" / "processed" / "symptoms.json"
REPORTS_DIR = BACKEND_DIR / "reports"


def test_metrics_file_contains_complete_dev_and_heldout_metrics() -> None:
    assert METRICS_PATH.is_file()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    split = metrics["split"]
    assert split["source_record_isolation_verified"] is True
    assert split["calibration_source_group_isolation_verified"] is True
    assert isinstance(split["exact_feature_vector_isolation_after_augmentation"], bool)
    for overlap_key in (
        "dev_cv_fit_vs_val_full",
        "dev_cv_fit_vs_val_partial",
        "calibration_fit_vs_val",
        "augmented_dev_vs_heldout_full",
        "augmented_dev_vs_heldout_partial",
    ):
        assert overlap_key in split["augmentation_feature_overlap"]
        assert "overlap_pct" in split["augmentation_feature_overlap"][overlap_key]

    cal_info = metrics["calibration_comparison_dev_cv"]
    assert cal_info["identical_folds_and_inputs_verified"] is True
    assert cal_info["selected_calibration"] == "none"

    selected = metrics["selected_model"]
    dev_partial = metrics["model_comparison_dev_cv"]["with_augmentation"][selected]["cv_partial"][
        "mean"
    ]
    heldout_partial = metrics["heldout_test_evaluation"]["partial"]
    assert (
        "unseen_vectors" in metrics["heldout_test_evaluation"]["partial_unseen_vs_seen_sensitivity"]
    )

    for metric_key in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "top3_accuracy",
        "brier_score",
        "log_loss",
    ):
        assert metric_key in dev_partial
        assert metric_key in heldout_partial

    assert dev_partial["top3_accuracy"] >= 0.90
    assert heldout_partial["top3_accuracy"] >= 0.90
    assert len(metrics["heldout_test_evaluation"]["partial_per_class"]) == 41
    assert len(metrics["heldout_test_evaluation"]["partial_confusion_matrix"]) == 41

    for chart_name in (
        "model_comparison.svg",
        "calibration_reliability.svg",
        "per_class_summary.svg",
        "confusion_matrix.svg",
    ):
        assert (REPORTS_DIR / chart_name).is_file()


def test_evaluate_predictions_deterministic_fixture_exact_math() -> None:
    classes = np.array(["A", "B", "C"], dtype=np.str_)
    y_true = np.array(["A", "B", "C"], dtype=np.str_)
    y_pred = np.array(["A", "A", "C"], dtype=np.str_)
    y_prob = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.6, 0.3, 0.1],
            [0.1, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    res = evaluate_predictions(y_true, y_pred, y_prob, classes)

    # Acc = 2/3; Precitions: A=0.5, B=0.0 (zero_div=0), C=1.0 -> macro=0.5
    # Recalls: A=1.0, B=0.0, C=1.0 -> macro=2/3
    # F1s: A=2/3, B=0.0, C=1.0 -> macro=5/9
    assert res["accuracy"] == round(2 / 3, 4)
    assert res["macro_precision"] == round(0.5, 4)
    assert res["macro_recall"] == round(2 / 3, 4)
    assert res["macro_f1"] == round(5 / 9, 4)
    assert res["top3_accuracy"] == 1.0

    expected_brier = (
        (0.2**2 + 0.1**2 + 0.1**2) + (0.6**2 + 0.7**2 + 0.1**2) + (0.1**2 + 0.2**2 + 0.3**2)
    ) / 3.0
    expected_logloss = -(math.log(0.8) + math.log(0.3) + math.log(0.7)) / 3.0
    assert res["brier_score"] == round(expected_brier, 4)
    assert res["log_loss"] == round(expected_logloss, 4)


def test_artifact_alignment_probabilities_and_fingerprint() -> None:
    bundle = joblib.load(MODEL_PATH)
    symptoms_meta = json.loads(SYMPTOMS_PATH.read_text(encoding="utf-8"))
    expected_ids = [item["id"] for item in symptoms_meta]

    assert bundle["symptom_ids"] == expected_ids
    assert bundle["classes"] == [str(c) for c in bundle["model"].classes_]
    assert bundle["feature_weights"].shape == (len(bundle["classes"]), len(expected_ids))
    assert "random_seed" in bundle["metadata"]
    assert "dataset_sha256" in bundle["metadata"]

    predictor = SymptomPredictor()
    predictor.load(model_path=MODEL_PATH, symptoms_path=SYMPTOMS_PATH)
    expected_sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:16]
    assert predictor.model_version == f"{bundle['metadata']['model_name']}:{expected_sha}"

    # Verify full distribution sums to ~1.0, finite, in [0,1], and top-3 are not normalized to 1.0.
    x = np.zeros((1, len(expected_ids)), dtype=np.int64)
    x[0, expected_ids.index("itching")] = 1
    probs = np.asarray(bundle["model"].predict_proba(x)[0], dtype=np.float64)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(np.sum(probs), 1.0, atol=1e-4)

    single_pred = predictor.predict("itching")
    top3_sum = sum(c.confidence for c in single_pred.conditions[:3])
    assert 0.1 < top3_sum < 0.95
    assert not math.isclose(top3_sum, 1.0, abs_tol=0.05)

    # Deterministic encoding regardless of symptom ordering or duplicates.
    p1 = predictor.predict("itching, skin rash, nodal skin eruptions")
    p2 = predictor.predict("nodal skin eruptions, itching, itching, skin rash")
    assert p1.conditions == p2.conditions


def test_explanations_align_with_positive_model_evidence_and_exclude_negations() -> None:
    predictor = SymptomPredictor()
    predictor.load(model_path=MODEL_PATH, symptoms_path=SYMPTOMS_PATH)

    res = predictor.predict("no high fever, itching, skin rash, nodal skin eruptions, unknown_term")
    top = res.conditions[0]
    assert top.name == "Fungal infection"
    assert "High fever" not in top.explanation
    assert "unknown_term" not in top.explanation
    assert len(top.explanation) == 3

    # Verify leave-one-symptom-out probability drops for the top predicted condition.
    base_conf = top.confidence
    drop_itching = next(
        c.confidence
        for c in predictor.predict("skin rash, nodal skin eruptions").conditions
        if c.name == "Fungal infection"
    )
    assert base_conf >= drop_itching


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


def test_verify_no_leakage_and_grouped_calibration_splits() -> None:
    x_train = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int64)
    x_test_clean = np.array([[0, 0, 1]], dtype=np.int64)
    verify_no_leakage(x_train, x_test_clean)

    x_test_leaked = np.array([[1, 0, 1]], dtype=np.int64)
    with pytest.raises(RuntimeError, match="Data leakage detected"):
        verify_no_leakage(x_train, x_test_leaked)

    # Grouped augmentation preserves source row groups across StratifiedGroupKFold splits.
    x = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 1],
            [0, 1, 0, 1],
        ],
        dtype=np.int64,
    )
    y = np.array(["A", "A", "A", "B", "B", "B"], dtype=np.str_)
    x_aug, y_aug, groups = make_grouped_augmentation(x, y, copies=2, seed=42)
    splits = make_grouped_cv_splits(x_aug, y_aug, groups, n_splits=3)
    assert len(splits) == 3
    for tr_idx, va_idx in splits:
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))


def test_measure_feature_overlap_and_calibration_selection_rule() -> None:
    x_ref = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int64)
    x_eval = np.array([[1, 0, 1], [1, 1, 0], [1, 0, 1]], dtype=np.int64)
    overlap = measure_feature_overlap(x_ref, x_eval)
    assert overlap["matched_eval_rows"] == 2
    assert overlap["total_eval_rows"] == 3
    assert overlap["overlap_pct"] == 66.67
    assert overlap["unique_overlap_vectors"] == 1

    # Retains uncalibrated when sigmoid worsens log_loss, brier_score, and top3_accuracy.
    strategy, _ = select_calibration_strategy(
        {
            "uncalibrated": {
                "cv_partial": {"log_loss": 0.32, "brier_score": 0.15, "top3_accuracy": 0.98}
            },
            "calibrated_sigmoid": {
                "cv_partial": {"log_loss": 0.54, "brier_score": 0.18, "top3_accuracy": 0.97}
            },
        }
    )
    assert strategy == "none"

    # Adopts sigmoid when both log_loss and brier_score improve without top-3 drop.
    strategy_cal, _ = select_calibration_strategy(
        {
            "uncalibrated": {
                "cv_partial": {"log_loss": 0.50, "brier_score": 0.22, "top3_accuracy": 0.96}
            },
            "calibrated_sigmoid": {
                "cv_partial": {"log_loss": 0.35, "brier_score": 0.16, "top3_accuracy": 0.965}
            },
        }
    )
    assert strategy_cal == "sigmoid"
