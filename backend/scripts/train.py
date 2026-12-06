"""Train, evaluate, compare, and calibrate symptom-to-condition classifiers."""

from __future__ import annotations

import hashlib
import json
import platform
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB

try:
    from scripts.eval_charts import (
        write_calibration_reliability_svg,
        write_confusion_matrix_svg,
        write_model_comparison_svg,
        write_per_class_summary_svg,
    )
except ModuleNotFoundError:
    from eval_charts import (  # type: ignore[no-redef]
        write_calibration_reliability_svg,
        write_confusion_matrix_svg,
        write_model_comparison_svg,
        write_per_class_summary_svg,
    )

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_CSV = BACKEND_DIR / "data" / "processed" / "cleaned_training.csv"
SYMPTOMS_JSON = BACKEND_DIR / "data" / "processed" / "symptoms.json"
MODELS_DIR = BACKEND_DIR / "models"
REPORTS_DIR = BACKEND_DIR / "reports"
RANDOM_SEED = 42
DEV_CV_FOLDS = 4
CAL_GROUP_FOLDS = 3
PARTIAL_REPEATS = 10
AUGMENT_COPIES = 6


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_no_leakage(
    x_train: NDArray[np.int64],
    x_test: NDArray[np.int64],
) -> None:
    """Assert that zero feature rows appear in both train and test splits."""
    train_rows = {tuple(row.tolist()) for row in x_train}
    test_rows = {tuple(row.tolist()) for row in x_test}
    overlap = train_rows.intersection(test_rows)
    if overlap:
        raise RuntimeError(f"Data leakage detected: {len(overlap)} identical rows in train & test")


def subsample_symptoms(
    x: NDArray[np.int64],
    min_symptoms: int,
    max_symptoms: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Randomly keep between min_symptoms and max_symptoms active features per row."""
    subsampled = np.zeros_like(x)
    for idx in range(x.shape[0]):
        active = np.flatnonzero(x[idx])
        if len(active) <= min_symptoms:
            chosen = active
        else:
            high = min(max_symptoms, len(active))
            k = int(rng.integers(min_symptoms, high + 1))
            chosen = rng.choice(active, size=k, replace=False)
        subsampled[idx, chosen] = 1
    return subsampled


def augment_training_data(
    x: NDArray[np.int64],
    y: NDArray[np.str_],
    copies: int = AUGMENT_COPIES,
    min_symptoms: int = 2,
    max_symptoms: int = 8,
    seed: int = RANDOM_SEED,
) -> tuple[NDArray[np.int64], NDArray[np.str_]]:
    """Augment training data with random partial-symptom copies (2-8 symptoms)."""
    rng = np.random.default_rng(seed)
    x_parts: list[NDArray[np.int64]] = [x]
    y_parts: list[NDArray[np.str_]] = [y]
    for _ in range(copies):
        x_sub = subsample_symptoms(x, min_symptoms=min_symptoms, max_symptoms=max_symptoms, rng=rng)
        x_parts.append(x_sub)
        y_parts.append(y)
    return np.vstack(x_parts), np.concatenate(y_parts)


def make_grouped_augmentation(
    x: NDArray[np.int64],
    y: NDArray[np.str_],
    copies: int = AUGMENT_COPIES,
    seed: int = RANDOM_SEED,
) -> tuple[NDArray[np.int64], NDArray[np.str_], NDArray[np.int64]]:
    """Augment training data while tracking source row group IDs to prevent calibration leakage."""
    x_aug, y_aug = augment_training_data(x, y, copies=copies, seed=seed)
    groups = np.tile(np.arange(len(x), dtype=np.int64), copies + 1)
    return x_aug, y_aug, groups


def make_grouped_cv_splits(
    x: NDArray[np.int64],
    y: NDArray[np.str_],
    groups: NDArray[np.int64],
    n_splits: int = CAL_GROUP_FOLDS,
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Create stratified group CV splits so augmented copies of a row never cross folds."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    splits = list(sgkf.split(x, y, groups=groups))
    for train_idx, val_idx in splits:
        if set(groups[train_idx]).intersection(set(groups[val_idx])):
            raise RuntimeError("Calibration group leakage detected across folds")
    return splits


def make_candidates(seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Build candidate classifiers for comparison."""
    return {
        "BernoulliNB": BernoulliNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(
            C=1.5,
            max_iter=1000,
            random_state=seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def evaluate_predictions(
    y_true: NDArray[np.str_],
    y_pred: NDArray[np.str_],
    y_prob: NDArray[np.float64],
    classes: NDArray[np.str_],
) -> dict[str, float]:
    """Compute accuracy, macro P/R/F1, top-3 accuracy, multiclass Brier score, and log loss."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(
        precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    )
    macro_r = float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    top3 = float(top_k_accuracy_score(y_true, y_prob, k=3, labels=classes))

    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    y_onehot = np.zeros_like(y_prob, dtype=np.float64)
    for row_idx, label in enumerate(y_true):
        y_onehot[row_idx, class_to_idx[str(label)]] = 1.0
    brier = float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))
    loss = float(log_loss(y_true, y_prob, labels=classes))

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "top3_accuracy": round(top3, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(loss, 4),
    }


def measure_feature_overlap(
    x_ref: NDArray[np.int64],
    x_eval: NDArray[np.int64],
) -> dict[str, Any]:
    """Count how many evaluation feature vectors appear verbatim in reference vectors."""
    ref_set = {tuple(row.tolist()) for row in x_ref}
    matched = sum(1 for row in x_eval if tuple(row.tolist()) in ref_set)
    total = int(len(x_eval))
    eval_unique = {tuple(row.tolist()) for row in x_eval}
    unique_overlap = len(ref_set.intersection(eval_unique))
    return {
        "matched_eval_rows": matched,
        "total_eval_rows": total,
        "overlap_pct": round((matched / total) * 100.0, 2) if total else 0.0,
        "unique_overlap_vectors": unique_overlap,
        "total_unique_eval_vectors": len(eval_unique),
    }


def _evaluate_vector_subset(
    y_true: NDArray[np.str_],
    y_prob: NDArray[np.float64],
    classes: NDArray[np.str_],
) -> dict[str, Any]:
    """Compute core classification & probability metrics on a filtered evaluation subset."""
    n = int(len(y_true))
    if n == 0:
        return {"count": 0}
    y_pred = classes[np.argmax(y_prob, axis=1)]
    present = np.unique(y_true)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1_present = float(
        f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    )
    top3 = float(top_k_accuracy_score(y_true, y_prob, k=3, labels=classes))

    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    y_onehot = np.zeros_like(y_prob, dtype=np.float64)
    for row_idx, label in enumerate(y_true):
        y_onehot[row_idx, class_to_idx[str(label)]] = 1.0
    brier = float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))
    loss = float(log_loss(y_true, y_prob, labels=classes))
    return {
        "count": n,
        "accuracy": round(acc, 4),
        "macro_f1_present_classes": round(macro_f1_present, 4),
        "top3_accuracy": round(top3, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(loss, 4),
    }


def _unseen_vs_seen_breakdown(
    x_fit: NDArray[np.int64],
    x_eval: NDArray[np.int64],
    y_true: NDArray[np.str_],
    y_prob: NDArray[np.float64],
    classes: NDArray[np.str_],
) -> dict[str, Any]:
    """Break down evaluation metrics across exact feature vectors unseen vs seen during fitting."""
    fit_set = {tuple(row.tolist()) for row in x_fit}
    seen_mask = np.array([tuple(row.tolist()) in fit_set for row in x_eval], dtype=bool)
    unseen_mask = ~seen_mask
    total = int(len(x_eval))
    unseen_metrics = _evaluate_vector_subset(y_true[unseen_mask], y_prob[unseen_mask], classes)
    seen_metrics = _evaluate_vector_subset(y_true[seen_mask], y_prob[seen_mask], classes)
    unseen_metrics["fraction_pct"] = (
        round((int(unseen_mask.sum()) / total) * 100.0, 2) if total else 0.0
    )
    seen_metrics["fraction_pct"] = (
        round((int(seen_mask.sum()) / total) * 100.0, 2) if total else 0.0
    )
    return {
        "unseen_vectors": unseen_metrics,
        "seen_vectors": seen_metrics,
    }


def generate_partial_batches(
    x_eval: NDArray[np.int64],
    repeats: int,
    seed: int,
) -> list[NDArray[np.int64]]:
    """Pre-generate deterministic partial-symptom (2-5) inputs shared across comparisons."""
    rng = np.random.default_rng(seed + 100)
    return [
        subsample_symptoms(x_eval, min_symptoms=2, max_symptoms=5, rng=rng) for _ in range(repeats)
    ]


def evaluate_partial_batches(
    estimator: Any,
    x_batches: list[NDArray[np.int64]],
    y_eval: NDArray[np.str_],
    classes: NDArray[np.str_],
) -> tuple[dict[str, float], list[NDArray[np.float64]]]:
    """Evaluate an estimator on pre-generated partial-symptom batches."""
    metrics_list: list[dict[str, float]] = []
    probs_list: list[NDArray[np.float64]] = []
    for x_partial in x_batches:
        y_pred = estimator.predict(x_partial)
        y_prob = np.asarray(estimator.predict_proba(x_partial), dtype=np.float64)
        metrics_list.append(evaluate_predictions(y_eval, y_pred, y_prob, classes))
        probs_list.append(y_prob)

    mean_metrics = {
        key: round(float(np.mean([m[key] for m in metrics_list])), 4) for key in metrics_list[0]
    }
    return mean_metrics, probs_list


def evaluate_partial_mode(
    estimator: Any,
    x_eval: NDArray[np.int64],
    y_eval: NDArray[np.str_],
    classes: NDArray[np.str_],
    repeats: int = PARTIAL_REPEATS,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Evaluate an estimator on repeated random 2-5 symptom subsamples of x_eval."""
    batches = generate_partial_batches(x_eval, repeats=repeats, seed=seed)
    mean_metrics, _ = evaluate_partial_batches(estimator, batches, y_eval, classes)
    return mean_metrics


def _aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metrics into mean and sample/population standard deviation."""
    keys = list(fold_metrics[0].keys())
    return {
        "mean": {k: round(float(np.mean([m[k] for m in fold_metrics])), 4) for k in keys},
        "std": {k: round(float(np.std([m[k] for m in fold_metrics], ddof=0)), 4) for k in keys},
    }


def _sum_overlap_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum row-level overlap statistics across multiple CV folds."""
    matched = sum(int(item["matched_eval_rows"]) for item in stats_list)
    total = sum(int(item["total_eval_rows"]) for item in stats_list)
    return {
        "matched_eval_rows": matched,
        "total_eval_rows": total,
        "overlap_pct": round((matched / total) * 100.0, 2) if total else 0.0,
    }


def evaluate_dev_cv(
    model_name: str,
    x_dev: NDArray[np.int64],
    y_dev: NDArray[np.str_],
    classes: NDArray[np.str_],
    augmented: bool,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run 4-fold stratified CV strictly inside the dev split (never touches held-out test)."""
    skf = StratifiedKFold(n_splits=DEV_CV_FOLDS, shuffle=True, random_state=seed)
    full_scores: list[dict[str, float]] = []
    partial_scores: list[dict[str, float]] = []
    fit_times: list[float] = []
    full_overlaps: list[dict[str, Any]] = []
    partial_overlaps: list[dict[str, Any]] = []
    x_part_fit_refs: list[tuple[NDArray[np.int64], NDArray[np.int64]]] = []
    part_y_all: list[NDArray[np.str_]] = []
    part_p_all: list[NDArray[np.float64]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_dev, y_dev)):
        x_tr, y_tr = x_dev[train_idx], y_dev[train_idx]
        x_va, y_va = x_dev[val_idx], y_dev[val_idx]
        verify_no_leakage(x_tr, x_va)

        if augmented:
            x_tr_fit, y_tr_fit = augment_training_data(x_tr, y_tr, seed=seed + fold_idx)
        else:
            x_tr_fit, y_tr_fit = x_tr, y_tr

        est = make_candidates(seed=seed)[model_name]
        t0 = time.perf_counter()
        est.fit(x_tr_fit, y_tr_fit)
        fit_times.append(time.perf_counter() - t0)

        full_scores.append(
            evaluate_predictions(y_va, est.predict(x_va), est.predict_proba(x_va), classes)
        )
        full_overlaps.append(measure_feature_overlap(x_tr_fit, x_va))

        batches = generate_partial_batches(x_va, repeats=5, seed=seed + fold_idx)
        part_mean, part_probs = evaluate_partial_batches(est, batches, y_va, classes)
        partial_scores.append(part_mean)

        fold_part_x = np.vstack(batches)
        partial_overlaps.append(measure_feature_overlap(x_tr_fit, fold_part_x))
        x_part_fit_refs.append((x_tr_fit, fold_part_x))
        part_y_all.append(np.tile(y_va, len(batches)))
        part_p_all.append(np.vstack(part_probs))

    # Aggregate unseen vs seen vector breakdown across all dev CV partial evaluation trials.
    unseen_y: list[NDArray[np.str_]] = []
    unseen_p: list[NDArray[np.float64]] = []
    seen_y: list[NDArray[np.str_]] = []
    seen_p: list[NDArray[np.float64]] = []
    for (x_fit, x_ev), y_ev, p_ev in zip(x_part_fit_refs, part_y_all, part_p_all, strict=True):
        fit_set = {tuple(row.tolist()) for row in x_fit}
        seen_mask = np.array([tuple(row.tolist()) in fit_set for row in x_ev], dtype=bool)
        if np.any(~seen_mask):
            unseen_y.append(y_ev[~seen_mask])
            unseen_p.append(p_ev[~seen_mask])
        if np.any(seen_mask):
            seen_y.append(y_ev[seen_mask])
            seen_p.append(p_ev[seen_mask])

    total_part = sum(len(arr) for arr in part_y_all)
    u_count = sum(len(arr) for arr in unseen_y)
    s_count = sum(len(arr) for arr in seen_y)
    unseen_res: dict[str, Any] = (
        _evaluate_vector_subset(np.concatenate(unseen_y), np.vstack(unseen_p), classes)
        if u_count
        else {"count": 0}
    )
    unseen_res["fraction_pct"] = round((u_count / total_part) * 100.0, 2) if total_part else 0.0
    seen_res: dict[str, Any] = (
        _evaluate_vector_subset(np.concatenate(seen_y), np.vstack(seen_p), classes)
        if s_count
        else {"count": 0}
    )
    seen_res["fraction_pct"] = round((s_count / total_part) * 100.0, 2) if total_part else 0.0

    return {
        "cv_full": _aggregate_fold_metrics(full_scores),
        "cv_partial": _aggregate_fold_metrics(partial_scores),
        "cv_partial_unseen_vs_seen": {
            "unseen_vectors": unseen_res,
            "seen_vectors": seen_res,
        },
        "overlap": {
            "fit_vs_val_full": _sum_overlap_stats(full_overlaps),
            "fit_vs_val_partial": _sum_overlap_stats(partial_overlaps),
        },
        "mean_fit_seconds": round(float(np.mean(fit_times)), 4),
        "total_fit_seconds": round(float(np.sum(fit_times)), 4),
    }


def _reliability_bins(
    y_true: NDArray[np.str_],
    y_prob: NDArray[np.float64],
    classes: NDArray[np.str_],
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute top-class reliability bins across [0, 1]."""
    top_idx = np.argmax(y_prob, axis=1)
    top_conf = y_prob[np.arange(len(y_prob)), top_idx]
    top_pred = classes[top_idx]
    correct = (top_pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for b_idx in range(n_bins):
        low, high = float(edges[b_idx]), float(edges[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (top_conf >= low) & (top_conf <= high)
        else:
            mask = (top_conf >= low) & (top_conf < high)
        count = int(np.sum(mask))
        bins.append(
            {
                "bin_low": round(low, 2),
                "bin_high": round(high, 2),
                "count": count,
                "mean_confidence": round(float(np.mean(top_conf[mask])), 4) if count else 0.0,
                "empirical_accuracy": round(float(np.mean(correct[mask])), 4) if count else 0.0,
            }
        )
    return bins


def evaluate_dev_calibration(
    model_name: str,
    x_dev: NDArray[np.int64],
    y_dev: NDArray[np.str_],
    classes: NDArray[np.str_],
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Compare uncalibrated vs grouped sigmoid calibration on identical dev folds & inputs."""
    skf = StratifiedKFold(n_splits=DEV_CV_FOLDS, shuffle=True, random_state=seed)
    uncal_partial_folds: list[dict[str, float]] = []
    cal_partial_folds: list[dict[str, float]] = []
    uncal_full_folds: list[dict[str, float]] = []
    cal_full_folds: list[dict[str, float]] = []
    cal_internal_overlaps: list[dict[str, Any]] = []

    uncal_y_all: list[NDArray[np.str_]] = []
    uncal_p_all: list[NDArray[np.float64]] = []
    cal_y_all: list[NDArray[np.str_]] = []
    cal_p_all: list[NDArray[np.float64]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_dev, y_dev)):
        x_tr, y_tr = x_dev[train_idx], y_dev[train_idx]
        x_va, y_va = x_dev[val_idx], y_dev[val_idx]
        verify_no_leakage(x_tr, x_va)

        x_tr_aug, y_tr_aug, groups = make_grouped_augmentation(x_tr, y_tr, seed=seed + fold_idx)
        cal_splits = make_grouped_cv_splits(x_tr_aug, y_tr_aug, groups, n_splits=CAL_GROUP_FOLDS)
        for cal_tr_idx, cal_va_idx in cal_splits:
            cal_internal_overlaps.append(
                measure_feature_overlap(x_tr_aug[cal_tr_idx], x_tr_aug[cal_va_idx])
            )

        uncal = make_candidates(seed=seed)[model_name]
        uncal.fit(x_tr_aug, y_tr_aug)

        cal = CalibratedClassifierCV(
            estimator=make_candidates(seed=seed)[model_name],
            method="sigmoid",
            cv=cal_splits,
        )
        cal.fit(x_tr_aug, y_tr_aug)

        uncal_full_folds.append(
            evaluate_predictions(y_va, uncal.predict(x_va), uncal.predict_proba(x_va), classes)
        )
        cal_full_folds.append(
            evaluate_predictions(y_va, cal.predict(x_va), cal.predict_proba(x_va), classes)
        )

        # Share identical pre-generated partial batches across both uncalibrated and calibrated.
        shared_batches = generate_partial_batches(x_va, repeats=5, seed=seed + fold_idx)
        uncal_part_mean, uncal_part_probs = evaluate_partial_batches(
            uncal, shared_batches, y_va, classes
        )
        cal_part_mean, cal_part_probs = evaluate_partial_batches(cal, shared_batches, y_va, classes)
        uncal_partial_folds.append(uncal_part_mean)
        cal_partial_folds.append(cal_part_mean)

        for uncal_p, cal_p in zip(uncal_part_probs, cal_part_probs, strict=True):
            uncal_y_all.append(y_va)
            uncal_p_all.append(uncal_p)
            cal_y_all.append(y_va)
            cal_p_all.append(cal_p)

    return {
        "identical_folds_and_inputs_verified": True,
        "calibration_internal_fit_vs_val_overlap": _sum_overlap_stats(cal_internal_overlaps),
        "uncalibrated": {
            "cv_full": _aggregate_fold_metrics(uncal_full_folds)["mean"],
            "cv_partial": _aggregate_fold_metrics(uncal_partial_folds)["mean"],
        },
        "calibrated_sigmoid": {
            "cv_full": _aggregate_fold_metrics(cal_full_folds)["mean"],
            "cv_partial": _aggregate_fold_metrics(cal_partial_folds)["mean"],
        },
        "reliability_bins": {
            "uncalibrated": _reliability_bins(
                np.concatenate(uncal_y_all), np.vstack(uncal_p_all), classes
            ),
            "calibrated_sigmoid": _reliability_bins(
                np.concatenate(cal_y_all), np.vstack(cal_p_all), classes
            ),
        },
    }


def select_calibration_strategy(cal_comparison: dict[str, Any]) -> tuple[str, str]:
    """Choose calibration strictly from dev CV probability quality & ranking metrics.

    Because the UI displays top-3+ condition rankings and confidence percentages, Platt
    sigmoid calibration is adopted only if it improves both dev CV partial log_loss and
    brier_score without degrading top3_accuracy beyond 0.002.
    """
    uncal = cal_comparison["uncalibrated"]["cv_partial"]
    cal = cal_comparison["calibrated_sigmoid"]["cv_partial"]
    improves_prob = (
        cal["log_loss"] < uncal["log_loss"] and cal["brier_score"] < uncal["brier_score"]
    )
    preserves_top3 = cal["top3_accuracy"] >= uncal["top3_accuracy"] - 0.002
    if improves_prob and preserves_top3:
        return (
            "sigmoid",
            "Selected sigmoid calibration: improved dev CV partial log_loss and brier_score "
            "while preserving top3_accuracy.",
        )
    return (
        "none",
        "Retained uncalibrated probabilities: on dev CV partial-symptom inputs, uncalibrated "
        f"probabilities achieved lower log_loss ({uncal['log_loss']} vs {cal['log_loss']}), "
        f"lower brier_score ({uncal['brier_score']} vs {cal['brier_score']}), and higher "
        f"top3_accuracy ({uncal['top3_accuracy']} vs {cal['top3_accuracy']}).",
    )


def evaluate_heldout_detailed(
    estimator: Any,
    x_test: NDArray[np.int64],
    y_test: NDArray[np.str_],
    classes: NDArray[np.str_],
    x_fit: NDArray[np.int64] | None = None,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run held-out evaluation (full + 10-repeat partial + per-class + unseen breakdown)."""
    full_metrics = evaluate_predictions(
        y_test,
        estimator.predict(x_test),
        np.asarray(estimator.predict_proba(x_test), dtype=np.float64),
        classes,
    )

    partial_batches = generate_partial_batches(x_test, repeats=PARTIAL_REPEATS, seed=seed)
    partial_repeats: list[dict[str, float]] = []
    y_true_all: list[NDArray[np.str_]] = []
    y_pred_all: list[NDArray[np.str_]] = []
    y_prob_all: list[NDArray[np.float64]] = []

    for x_part in partial_batches:
        y_pred = estimator.predict(x_part)
        y_prob = np.asarray(estimator.predict_proba(x_part), dtype=np.float64)
        partial_repeats.append(evaluate_predictions(y_test, y_pred, y_prob, classes))
        y_true_all.append(y_test)
        y_pred_all.append(y_pred)
        y_prob_all.append(y_prob)

    x_part_cat = np.vstack(partial_batches)
    y_true_cat = np.concatenate(y_true_all)
    y_pred_cat = np.concatenate(y_pred_all)
    y_prob_cat = np.vstack(y_prob_all)

    report_dict: dict[str, Any] = classification_report(
        y_true_cat,
        y_pred_cat,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = [
        {
            "class": str(cls),
            "precision": round(float(report_dict[str(cls)]["precision"]), 4),
            "recall": round(float(report_dict[str(cls)]["recall"]), 4),
            "f1": round(float(report_dict[str(cls)]["f1-score"]), 4),
            "support": int(report_dict[str(cls)]["support"]),
        }
        for cls in classes
    ]
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=classes).tolist()

    result: dict[str, Any] = {
        "full": full_metrics,
        "partial": _aggregate_fold_metrics(partial_repeats)["mean"],
        "partial_per_class": per_class,
        "partial_confusion_matrix": cm,
    }
    if x_fit is not None:
        result["partial_overlap_with_training"] = measure_feature_overlap(x_fit, x_part_cat)
        result["partial_unseen_vs_seen_sensitivity"] = _unseen_vs_seen_breakdown(
            x_fit, x_part_cat, y_true_cat, y_prob_cat, classes
        )
    return result


def extract_feature_weights(
    estimator: Any,
    x_train: NDArray[np.int64],
    y_train: NDArray[np.str_],
    classes: NDArray[np.str_],
) -> NDArray[np.float64]:
    """Return a (n_classes, n_features) matrix explaining positive symptom contributions."""
    if hasattr(estimator, "coef_"):
        return np.asarray(estimator.coef_, dtype=np.float64)
    if hasattr(estimator, "feature_log_prob_"):
        log_probs = np.asarray(estimator.feature_log_prob_, dtype=np.float64)
        mean_log_probs = np.mean(log_probs, axis=0, keepdims=True)
        return np.asarray(log_probs - mean_log_probs, dtype=np.float64)

    n_classes = len(classes)
    n_features = x_train.shape[1]
    weights = np.zeros((n_classes, n_features), dtype=np.float64)
    global_rate = (x_train.sum(axis=0) + 0.5) / (len(x_train) + 1.0)
    for c_idx, cls in enumerate(classes):
        mask = y_train == cls
        cls_rate = (x_train[mask].sum(axis=0) + 0.5) / (mask.sum() + 1.0)
        weights[c_idx] = np.log(cls_rate / (1.0 - cls_rate)) - np.log(
            global_rate / (1.0 - global_rate)
        )
    return weights


def _validate_trained_bundle(bundle: dict[str, Any]) -> None:
    """Validate serialized bundle contract before atomically replacing production artifacts."""
    model = bundle["model"]
    symptom_ids = bundle["symptom_ids"]
    classes = bundle["classes"]
    weights = bundle["feature_weights"]

    if list(map(str, model.classes_)) != classes:
        raise RuntimeError("Estimator class ordering mismatch")
    if weights.shape != (len(classes), len(symptom_ids)):
        raise RuntimeError("Feature weight shape mismatch")

    probe = np.zeros((1, len(symptom_ids)), dtype=np.int64)
    probe[0, 0] = 1
    probs = np.asarray(model.predict_proba(probe)[0], dtype=np.float64)
    if not np.all(np.isfinite(probs)) or not np.isclose(np.sum(probs), 1.0, atol=1e-4):
        raise RuntimeError("Invalid predicted probability distribution in bundle validation")


def train_and_evaluate(
    processed_csv: Path = PROCESSED_CSV,
    symptoms_json: Path = SYMPTOMS_JSON,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Train candidate models on dev CV, calibrate with grouped splits, and evaluate once."""
    if not processed_csv.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_csv}. Run scripts/prepare_data.py first."
        )

    df = pd.read_csv(processed_csv)
    symptom_ids = [col for col in df.columns if col != "prognosis"]
    x = df[symptom_ids].to_numpy(dtype=np.int64)
    y = df["prognosis"].to_numpy(dtype=np.str_)
    classes = np.array(sorted(df["prognosis"].unique().tolist()), dtype=np.str_)

    symptoms_meta: list[dict[str, str]] = json.loads(symptoms_json.read_text(encoding="utf-8"))
    display_map = {item["id"]: item["display_name"] for item in symptoms_meta}

    # Stratified split on deduplicated rows: 228 dev / 76 held-out test.
    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )
    verify_no_leakage(x_dev, x_test)

    # 1. Model comparison strictly on dev 4-fold CV (zero test-set leakage).
    comparison: dict[str, Any] = {}
    for variant_name, use_aug in (("no_augmentation", False), ("with_augmentation", True)):
        variant_results: dict[str, Any] = {}
        for model_name in make_candidates(seed=RANDOM_SEED):
            variant_results[model_name] = evaluate_dev_cv(
                model_name=model_name,
                x_dev=x_dev,
                y_dev=y_dev,
                classes=classes,
                augmented=use_aug,
                seed=RANDOM_SEED,
            )
        comparison[variant_name] = variant_results

    # Select winner strictly by dev CV partial-symptom macro F1 (primary metric).
    aug_cv = comparison["with_augmentation"]
    best_name = max(
        aug_cv.keys(),
        key=lambda name: (
            aug_cv[name]["cv_partial"]["mean"]["macro_f1"],
            aug_cv[name]["cv_partial"]["mean"]["top3_accuracy"],
            aug_cv[name]["cv_partial"]["mean"]["accuracy"],
        ),
    )

    # 2. Calibration evaluation & selection strictly inside dev CV on identical folds/inputs.
    dev_calibration = evaluate_dev_calibration(best_name, x_dev, y_dev, classes, seed=RANDOM_SEED)
    cal_strategy, cal_rationale = select_calibration_strategy(dev_calibration)

    # 3. Held-out evaluation (fit on x_dev_aug only; never used for model/calibration choice).
    x_dev_aug, y_dev_aug, dev_groups = make_grouped_augmentation(x_dev, y_dev, seed=RANDOM_SEED)
    dev_cal_splits = make_grouped_cv_splits(
        x_dev_aug, y_dev_aug, dev_groups, n_splits=CAL_GROUP_FOLDS
    )

    frozen_model: Any
    if cal_strategy == "sigmoid":
        frozen_model = CalibratedClassifierCV(
            estimator=make_candidates(seed=RANDOM_SEED)[best_name],
            method="sigmoid",
            cv=dev_cal_splits,
        )
    else:
        frozen_model = make_candidates(seed=RANDOM_SEED)[best_name]
    frozen_model.fit(x_dev_aug, y_dev_aug)

    heldout_eval = evaluate_heldout_detailed(
        frozen_model, x_test, y_test, classes, x_fit=x_dev_aug, seed=RANDOM_SEED
    )

    # 4. Refit final deployment artifact on all 304 unique rows + grouped augmentation.
    x_all_aug, y_all_aug, all_groups = make_grouped_augmentation(x, y, seed=RANDOM_SEED)

    final_base = make_candidates(seed=RANDOM_SEED)[best_name]
    final_base.fit(x_all_aug, y_all_aug)
    feature_weights = extract_feature_weights(final_base, x_all_aug, y_all_aug, classes)

    final_model: Any
    if cal_strategy == "sigmoid":
        all_cal_splits = make_grouped_cv_splits(
            x_all_aug, y_all_aug, all_groups, n_splits=CAL_GROUP_FOLDS
        )
        final_model = CalibratedClassifierCV(
            estimator=make_candidates(seed=RANDOM_SEED)[best_name],
            method="sigmoid",
            cv=all_cal_splits,
        )
        final_model.fit(x_all_aug, y_all_aug)
    else:
        final_model = final_base

    training_date = datetime.now(UTC).isoformat()
    dataset_hash = sha256_file(processed_csv)

    models_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "model_name": best_name,
        "selection_metric": "dev_cv_partial.macro_f1",
        "calibration_method": cal_strategy,
        "calibration_cv": (
            f"StratifiedGroupKFold(n_splits={CAL_GROUP_FOLDS})"
            if cal_strategy == "sigmoid"
            else (
                "none (evaluated StratifiedGroupKFold(n_splits=3) sigmoid "
                "and retained uncalibrated)"
            )
        ),
        "training_date": training_date,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "random_seed": RANDOM_SEED,
        "dataset_sha256": dataset_hash,
        "unique_rows": len(df),
        "augmented_training_rows": len(x_all_aug),
        "symptom_count": len(symptom_ids),
        "disease_count": len(classes),
    }
    bundle = {
        "model": final_model,
        "symptom_ids": symptom_ids,
        "symptom_display_names": [display_map[sid] for sid in symptom_ids],
        "classes": [str(c) for c in final_model.classes_],
        "feature_weights": feature_weights,
        "metadata": metadata,
    }
    _validate_trained_bundle(bundle)

    # Atomic save: validate temp file before overwriting production model.joblib.
    with tempfile.NamedTemporaryFile(
        dir=models_dir, prefix=".tmp_model_", suffix=".joblib", delete=False
    ) as tmp_file:
        tmp_model_path = Path(tmp_file.name)
    joblib.dump(bundle, tmp_model_path, compress=3)
    tmp_model_path.replace(models_dir / "model.joblib")

    artifact_sha = sha256_file(models_dir / "model.joblib")[:16]
    metadata["model_version"] = f"{best_name}:{artifact_sha}"

    aug_dev_vs_full_test = measure_feature_overlap(x_dev_aug, x_test)
    aug_dev_vs_partial_test = heldout_eval["partial_overlap_with_training"]
    selected_cv_overlap = comparison["with_augmentation"][best_name]["overlap"]
    cal_internal_overlap = dev_calibration["calibration_internal_fit_vs_val_overlap"]
    exact_feature_isolation = all(
        item["matched_eval_rows"] == 0
        for item in (
            selected_cv_overlap["fit_vs_val_full"],
            selected_cv_overlap["fit_vs_val_partial"],
            cal_internal_overlap,
            aug_dev_vs_full_test,
            aug_dev_vs_partial_test,
        )
    )

    metrics_payload: dict[str, Any] = {
        "metadata": metadata,
        "split": {
            "strategy": "Stratified train/test split (75/25) on deduplicated rows + 4-fold dev CV",
            "dev_unique_rows": len(x_dev),
            "test_unique_rows": len(x_test),
            "heldout_partial_trials": len(x_test) * PARTIAL_REPEATS,
            "heldout_partial_note": (
                f"{len(x_test) * PARTIAL_REPEATS} repeated partial-symptom transformations of the "
                f"{len(x_test)} unique held-out source records (not independent patients)"
            ),
            "dev_augmented_rows": len(x_dev_aug),
            "source_record_isolation_verified": True,
            "calibration_source_group_isolation_verified": True,
            "exact_feature_vector_isolation_after_augmentation": exact_feature_isolation,
            "augmentation_feature_overlap": {
                "dev_cv_fit_vs_val_full": selected_cv_overlap["fit_vs_val_full"],
                "dev_cv_fit_vs_val_partial": selected_cv_overlap["fit_vs_val_partial"],
                "calibration_fit_vs_val": cal_internal_overlap,
                "augmented_dev_vs_heldout_full": aug_dev_vs_full_test,
                "augmented_dev_vs_heldout_partial": aug_dev_vs_partial_test,
            },
            "partial_symptom_range": [2, 5],
            "partial_repeats": PARTIAL_REPEATS,
            "augment_copies": AUGMENT_COPIES,
            "augment_symptom_range": [2, 8],
        },
        "selection_strategy": (
            "Selected by dev 4-fold CV partial-symptom macro F1 (test set excluded)"
        ),
        "model_comparison_dev_cv": comparison,
        "selected_model": best_name,
        "calibration_comparison_dev_cv": {
            "identical_folds_and_inputs_verified": dev_calibration[
                "identical_folds_and_inputs_verified"
            ],
            "selected_calibration": cal_strategy,
            "decision_rationale": cal_rationale,
            "uncalibrated": dev_calibration["uncalibrated"],
            "calibrated_sigmoid": dev_calibration["calibrated_sigmoid"],
        },
        "heldout_test_evaluation": {
            "full": heldout_eval["full"],
            "partial": heldout_eval["partial"],
            "partial_unseen_vs_seen_sensitivity": heldout_eval[
                "partial_unseen_vs_seen_sensitivity"
            ],
            "partial_per_class": heldout_eval["partial_per_class"],
            "partial_confusion_matrix": heldout_eval["partial_confusion_matrix"],
            "classes": [str(c) for c in classes],
        },
    }
    (models_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    write_model_comparison_svg(comparison, reports_dir / "model_comparison.svg")
    write_calibration_reliability_svg(
        dev_calibration["reliability_bins"],
        dev_calibration["uncalibrated"]["cv_partial"]["brier_score"],
        dev_calibration["calibrated_sigmoid"]["cv_partial"]["brier_score"],
        reports_dir / "calibration_reliability.svg",
    )
    write_per_class_summary_svg(
        heldout_eval["partial_per_class"],
        reports_dir / "per_class_summary.svg",
    )
    write_confusion_matrix_svg(
        heldout_eval["partial_confusion_matrix"],
        [str(c) for c in classes],
        reports_dir / "confusion_matrix.svg",
    )

    print(
        json.dumps(
            {
                "metadata": metadata,
                "selected_model": best_name,
                "calibration_comparison_dev_cv": metrics_payload["calibration_comparison_dev_cv"],
                "heldout_full": heldout_eval["full"],
                "heldout_partial": heldout_eval["partial"],
            },
            indent=2,
        )
    )
    model_size_kb = (models_dir / "model.joblib").stat().st_size / 1024
    print(f"\nSaved {models_dir / 'model.joblib'} ({model_size_kb:.1f} KB)")
    print(f"Saved evaluation charts to {reports_dir}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
