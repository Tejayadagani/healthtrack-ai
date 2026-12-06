"""Train, evaluate, compare, and calibrate symptom-to-condition classifiers."""

from __future__ import annotations

import hashlib
import json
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
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROCESSED_CSV = BACKEND_DIR / "data" / "processed" / "cleaned_training.csv"
SYMPTOMS_JSON = BACKEND_DIR / "data" / "processed" / "symptoms.json"
MODELS_DIR = BACKEND_DIR / "models"
RANDOM_SEED = 42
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
    """Compute accuracy, top-3 accuracy, macro F1, and multiclass Brier score."""
    acc = float(accuracy_score(y_true, y_pred))
    top3 = float(top_k_accuracy_score(y_true, y_prob, k=3, labels=classes))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    class_to_idx = {str(label): idx for idx, label in enumerate(classes)}
    y_onehot = np.zeros_like(y_prob, dtype=np.float64)
    for row_idx, label in enumerate(y_true):
        y_onehot[row_idx, class_to_idx[str(label)]] = 1.0
    brier = float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))

    return {
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3, 4),
        "macro_f1": round(macro_f1, 4),
        "brier_score": round(brier, 4),
    }


def evaluate_partial_mode(
    estimator: Any,
    x_test: NDArray[np.int64],
    y_test: NDArray[np.str_],
    classes: NDArray[np.str_],
    repeats: int = PARTIAL_REPEATS,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Evaluate an estimator on repeated random 2-5 symptom subsamples of x_test."""
    rng = np.random.default_rng(seed + 100)
    metrics_list: list[dict[str, float]] = []
    for _ in range(repeats):
        x_partial = subsample_symptoms(x_test, min_symptoms=2, max_symptoms=5, rng=rng)
        y_pred = estimator.predict(x_partial)
        y_prob = estimator.predict_proba(x_partial)
        metrics_list.append(evaluate_predictions(y_test, y_pred, y_prob, classes))

    return {
        key: round(float(np.mean([m[key] for m in metrics_list])), 4) for key in metrics_list[0]
    }


def evaluate_cv(
    model_name: str,
    x: NDArray[np.int64],
    y: NDArray[np.str_],
    classes: NDArray[np.str_],
    augmented: bool,
    seed: int = RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Run 5-fold stratified CV on unique rows and report full and partial metrics."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    full_scores: list[dict[str, float]] = []
    partial_scores: list[dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x, y)):
        x_tr, y_tr = x[train_idx], y[train_idx]
        x_va, y_va = x[val_idx], y[val_idx]
        verify_no_leakage(x_tr, x_va)

        if augmented:
            x_tr_fit, y_tr_fit = augment_training_data(x_tr, y_tr, seed=seed + fold_idx)
        else:
            x_tr_fit, y_tr_fit = x_tr, y_tr

        est = make_candidates(seed=seed)[model_name]
        est.fit(x_tr_fit, y_tr_fit)

        full_scores.append(
            evaluate_predictions(y_va, est.predict(x_va), est.predict_proba(x_va), classes)
        )
        partial_scores.append(
            evaluate_partial_mode(est, x_va, y_va, classes, repeats=5, seed=seed + fold_idx)
        )

    return {
        "cv_full": {
            k: round(float(np.mean([m[k] for m in full_scores])), 4) for k in full_scores[0]
        },
        "cv_partial": {
            k: round(float(np.mean([m[k] for m in partial_scores])), 4) for k in partial_scores[0]
        },
    }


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

    # Fallback for tree ensembles: smoothed class-conditional log-odds lift per symptom.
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


def train_and_evaluate(
    processed_csv: Path = PROCESSED_CSV,
    symptoms_json: Path = SYMPTOMS_JSON,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train candidate models, select and calibrate the best, and save artifacts."""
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

    # Stratified holdout split on deduplicated rows (~25% -> 76 rows across 41 classes).
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )
    verify_no_leakage(x_train, x_test)

    x_train_aug, y_train_aug = augment_training_data(x_train, y_train, seed=RANDOM_SEED)

    comparison: dict[str, Any] = {}
    for variant_name, use_aug in (("no_augmentation", False), ("with_augmentation", True)):
        x_fit, y_fit = (x_train_aug, y_train_aug) if use_aug else (x_train, y_train)
        variant_results: dict[str, Any] = {}

        for model_name, est in make_candidates(seed=RANDOM_SEED).items():
            est.fit(x_fit, y_fit)
            full_metrics = evaluate_predictions(
                y_test, est.predict(x_test), est.predict_proba(x_test), classes
            )
            partial_metrics = evaluate_partial_mode(est, x_test, y_test, classes)
            cv_metrics = evaluate_cv(model_name, x, y, classes, augmented=use_aug)
            variant_results[model_name] = {
                "holdout_full": full_metrics,
                "holdout_partial": partial_metrics,
                **cv_metrics,
            }
        comparison[variant_name] = variant_results

    # Pick winner among augmented candidates by holdout partial-symptom top-3 accuracy
    # (tie-breaker: partial accuracy, then macro F1).
    aug_results = comparison["with_augmentation"]
    best_name = max(
        aug_results.keys(),
        key=lambda name: (
            aug_results[name]["holdout_partial"]["top3_accuracy"],
            aug_results[name]["holdout_partial"]["accuracy"],
            aug_results[name]["holdout_partial"]["macro_f1"],
        ),
    )

    # Compare uncalibrated vs calibrated on holdout split.
    best_uncal = make_candidates(seed=RANDOM_SEED)[best_name]
    best_uncal.fit(x_train_aug, y_train_aug)
    uncal_partial = evaluate_partial_mode(best_uncal, x_test, y_test, classes)
    uncal_full = evaluate_predictions(
        y_test, best_uncal.predict(x_test), best_uncal.predict_proba(x_test), classes
    )

    calibrated_eval = CalibratedClassifierCV(
        estimator=make_candidates(seed=RANDOM_SEED)[best_name],
        method="sigmoid",
        cv=3,
    )
    calibrated_eval.fit(x_train_aug, y_train_aug)
    cal_partial = evaluate_partial_mode(calibrated_eval, x_test, y_test, classes)
    cal_full = evaluate_predictions(
        y_test,
        calibrated_eval.predict(x_test),
        calibrated_eval.predict_proba(x_test),
        classes,
    )

    # Refit final calibrated model + explainer base estimator on all 304 unique rows + augmentation.
    x_all_aug, y_all_aug = augment_training_data(x, y, seed=RANDOM_SEED)
    final_base = make_candidates(seed=RANDOM_SEED)[best_name]
    final_base.fit(x_all_aug, y_all_aug)
    feature_weights = extract_feature_weights(final_base, x_all_aug, y_all_aug, classes)

    final_model = CalibratedClassifierCV(
        estimator=make_candidates(seed=RANDOM_SEED)[best_name],
        method="sigmoid",
        cv=3,
    )
    final_model.fit(x_all_aug, y_all_aug)

    training_date = datetime.now(UTC).isoformat()
    dataset_hash = sha256_file(processed_csv)

    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "symptom_ids": symptom_ids,
        "symptom_display_names": [display_map[sid] for sid in symptom_ids],
        "classes": [str(c) for c in final_model.classes_],
        "feature_weights": feature_weights,
        "metadata": {
            "model_name": best_name,
            "calibration_method": "sigmoid",
            "training_date": training_date,
            "sklearn_version": sklearn.__version__,
            "dataset_sha256": dataset_hash,
            "unique_rows": len(df),
            "augmented_training_rows": len(x_all_aug),
            "symptom_count": len(symptom_ids),
            "disease_count": len(classes),
        },
    }
    joblib.dump(bundle, models_dir / "model.joblib", compress=3)

    metrics_payload: dict[str, Any] = {
        "metadata": bundle["metadata"],
        "split": {
            "train_unique_rows": len(x_train),
            "test_unique_rows": len(x_test),
            "train_augmented_rows": len(x_train_aug),
            "zero_leakage_verified": True,
            "partial_symptom_range": [2, 5],
            "partial_repeats": PARTIAL_REPEATS,
        },
        "model_comparison": comparison,
        "selected_model": best_name,
        "calibration_comparison": {
            "uncalibrated": {"full": uncal_full, "partial": uncal_partial},
            "calibrated_sigmoid": {"full": cal_full, "partial": cal_partial},
        },
    }
    (models_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(metrics_payload, indent=2))
    model_size_kb = (models_dir / "model.joblib").stat().st_size / 1024
    print(f"\nSaved {models_dir / 'model.joblib'} ({model_size_kb:.1f} KB)")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
