"""Symptom prediction service wrapping the serialized scikit-learn model."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray

from healthtrack.exceptions import (
    PREDICTION_UNAVAILABLE_MESSAGE,
    ModelNotLoadedError,
    PredictionFailedError,
)
from healthtrack.schemas import ConditionPrediction, SymptomItem
from healthtrack.services.explainer import explain_condition
from healthtrack.services.normalizer import normalize_symptoms
from healthtrack.services.red_flags import is_urgent_symptom_set

logger = logging.getLogger(__name__)

DISCLAIMER_TEXT = (
    "For educational purposes only — not medical advice. "
    "Always consult a qualified healthcare professional for diagnosis or treatment."
)


@dataclass
class PredictionOutput:
    """Internal prediction output returned by SymptomPredictor."""

    conditions: list[ConditionPrediction]
    unrecognised: list[str]
    urgent: bool
    negated: list[str] | None = None
    ambiguous: list[str] | None = None
    disclaimer: str = DISCLAIMER_TEXT


class SymptomPredictor:
    """Loads the trained model artifact and serves top-K condition predictions."""

    def __init__(self) -> None:
        self._model: Any | None = None
        self._symptom_ids: list[str] = []
        self._symptom_items: list[SymptomItem] = []
        self._symptom_to_index: dict[str, int] = {}
        self._symptom_display_map: dict[str, str] = {}
        self._classes: list[str] = []
        self._feature_weights: NDArray[np.float64] = np.empty((0, 0), dtype=np.float64)
        self._model_name: str | None = None
        self._model_version: str = ""

    @property
    def is_loaded(self) -> bool:
        """Return True when a trained model is loaded and ready."""
        return self._model is not None

    @property
    def model_name(self) -> str | None:
        """Return the active estimator name if loaded."""
        return self._model_name

    @property
    def model_version(self) -> str:
        """Return the startup-computed model artifact fingerprint."""
        return self._model_version

    @property
    def symptom_count(self) -> int:
        """Return number of symptoms in the loaded vocabulary."""
        return len(self._symptom_items)

    def get_symptoms(self) -> list[SymptomItem]:
        """Return available symptom items for chips and autocomplete."""
        return list(self._symptom_items)

    def load(self, model_path: Path, symptoms_path: Path | None = None) -> None:
        """Load serialized model bundle and optional symptom metadata from disk."""
        self._load_symptoms_fallback(symptoms_path)

        if not model_path.is_file():
            logger.error("Model file missing at path: %s", model_path)
            self._model = None
            self._model_version = ""
            return

        try:
            artifact_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()[:16]
            bundle = joblib.load(model_path)
            if not isinstance(bundle, dict):
                raise ValueError("Model artifact must be a mapping")

            model = bundle["model"]
            if not hasattr(model, "predict_proba"):
                raise ValueError("Loaded estimator lacks predict_proba")

            symptom_ids = list(bundle["symptom_ids"])
            display_names = list(bundle["symptom_display_names"])
            classes = [str(c) for c in bundle["classes"]]
            feature_weights = np.asarray(bundle["feature_weights"], dtype=np.float64)
            metadata = bundle["metadata"]
            if not isinstance(metadata, dict) or not str(metadata.get("model_name", "")).strip():
                raise ValueError("Missing required model metadata")
            if not symptom_ids or len(symptom_ids) != len(display_names) or len(classes) < 3:
                raise ValueError("Invalid symptom vocabulary or class list in model artifact")
            if feature_weights.shape != (len(classes), len(symptom_ids)):
                raise ValueError("Feature weight matrix shape mismatch in model artifact")

            self._model = model
            self._symptom_ids = symptom_ids
            self._classes = classes
            self._feature_weights = feature_weights
            self._model_name = str(metadata["model_name"]).strip()
            self._model_version = f"{self._model_name}:{artifact_sha}"

            self._symptom_to_index = {sid: idx for idx, sid in enumerate(self._symptom_ids)}
            self._symptom_display_map = dict(zip(self._symptom_ids, display_names, strict=True))
            self._symptom_items = [
                SymptomItem(id=sid, display_name=dname)
                for sid, dname in zip(self._symptom_ids, display_names, strict=True)
            ]
            logger.info(
                "Loaded model '%s' version '%s' (%d symptoms, %d classes)",
                self._model_name,
                self._model_version,
                len(self._symptom_ids),
                len(self._classes),
            )
        except Exception:
            logger.exception("Failed to load model artifact from %s", model_path)
            self._model = None
            self._model_version = ""

    def _load_symptoms_fallback(self, symptoms_path: Path | None) -> None:
        """Load symptoms.json so /api/symptoms works even if the model is unavailable."""
        if symptoms_path is None or not symptoms_path.is_file():
            return
        try:
            raw_items: list[dict[str, str]] = json.loads(symptoms_path.read_text(encoding="utf-8"))
            self._symptom_items = [
                SymptomItem(id=item["id"], display_name=item["display_name"]) for item in raw_items
            ]
        except Exception:
            logger.exception("Failed to load symptoms metadata from %s", symptoms_path)

    def predict(self, raw_symptoms: str | list[str], top_k: int = 5) -> PredictionOutput:
        """Normalize symptoms and predict top conditions with calibrated confidences."""
        if not self.is_loaded or self._model is None:
            logger.error("Prediction requested while model is not loaded")
            raise ModelNotLoadedError(PREDICTION_UNAVAILABLE_MESSAGE)

        normalized = normalize_symptoms(raw_symptoms, self._symptom_ids)

        features = np.zeros((1, len(self._symptom_ids)), dtype=np.int64)
        for sid in normalized.matched_ids:
            features[0, self._symptom_to_index[sid]] = 1

        try:
            probs = np.asarray(self._model.predict_proba(features)[0], dtype=np.float64)
        except Exception as exc:
            logger.exception("Model inference failed")
            raise PredictionFailedError(PREDICTION_UNAVAILABLE_MESSAGE) from exc

        k = min(max(top_k, 3), len(self._classes))
        top_indices = np.argsort(probs)[::-1][:k]

        conditions = [
            ConditionPrediction(
                name=self._classes[int(idx)],
                confidence=round(float(np.clip(probs[int(idx)], 0.0, 1.0)), 4),
                explanation=explain_condition(
                    class_index=int(idx),
                    matched_symptom_ids=normalized.matched_ids,
                    feature_weights=self._feature_weights,
                    symptom_to_index=self._symptom_to_index,
                    symptom_display_map=self._symptom_display_map,
                ),
            )
            for idx in top_indices
        ]

        urgent = is_urgent_symptom_set(normalized.matched_ids, normalized.positive_tokens)
        return PredictionOutput(
            conditions=conditions,
            unrecognised=normalized.unrecognised,
            urgent=urgent,
            negated=normalized.negated,
            ambiguous=normalized.ambiguous,
        )
