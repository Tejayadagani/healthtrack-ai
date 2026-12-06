"""Symptom prediction endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from healthtrack.api import limiter
from healthtrack.config import Settings
from healthtrack.schemas import PredictRequest, PredictResponse
from healthtrack.services.predictor import SymptomPredictor
from healthtrack.services.summary import generate_plain_language_summary

router = APIRouter(prefix="/api", tags=["predict"])


def _get_rate_limit() -> str:
    """Default rate limit string; overridden via app state settings when configured."""
    return "30/minute"


@router.post("/predict", response_model=PredictResponse)
@limiter.limit(_get_rate_limit)
def predict_conditions(request: Request, payload: PredictRequest) -> PredictResponse:
    """Validate symptoms and return top predicted conditions with explanations."""
    predictor: SymptomPredictor = request.app.state.predictor
    settings: Settings = request.app.state.settings
    result = predictor.predict(payload.symptoms)
    ai_summary = generate_plain_language_summary(result.conditions, settings)
    return PredictResponse(
        conditions=result.conditions,
        unrecognised=result.unrecognised,
        negated=result.negated or [],
        ambiguous=result.ambiguous or [],
        urgent=result.urgent,
        disclaimer=result.disclaimer,
        model_version=predictor.model_version,
        ai_summary=ai_summary,
    )
