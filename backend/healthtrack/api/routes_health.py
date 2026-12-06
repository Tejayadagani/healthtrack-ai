"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from healthtrack.schemas import HealthResponse
from healthtrack.services.predictor import SymptomPredictor

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return service health and ML model readiness."""
    predictor: SymptomPredictor = request.app.state.predictor
    return HealthResponse(
        status="ok" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        model_name=predictor.model_name,
        symptom_count=predictor.symptom_count,
    )
