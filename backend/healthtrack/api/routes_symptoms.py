"""Symptoms vocabulary endpoint for chips and autocomplete."""

from __future__ import annotations

from fastapi import APIRouter, Request

from healthtrack.schemas import SymptomItem
from healthtrack.services.predictor import SymptomPredictor

router = APIRouter(prefix="/api", tags=["symptoms"])


@router.get("/symptoms", response_model=list[SymptomItem])
def list_symptoms(request: Request) -> list[SymptomItem]:
    """Return all supported symptom IDs and display names."""
    predictor: SymptomPredictor = request.app.state.predictor
    return predictor.get_symptoms()
