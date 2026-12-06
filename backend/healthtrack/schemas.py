"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, StrictStr


class PredictRequest(BaseModel):
    """Request body for POST /api/predict."""

    symptoms: StrictStr | list[StrictStr]


class ConditionPrediction(BaseModel):
    """Single predicted condition with calibrated confidence and contributing symptoms."""

    name: str
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: list[str] = Field(default_factory=list)


class AISummary(BaseModel):
    """Optional plain-language summary generated when explicitly enabled."""

    overview: str
    questions_for_doctor: list[str]
    disclaimer: str


class PredictResponse(BaseModel):
    """Response body for POST /api/predict."""

    conditions: list[ConditionPrediction]
    unrecognised: list[str] = Field(default_factory=list)
    negated: list[str] = Field(default_factory=list)
    ambiguous: list[str] = Field(default_factory=list)
    urgent: bool = False
    disclaimer: str
    model_version: str = ""
    ai_summary: AISummary | None = None


class SymptomItem(BaseModel):
    """Symptom option returned by GET /api/symptoms."""

    id: str
    display_name: str


class SaveResultRequest(BaseModel):
    """Authoritative save payload; predictions are always recomputed server-side."""

    symptoms_input: StrictStr = Field(min_length=1, max_length=500)
    model_version: StrictStr | None = Field(default=None, max_length=128)


class SavedResultResponse(BaseModel):
    """Persisted symptom check result returned by GET/POST /api/results."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    symptoms_input: str
    conditions: list[ConditionPrediction]
    unrecognised: list[str]
    urgent: bool
    model_version: str = ""
    created_at: datetime


class HealthResponse(BaseModel):
    """Response body for GET /api/health."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    symptom_count: int = 0


class ErrorResponse(BaseModel):
    """Uniform error payload returned by API exception handlers."""

    detail: str
    error_code: str
    hint: str | None = None
