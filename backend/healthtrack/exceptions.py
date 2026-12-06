"""Domain exceptions and exact user-facing error strings."""

from __future__ import annotations

EMPTY_SYMPTOMS_MESSAGE = "Please enter at least one symptom"
PREDICTION_UNAVAILABLE_MESSAGE = "Unable to predict conditions at this time"


class HealthTrackError(Exception):
    """Base application exception."""


class EmptySymptomsError(HealthTrackError):
    """Raised when symptom input is empty, whitespace-only, or punctuation-only."""

    def __init__(self, message: str = EMPTY_SYMPTOMS_MESSAGE) -> None:
        super().__init__(message)


class InputTooLongError(HealthTrackError):
    """Raised when symptom input exceeds character or symptom count limits."""


class NoPredictionError(HealthTrackError):
    """Raised when no positive recognised symptoms exist (input-level 422 failure)."""

    def __init__(
        self,
        message: str = PREDICTION_UNAVAILABLE_MESSAGE,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.hint = hint


class ModelNotLoadedError(HealthTrackError):
    """Raised when the ML model artifact is missing, corrupted, or uninitialized (503)."""

    def __init__(self, message: str = PREDICTION_UNAVAILABLE_MESSAGE) -> None:
        super().__init__(message)


class PredictionFailedError(HealthTrackError):
    """Raised when classifier inference fails unexpectedly at runtime (500)."""

    def __init__(self, message: str = PREDICTION_UNAVAILABLE_MESSAGE) -> None:
        super().__init__(message)


class ModelVersionMismatchError(HealthTrackError):
    """Raised when a client attempts to save a prediction from a stale model version (409)."""

    def __init__(
        self,
        message: str = (
            "The prediction model was updated. Please refresh your prediction before saving."
        ),
    ) -> None:
        super().__init__(message)
