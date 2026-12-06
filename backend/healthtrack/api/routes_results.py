"""Session-scoped CRUD endpoints for saved symptom check results."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from healthtrack.api.session_cookie import get_or_issue_session_id, get_valid_session_id
from healthtrack.db.repositories import SavedResultRepository
from healthtrack.db.session import get_db
from healthtrack.exceptions import PREDICTION_UNAVAILABLE_MESSAGE, ModelNotLoadedError
from healthtrack.schemas import SavedResultResponse, SaveResultRequest
from healthtrack.services.predictor import SymptomPredictor

router = APIRouter(prefix="/api/results", tags=["results"])


@router.post("", response_model=SavedResultResponse, status_code=status.HTTP_201_CREATED)
def save_result(
    request: Request,
    response: Response,
    payload: SaveResultRequest,
    db: Session = Depends(get_db),
) -> SavedResultResponse:
    """Recompute predictions server-side and save them under the caller's signed session."""
    predictor: SymptomPredictor = request.app.state.predictor
    if not predictor.is_loaded:
        raise ModelNotLoadedError(PREDICTION_UNAVAILABLE_MESSAGE)

    if payload.model_version is not None and payload.model_version != predictor.model_version:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "The prediction model was updated. Please refresh your prediction before saving."
            ),
        )

    recomputed = predictor.predict(payload.symptoms_input)
    session_id = get_or_issue_session_id(request, response)
    repo = SavedResultRepository(db)
    return repo.create(
        session_id=session_id,
        model_version=predictor.model_version,
        symptoms_input=payload.symptoms_input.strip(),
        conditions=recomputed.conditions,
        unrecognised=recomputed.unrecognised,
        urgent=recomputed.urgent,
    )


@router.get("", response_model=list[SavedResultResponse])
def list_results(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> list[SavedResultResponse]:
    """List saved symptom checker results belonging exclusively to the current session."""
    session_id = get_valid_session_id(request)
    if session_id is None:
        get_or_issue_session_id(request, response)
        return []
    repo = SavedResultRepository(db)
    return repo.list_all(session_id)


@router.delete("/{result_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_result(
    result_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> Response:
    """Delete a saved result owned by the current session; return 404 otherwise."""
    session_id = get_valid_session_id(request)
    if session_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Saved result not found",
        )
    repo = SavedResultRepository(db)
    deleted = repo.delete_by_id(result_id, session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Saved result not found",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
