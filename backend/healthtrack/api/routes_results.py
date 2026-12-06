"""CRUD endpoints for saved symptom check results."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from healthtrack.db.repositories import SavedResultRepository
from healthtrack.db.session import get_db
from healthtrack.schemas import SavedResultResponse, SaveResultRequest

router = APIRouter(prefix="/api/results", tags=["results"])


@router.post("", response_model=SavedResultResponse, status_code=status.HTTP_201_CREATED)
def save_result(
    payload: SaveResultRequest,
    db: Session = Depends(get_db),
) -> SavedResultResponse:
    """Save a symptom checker prediction result to SQLite."""
    repo = SavedResultRepository(db)
    return repo.create(payload)


@router.get("", response_model=list[SavedResultResponse])
def list_results(db: Session = Depends(get_db)) -> list[SavedResultResponse]:
    """List saved symptom checker results ordered newest first."""
    repo = SavedResultRepository(db)
    return repo.list_all()


@router.delete("/{result_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_result(result_id: int, db: Session = Depends(get_db)) -> Response:
    """Delete a saved result by ID."""
    repo = SavedResultRepository(db)
    deleted = repo.delete_by_id(result_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Saved result not found",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
