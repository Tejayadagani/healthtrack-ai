"""Repository for CRUD operations on saved symptom checker results."""

from __future__ import annotations

import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from healthtrack.db.models import SavedResult
from healthtrack.schemas import ConditionPrediction, SavedResultResponse, SaveResultRequest


def _to_response(row: SavedResult) -> SavedResultResponse:
    """Convert ORM SavedResult row to Pydantic SavedResultResponse."""
    raw_conditions = json.loads(row.conditions_json)
    conditions = [ConditionPrediction.model_validate(item) for item in raw_conditions]
    unrecognised = [str(item) for item in json.loads(row.unrecognised_json)]
    return SavedResultResponse(
        id=row.id,
        symptoms_input=row.symptoms_input,
        conditions=conditions,
        unrecognised=unrecognised,
        urgent=row.urgent,
        created_at=row.created_at,
    )


class SavedResultRepository:
    """Encapsulates persistence queries for SavedResult."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, payload: SaveResultRequest) -> SavedResultResponse:
        """Persist a new symptom check result and return it."""
        row = SavedResult(
            symptoms_input=payload.symptoms_input,
            conditions_json=json.dumps([c.model_dump() for c in payload.conditions]),
            unrecognised_json=json.dumps(payload.unrecognised),
            urgent=payload.urgent,
        )
        self._session.add(row)
        self._session.commit()
        self._session.refresh(row)
        return _to_response(row)

    def list_all(self) -> list[SavedResultResponse]:
        """Return all saved results ordered newest first."""
        stmt = select(SavedResult).order_by(SavedResult.created_at.desc(), SavedResult.id.desc())
        rows = self._session.scalars(stmt).all()
        return [_to_response(row) for row in rows]

    def delete_by_id(self, result_id: int) -> bool:
        """Delete a saved result by ID; return True if deleted, False if missing."""
        row = self._session.get(SavedResult, result_id)
        if row is None:
            return False
        self._session.delete(row)
        self._session.commit()
        return True
