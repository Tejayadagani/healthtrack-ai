"""Repository for session-scoped CRUD operations on saved symptom checker results."""

from __future__ import annotations

import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from healthtrack.db.models import SavedResult
from healthtrack.schemas import ConditionPrediction, SavedResultResponse


def _to_response(row: SavedResult) -> SavedResultResponse:
    """Convert ORM SavedResult row to Pydantic SavedResultResponse without exposing session_id."""
    raw_conditions = json.loads(row.conditions_json)
    conditions = [ConditionPrediction.model_validate(item) for item in raw_conditions]
    unrecognised = [str(item) for item in json.loads(row.unrecognised_json)]
    return SavedResultResponse(
        id=row.id,
        symptoms_input=row.symptoms_input,
        conditions=conditions,
        unrecognised=unrecognised,
        urgent=row.urgent,
        model_version=row.model_version,
        created_at=row.created_at,
    )


class SavedResultRepository:
    """Encapsulates session-scoped persistence queries for SavedResult."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        *,
        session_id: str,
        model_version: str,
        symptoms_input: str,
        conditions: list[ConditionPrediction],
        unrecognised: list[str],
        urgent: bool,
    ) -> SavedResultResponse:
        """Persist a new server-verified symptom check result for a session."""
        row = SavedResult(
            session_id=session_id,
            model_version=model_version,
            symptoms_input=symptoms_input,
            conditions_json=json.dumps([c.model_dump() for c in conditions]),
            unrecognised_json=json.dumps(unrecognised),
            urgent=urgent,
        )
        self._session.add(row)
        self._session.commit()
        self._session.refresh(row)
        return _to_response(row)

    def list_all(self, session_id: str) -> list[SavedResultResponse]:
        """Return saved results belonging to session_id ordered newest first."""
        stmt = (
            select(SavedResult)
            .where(SavedResult.session_id == session_id)
            .order_by(SavedResult.created_at.desc(), SavedResult.id.desc())
        )
        rows = self._session.scalars(stmt).all()
        return [_to_response(row) for row in rows]

    def delete_by_id(self, result_id: int, session_id: str) -> bool:
        """Delete a saved result owned by session_id; return True if deleted."""
        stmt = select(SavedResult).where(
            SavedResult.id == result_id,
            SavedResult.session_id == session_id,
        )
        row = self._session.scalars(stmt).first()
        if row is None:
            return False
        self._session.delete(row)
        self._session.commit()
        return True
