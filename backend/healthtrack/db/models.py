"""SQLAlchemy 2.0 ORM models."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base class."""


class SavedResult(Base):
    """Persisted symptom checker result scoped to an anonymous session."""

    __tablename__ = "saved_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    symptoms_input: Mapped[str] = mapped_column(String(500), nullable=False)
    conditions_json: Mapped[str] = mapped_column(Text, nullable=False)
    unrecognised_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    urgent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
