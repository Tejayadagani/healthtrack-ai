"""SQLAlchemy engine, session management, and non-destructive SQLite migrations."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Request
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from healthtrack.db.models import Base


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or standard RDBMS URLs."""
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(database_url, connect_args=connect_args, future=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a sessionmaker bound to the provided engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _migrate_saved_results_schema(engine: Engine) -> None:
    """Add new ownership/version columns to legacy tables without deleting existing rows."""
    inspector = inspect(engine)
    if not inspector.has_table("saved_results"):
        return

    existing_cols = {col["name"] for col in inspector.get_columns("saved_results")}
    with engine.begin() as conn:
        if "session_id" not in existing_cols:
            conn.execute(
                text(
                    "ALTER TABLE saved_results "
                    "ADD COLUMN session_id VARCHAR(128) NOT NULL DEFAULT '__legacy__'"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_saved_results_session_id "
                    "ON saved_results (session_id)"
                )
            )
        if "model_version" not in existing_cols:
            conn.execute(
                text(
                    "ALTER TABLE saved_results "
                    "ADD COLUMN model_version VARCHAR(128) NOT NULL DEFAULT ''"
                )
            )


def init_db(engine: Engine) -> None:
    """Create database tables and apply non-destructive schema migrations."""
    Base.metadata.create_all(bind=engine)
    _migrate_saved_results_schema(engine)


def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a database session tied to the FastAPI app state."""
    session_factory: sessionmaker[Session] = request.app.state.session_factory
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
