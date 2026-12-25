"""Database engine and session factory (SQLAlchemy 2.0 style).

The engine is created lazily so that importing this module never opens a connection —
unit tests and the pure statistical engine must run without a database.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,  # drop dead connections after a Postgres restart
        # Fail fast instead of hanging a request when Postgres is down.
        connect_args={"connect_timeout": 3},
    )


@lru_cache(maxsize=1)
def get_sessionmaker() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed."""
    session = get_sessionmaker()()
    try:
        yield session
    finally:
        session.close()


def ping_database() -> bool:
    """Return True if Postgres answers `SELECT 1`, False otherwise (never raises)."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
