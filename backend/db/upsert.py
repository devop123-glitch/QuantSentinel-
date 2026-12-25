"""Dialect-aware bulk upsert (INSERT ... ON CONFLICT DO UPDATE) for Postgres and SQLite."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import FromClause

_BATCH = 2000


def upsert(
    session: Session,
    table: FromClause,
    rows: Sequence[dict[str, Any]],
    conflict_cols: Sequence[str],
) -> int:
    """Insert ``rows``; on a conflict on ``conflict_cols`` overwrite the other columns."""
    if not rows:
        return 0
    dialect = session.get_bind().dialect.name
    insert_fn: Any = {"postgresql": postgresql.insert, "sqlite": sqlite.insert}.get(dialect)
    if insert_fn is None:
        raise NotImplementedError(f"upsert not implemented for dialect {dialect}")
    for i in range(0, len(rows), _BATCH):
        batch = rows[i : i + _BATCH]
        stmt = insert_fn(table).values(batch)
        update_cols = {c: stmt.excluded[c] for c in batch[0] if c not in conflict_cols}
        stmt = (
            stmt.on_conflict_do_update(index_elements=list(conflict_cols), set_=update_cols)
            if update_cols
            else stmt.on_conflict_do_nothing(index_elements=list(conflict_cols))
        )
        session.execute(stmt)
    return len(rows)
