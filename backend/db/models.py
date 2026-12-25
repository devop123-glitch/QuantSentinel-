"""ORM models. Tables are added in the phase that first needs them (see DECISIONS.md, D-005).

Import every model module here so `Base.metadata` is complete when Alembic autogenerates.
"""

from __future__ import annotations

from backend.db import market, research
from backend.db.base import Base

__all__ = ["Base", "market", "research"]
