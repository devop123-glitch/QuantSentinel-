"""Portable column types: JSONB on Postgres, JSON elsewhere (SQLite in unit tests)."""

from __future__ import annotations

from sqlalchemy import JSON
from sqlalchemy.dialects.postgresql import JSONB

JSONType = JSON().with_variant(JSONB(), "postgresql")
