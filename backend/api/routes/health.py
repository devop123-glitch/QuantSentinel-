"""Health check.

`/health` always returns 200 while the process is alive and reports each dependency's state
separately. A down database gives `status="degraded"` rather than a 5xx, so an orchestrator
does not restart a healthy API process because Postgres is briefly unavailable.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from backend import __version__
from backend.core.db import ping_database
from backend.engine import ENGINE_VERSION

router = APIRouter(tags=["health"])

ComponentStatus = Literal["ok", "unavailable"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    engine_version: str
    database: ComponentStatus


async def database_status() -> ComponentStatus:
    # ping_database is blocking I/O; keep it off the event loop.
    ok = await run_in_threadpool(ping_database)
    return "ok" if ok else "unavailable"


@router.get("/health", response_model=HealthResponse)
async def health(
    database: Annotated[ComponentStatus, Depends(database_status)],
) -> HealthResponse:
    return HealthResponse(
        status="ok" if database == "ok" else "degraded",
        version=__version__,
        engine_version=ENGINE_VERSION,
        database=database,
    )
