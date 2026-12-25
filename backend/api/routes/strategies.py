"""Module B endpoints: upload strategy code for the Backtest Critic."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.api.common import RUN_LIMIT, ContainerDep, limiter, require_api_key
from backend.api.routes.hypotheses import DISCLAIMER, RunStarted

router = APIRouter(
    prefix="/strategies", tags=["strategies"], dependencies=[Depends(require_api_key)]
)

MAX_CODE_CHARS = 60_000


class StrategyUpload(BaseModel):
    name: str = Field(default="strategy", min_length=1, max_length=200)
    code: str = Field(
        min_length=20,
        max_length=MAX_CODE_CHARS,
        description="Python source implementing generate_signals(prices)",
    )
    universe: str = "NIFTY 50"
    use_llm_review: bool = True


@router.post("", response_model=RunStarted, status_code=202)
@limiter.limit(RUN_LIMIT)
def upload_strategy(request: Request, body: StrategyUpload, c: ContainerDep) -> RunStarted:
    if "B" not in c.run_manager.modules():
        raise HTTPException(503, "Backtest Critic is not available")
    if body.universe not in c.market.universes():
        raise HTTPException(
            400, f"unknown universe '{body.universe}'; available: {c.market.universes()}"
        )
    run_id = c.run_manager.start(
        "B",
        {
            "name": body.name,
            "code": body.code,
            "universe": body.universe,
            "use_llm_review": body.use_llm_review,
        },
    )
    return RunStarted(run_id=run_id)


@router.get("")
def list_strategies(c: ContainerDep, limit: int = 100) -> list[dict[str, Any]]:
    return c.store.list_strategies(min(limit, 500))


@router.get("/{strategy_id}")
def get_strategy(strategy_id: int, c: ContainerDep) -> dict[str, Any]:
    out = c.store.get_strategy(strategy_id)
    if out is None:
        raise HTTPException(404, f"strategy {strategy_id} not found")
    return {**out, "disclaimer": DISCLAIMER}
