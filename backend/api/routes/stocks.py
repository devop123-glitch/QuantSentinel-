"""Stock endpoints: search, profile, and the Stock Lens run (Module C)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.api.common import RUN_LIMIT, ContainerDep, limiter, require_api_key
from backend.api.routes.hypotheses import DISCLAIMER, RunStarted

router = APIRouter(prefix="/stocks", tags=["stocks"], dependencies=[Depends(require_api_key)])


class LensRequest(BaseModel):
    claims: list[str] = Field(
        default_factory=list, max_length=5, description="Optional user claims about the stock"
    )
    use_news: bool = True
    use_templates: bool = True


def _stock_api(c: ContainerDep) -> Any:
    if c.stock_api is None:
        raise HTTPException(503, "stock data is not available")
    return c.stock_api


@router.get("/search")
def search(c: ContainerDep, q: str = "", limit: int = 20) -> list[dict[str, Any]]:
    return list(_stock_api(c).search(q, min(limit, 50)))


@router.get("/{symbol}")
def profile(symbol: str, c: ContainerDep, years: float = 5.0) -> dict[str, Any]:
    out = _stock_api(c).profile(symbol, years=min(max(years, 0.5), 10.0))
    if out is None:
        raise HTTPException(404, f"stock {symbol.upper()} not found")
    return {**out, "disclaimer": DISCLAIMER}


@router.post("/{symbol}/lens", response_model=RunStarted, status_code=202)
@limiter.limit(RUN_LIMIT)
def start_lens(request: Request, symbol: str, body: LensRequest, c: ContainerDep) -> RunStarted:
    if "C" not in c.run_manager.modules():
        raise HTTPException(503, "Stock Lens is not available")
    claims = [x.strip() for x in body.claims if x.strip()]
    run_id = c.run_manager.start(
        "C",
        {
            "symbol": symbol.upper(),
            "user_claims": claims,
            "use_news": body.use_news,
            "use_templates": body.use_templates,
        },
    )
    return RunStarted(run_id=run_id)


@router.get("/{symbol}/reports")
def lens_reports(symbol: str, c: ContainerDep, limit: int = 100) -> list[dict[str, Any]]:
    """Previously tested claims for this stock (newest first)."""
    return c.store.list_hypotheses(module="C", symbol=symbol.upper(), limit=min(limit, 500))
