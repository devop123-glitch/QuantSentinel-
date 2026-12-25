"""Module A endpoints, run status, history and meta information."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.agents.llm_provider import OllamaProvider, is_ollama_available
from backend.agents.module_a_graph import describe_signals
from backend.agents.run_manager import RunNotResumable
from backend.agents.schemas import HypothesisSpec
from backend.agents.watchlist import run_watchlist
from backend.api.common import RUN_LIMIT, ContainerDep, limiter, require_api_key
from backend.engine import ENGINE_VERSION
from backend.engine.multiple_testing import benjamini_hochberg
from backend.engine.signals import SIGNAL_REGISTRY
from backend.engine.verdict_rules import RULES_VERSION

router = APIRouter(dependencies=[Depends(require_api_key)])

DISCLAIMER = (
    "H₀ reports whether a claim is statistically supported by historical data. It does not "
    "provide investment advice or buy, sell or hold recommendations."
)


class ClaimRequest(BaseModel):
    claim: str = Field(min_length=8, max_length=600, description="A claim about stock returns")
    spec: HypothesisSpec | None = Field(
        default=None,
        description=(
            "Optional: the test specification, written by you. When given, the LLM formalise "
            "step is skipped; the spec still has to pass the same deterministic audit."
        ),
    )


class ClarifyRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=600)


class RunStarted(BaseModel):
    run_id: str
    status: str = "running"


@router.post("/hypotheses", response_model=RunStarted, status_code=202, tags=["hypotheses"])
@limiter.limit(RUN_LIMIT)
def start_hypothesis(request: Request, body: ClaimRequest, c: ContainerDep) -> RunStarted:
    state: dict[str, Any] = {"claim": body.claim.strip()}
    if body.spec is not None:
        if body.spec.needs_clarification:
            raise HTTPException(400, "a spec you supply yourself cannot ask for clarification")
        state |= {"spec": body.spec.model_dump(mode="json"), "spec_source": "user"}
    run_id = c.run_manager.start("A", state)
    return RunStarted(run_id=run_id)


@router.post(
    "/hypotheses/{run_id}/clarify", response_model=RunStarted, status_code=202, tags=["hypotheses"]
)
@limiter.limit(RUN_LIMIT)
def clarify(request: Request, run_id: str, body: ClarifyRequest, c: ContainerDep) -> RunStarted:
    try:
        c.run_manager.resume(run_id, body.answer.strip())
    except KeyError:
        raise HTTPException(404, f"run {run_id} not found") from None
    except RunNotResumable as exc:
        raise HTTPException(409, str(exc)) from None
    return RunStarted(run_id=run_id)


@router.get("/hypotheses/{hypothesis_id}", tags=["hypotheses"])
def get_hypothesis(hypothesis_id: int, c: ContainerDep) -> dict[str, Any]:
    hyp = c.store.get_hypothesis(hypothesis_id)
    if hyp is None:
        raise HTTPException(404, f"hypothesis {hypothesis_id} not found")
    return {**hyp, "disclaimer": DISCLAIMER}


@router.get("/hypotheses", tags=["hypotheses"])
def list_hypotheses(
    c: ContainerDep, module: str | None = None, symbol: str | None = None, limit: int = 200
) -> list[dict[str, Any]]:
    return c.store.list_hypotheses(module=module, symbol=symbol, limit=min(limit, 500))


@router.get("/runs/{run_id}/status", tags=["runs"])
def run_status(run_id: str, c: ContainerDep) -> dict[str, Any]:
    run = c.runs.get(run_id)
    if run is None:
        raise HTTPException(404, f"run {run_id} not found")
    return vars(run)


@router.get("/runs", tags=["runs"])
def list_runs(c: ContainerDep, limit: int = 100) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in vars(r).items() if k != "events"} for r in c.runs.list(min(limit, 500))
    ]


@router.get("/history/ledger", tags=["history"])
def fdr_ledger(c: ContainerDep) -> dict[str, Any]:
    """Every hypothesis ever tested, with its *current* BH-adjusted p-value.

    The adjusted value shown here can be higher than the one stored with the verdict: each
    new test enlarges the family being corrected for.
    """
    entries = c.store.ledger_entries()
    adjusted = benjamini_hochberg([e["p_value"] for e in entries]) if entries else np.array([])
    for e, adj in zip(entries, adjusted, strict=True):
        e["adjusted_p_now"] = float(adj)
    n_sig_raw = sum(1 for e in entries if e["p_value"] < 0.05)
    n_sig_adj = sum(1 for e in entries if e["adjusted_p_now"] < 0.05)
    return {
        "n_tested": len(entries),
        "n_raw_p_below_0.05": n_sig_raw,
        "n_adjusted_p_below_0.05": n_sig_adj,
        "expected_false_positives_at_0.05_if_all_null": round(0.05 * len(entries), 2),
        "entries": entries,
    }


@router.get("/watchlist", tags=["history"])
def watchlist(c: ContainerDep) -> dict[str, Any]:
    """Latest re-test of every previously supported claim (weakened ones first)."""
    checks = c.store.latest_watch_checks()
    return {
        "n_watched": len(checks),
        "n_weakened": sum(1 for x in checks if x["weakened"]),
        "checks": checks,
    }


@router.post("/watchlist/run", tags=["history"])
@limiter.limit(RUN_LIMIT)
def watchlist_run(request: Request, c: ContainerDep) -> dict[str, Any]:
    """Re-test supported claims now, on data already ingested (the worker does this daily).

    Deterministic: no LLM call and no external data fetch happens here.
    """
    results = run_watchlist(c.store, c.market, c.stocks, seed=c.settings.engine_seed)
    return {"rechecked": len(results), "weakened": sum(1 for r in results if r.weakened)}


@router.get("/data/freshness", tags=["data"])
def data_freshness(c: ContainerDep) -> dict[str, Any]:
    try:
        return c.freshness()
    except Exception as exc:
        raise HTTPException(503, f"data store unavailable: {type(exc).__name__}") from None


@router.get("/meta", tags=["meta"])
def meta(c: ContainerDep) -> dict[str, Any]:
    return {
        "tagline": "The LLM proposes. Statistics disposes.",
        "disclaimer": DISCLAIMER,
        "engine_version": ENGINE_VERSION,
        "rules_version": RULES_VERSION,
        "universes": c.market.universes(),
        "signals": [
            {
                "name": n,
                "description": s.description,
                "params": {k: vars(p) for k, p in s.params.items()},
            }
            for n, s in SIGNAL_REGISTRY.items()
        ],
        "signals_text": describe_signals(),
        "llm": {
            "provider": c.llm.name,
            "model": c.llm.model,
            # A local Ollama server may simply not be running; say so instead of letting the
            # first run discover it. (Cloud providers are assumed reachable.)
            "available": (
                is_ollama_available(c.llm.base_url, timeout=1.0)
                if isinstance(c.llm, OllamaProvider)
                else True
            ),
        },
    }
