"""Registration of Modules B and C with the run manager."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

from backend.agents.llm_provider import LLMProvider
from backend.agents.module_b_graph import ModuleBDeps, build_module_b_graph
from backend.agents.module_c_graph import ModuleCDeps, build_module_c_graph
from backend.agents.run_manager import RunManager
from backend.core.config import Settings
from backend.data_layer.market_data import MarketDataProvider
from backend.data_layer.stock_context import StockContextProvider
from backend.db.research_store import ResearchStore


def summarize_module_b(state: dict[str, Any]) -> dict[str, Any]:
    scores = state.get("scores") or {}
    return {
        "strategy_id": state.get("strategy_id"),
        "trust_score": scores.get("trust_score"),
        "original_sharpe": scores.get("original_sharpe"),
        "corrected_sharpe": scores.get("corrected_sharpe"),
        "n_findings": len(state.get("findings") or []),
    }


def summarize_module_c(state: dict[str, Any]) -> dict[str, Any]:
    """The report card is small (charts stay in each hypothesis), so it is stored on the run."""
    return {"report": state.get("report"), "hypothesis_ids": state.get("hypothesis_ids")}


def register_module_b(
    llm: LLMProvider,
    market: MarketDataProvider,
    store: ResearchStore,
    manager: RunManager,
    checkpointer: BaseCheckpointSaver[Any],
    settings: Settings,
) -> None:
    deps = ModuleBDeps(
        llm=llm,
        market=market,
        store=store,
        seed=settings.engine_seed,
        timeout_s=settings.sandbox_timeout_s,
    )
    manager.register("B", build_module_b_graph(deps, checkpointer), summarize_module_b)


def register_module_c(
    llm: LLMProvider,
    stocks: StockContextProvider,
    store: ResearchStore,
    manager: RunManager,
    checkpointer: BaseCheckpointSaver[Any],
    settings: Settings,
    *,
    n_placebo: int = 2000,
) -> None:
    deps = ModuleCDeps(
        llm=llm, stocks=stocks, store=store, seed=settings.engine_seed, n_placebo=n_placebo
    )
    manager.register("C", build_module_c_graph(deps, checkpointer), summarize_module_c)
