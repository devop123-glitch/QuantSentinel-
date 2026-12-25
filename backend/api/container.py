"""Application container: builds and wires every long-lived dependency once.

Routers reach dependencies through ``request.app.state.container``; tests build the same
container with in-memory stores, a fake LLM and synthetic data, so the HTTP layer is tested
without Postgres or a model.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from backend.agents.llm_provider import LLMProvider, get_provider
from backend.agents.module_a_graph import ModuleADeps, build_module_a_graph
from backend.agents.run_manager import RunManager
from backend.api.container_modules import register_module_b, register_module_c
from backend.core.config import Settings, get_settings
from backend.data_layer.market_data import (
    CompositeMarketData,
    DbMarketData,
    MarketDataProvider,
    SyntheticMarketData,
)
from backend.data_layer.stock_context import (
    DbStockContext,
    StockContextProvider,
    SyntheticStockContext,
)
from backend.db.research_store import (
    DbCallLogger,
    DbResearchStore,
    DbRunStore,
    MemoryResearchStore,
    MemoryRunStore,
    ResearchStore,
    RunStore,
)

log = logging.getLogger(__name__)


def summarize_module_a(state: dict[str, Any]) -> dict[str, Any]:
    verdict = state.get("verdict") or {}
    return {
        "hypothesis_id": state.get("hypothesis_id"),
        "verdict": verdict.get("verdict"),
        "has_explanation": bool(state.get("explanation")),
    }


@dataclass
class Container:
    settings: Settings
    llm: LLMProvider
    market: MarketDataProvider
    store: ResearchStore
    runs: RunStore
    run_manager: RunManager
    freshness: Callable[[], dict[str, Any]]
    stocks: StockContextProvider
    stock_api: Any = None  # StockQueries, set when a database is available
    _closers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for fn in reversed(self._closers):
            try:
                fn()
            except Exception:
                log.exception("error while closing a resource")


def _postgres_checkpointer(
    settings: Settings,
) -> tuple[BaseCheckpointSaver[Any], Callable[[], None]]:
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    conninfo = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    pool: ConnectionPool[Any] = ConnectionPool(
        conninfo,
        max_size=8,
        open=True,
        timeout=5,  # fail fast when Postgres is down instead of hanging startup
        # Test each connection before handing it out (like SQLAlchemy's pool_pre_ping): a
        # serverless Postgres such as Neon closes idle connections when it scales to zero,
        # and a stale one would fail the run with AdminShutdown.
        check=ConnectionPool.check_connection,
        # autocommit + dict rows are what PostgresSaver expects from its connections.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    saver = PostgresSaver(pool)
    saver.setup()  # creates the checkpoint tables on first use (idempotent)
    return saver, pool.close


def register_graphs(
    c_llm: LLMProvider,
    market: MarketDataProvider,
    store: ResearchStore,
    manager: RunManager,
    checkpointer: BaseCheckpointSaver[Any],
    settings: Settings,
    stocks: StockContextProvider,
    *,
    n_boot: int = 2000,
    n_placebo: int = 2000,
) -> None:
    deps_a = ModuleADeps(
        llm=c_llm, market=market, store=store, seed=settings.engine_seed, n_boot=n_boot
    )
    manager.register("A", build_module_a_graph(deps_a, checkpointer), summarize_module_a)
    register_module_b(c_llm, market, store, manager, checkpointer, settings)
    register_module_c(c_llm, stocks, store, manager, checkpointer, settings, n_placebo=n_placebo)


def build_container(settings: Settings | None = None) -> Container:
    """Production wiring: Postgres stores, configured LLM, real + synthetic market data."""
    from backend.core.db import get_sessionmaker
    from backend.data_layer.stock_queries import StockQueries
    from backend.data_layer.store import MarketStore

    s = settings or get_settings()
    sf = get_sessionmaker()
    closers: list[Callable[[], None]] = []
    llm = get_provider(s, call_logger=DbCallLogger(sf))
    market = CompositeMarketData(DbMarketData(sf), SyntheticMarketData(seed=s.engine_seed))
    store = DbResearchStore(sf)
    runs = DbRunStore(sf)
    executor: Executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="h0-run")
    closers.append(lambda: executor.shutdown(wait=False, cancel_futures=True))
    manager = RunManager(runs, executor)

    checkpointer: BaseCheckpointSaver[Any]
    if s.checkpointer == "postgres":
        try:
            checkpointer, close_pool = _postgres_checkpointer(s)
            closers.append(close_pool)
        except Exception as exc:
            # Stay up without durable checkpoints rather than refuse to start; /health
            # already reports the database as unavailable in this situation.
            log.error("Postgres checkpointer unavailable (%s); using in-memory checkpoints", exc)
            checkpointer = InMemorySaver()
    else:
        checkpointer = InMemorySaver()
    stocks = DbStockContext(sf)
    register_graphs(llm, market, store, manager, checkpointer, s, stocks)

    def freshness() -> dict[str, Any]:
        with sf() as session:
            return MarketStore(session).freshness()

    return Container(
        settings=s,
        llm=llm,
        market=market,
        store=store,
        runs=runs,
        run_manager=manager,
        freshness=freshness,
        stocks=stocks,
        stock_api=StockQueries(sf),
        _closers=closers,
    )


def build_test_container(
    llm: LLMProvider,
    market: MarketDataProvider | None = None,
    settings: Settings | None = None,
    stock_api: Any = None,
    stocks: StockContextProvider | None = None,
) -> Container:
    """In-memory wiring: runs execute inline, nothing touches Postgres."""
    s = settings or get_settings()
    mkt = market or SyntheticMarketData(seed=0, n_days=1800, n_assets=40)
    store = MemoryResearchStore()
    runs = MemoryRunStore()
    manager = RunManager(runs, executor=None)
    stock_ctx = stocks or SyntheticStockContext()
    register_graphs(
        llm,
        mkt,
        store,
        manager,
        InMemorySaver(),
        s,
        stock_ctx,
        n_boot=100,
        n_placebo=300,
    )
    return Container(
        settings=s,
        llm=llm,
        market=mkt,
        store=store,
        runs=runs,
        run_manager=manager,
        freshness=lambda: {"prices_last_date": None, "note": "in-memory test container"},
        stocks=stock_ctx,
        stock_api=stock_api,
    )
