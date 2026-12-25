from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from backend.agents.module_a_graph import ModuleADeps, build_module_a_graph
from backend.agents.module_c_graph import ModuleCDeps, build_module_c_graph
from backend.agents.watchlist import run_watchlist
from backend.api.container import build_test_container
from backend.api.main import create_app
from backend.core.config import get_settings
from backend.data_layer.market_data import SyntheticMarketData
from backend.data_layer.stock_context import SyntheticStockContext
from backend.db.research_store import MemoryResearchStore
from backend.worker import next_run_time
from tests.agents.helpers import MOMENTUM_SPEC, scripted_llm
from tests.agents.test_module_c import lens_llm

IST = ZoneInfo("Asia/Kolkata")
MARKET = SyntheticMarketData(seed=0, n_days=1800, n_assets=40)


def _seed_store(stocks: SyntheticStockContext) -> MemoryResearchStore:
    """One supported Module A claim, plus the Stock Lens templates (some supported)."""
    store = MemoryResearchStore()
    a = build_module_a_graph(
        ModuleADeps(llm=scripted_llm([MOMENTUM_SPEC]), market=MARKET, store=store, n_boot=50),
        InMemorySaver(),
    )
    a.invoke(
        {"claim": "Past winners keep winning", "run_id": "a"}, {"configurable": {"thread_id": "a"}}
    )
    c = build_module_c_graph(
        ModuleCDeps(llm=lens_llm(), stocks=stocks, store=store, n_placebo=200), InMemorySaver()
    )
    c.invoke(
        {
            "symbol": "TCS",
            "run_id": "c",
            "user_claims": [],
            "use_news": False,
            "use_templates": True,
        },
        {"configurable": {"thread_id": "c"}},
    )
    return store


def test_unchanged_data_means_nothing_has_weakened() -> None:
    stocks = SyntheticStockContext()
    store = _seed_store(stocks)
    ledger_before = list(store.ledger)
    results = run_watchlist(store, MARKET, stocks)
    supported = [h for h in store.hypotheses if (h.verdict or {}).get("verdict") == "supported"]
    assert len(results) == len(supported) >= 3  # only supported claims are watched
    assert {r.module for r in results} == {"A", "C"}
    assert not any(r.weakened for r in results)
    assert all(r.verdict_now == "supported" for r in results)
    # Re-checks are monitoring: they must not add entries to the FDR ledger.
    assert store.ledger == ledger_before
    assert len(store.latest_watch_checks()) == len(results)


def test_claim_is_flagged_when_the_effect_disappears_from_the_data() -> None:
    """Seed with a stock that reacts to earnings, then re-check on a stock with no reaction
    (same symbol, "new data"): the earnings claims must be flagged as weakened."""
    store = _seed_store(SyntheticStockContext(earnings_reaction=0.03))
    results = run_watchlist(store, MARKET, SyntheticStockContext(earnings_reaction=0.0))
    by_claim = {r.claim: r for r in results}
    earnings = [r for claim, r in by_claim.items() if "earnings" in claim]
    assert earnings
    assert all(r.weakened for r in earnings)
    assert all("would now be" in r.reason for r in earnings)
    # The momentum claim's data did not change, so it still holds.
    assert not by_claim["Past winners keep winning"].weakened
    latest = store.latest_watch_checks()
    assert latest[0]["weakened"]  # weakened claims are listed first
    assert latest[0]["verdict_now"] in {"rejected", "inconclusive"}


def test_watchlist_api() -> None:
    key = {"X-API-Key": get_settings().api_key.get_secret_value()}
    container = build_test_container(scripted_llm(lambda _p: MOMENTUM_SPEC))
    with TestClient(create_app(container)) as client:
        client.post("/hypotheses", json={"claim": "Past winners keep winning"}, headers=key)
        assert client.get("/watchlist", headers=key).json()["n_watched"] == 0
        ran = client.post("/watchlist/run", headers=key).json()
        assert ran == {"rechecked": 1, "weakened": 0}
        out = client.get("/watchlist", headers=key).json()
        assert out["n_watched"] == 1
        assert out["checks"][0]["reason"] == "evidence holds on the latest data"
        assert client.get("/watchlist").status_code == 401


def test_worker_schedules_the_next_weekday_run_in_india_time() -> None:
    run_at = dt.time(16, 30)
    # Thursday 12-Nov-2026 10:00 IST -> same day 16:30.
    now = dt.datetime(2026, 11, 12, 10, 0, tzinfo=IST)
    assert next_run_time(now, run_at) == dt.datetime(2026, 11, 12, 16, 30, tzinfo=IST)
    # Thursday 17:00 IST (already past) -> Friday.
    assert next_run_time(now.replace(hour=17), run_at).date() == dt.date(2026, 11, 13)
    # Friday 17:00 IST -> skips the weekend to Monday.
    friday = dt.datetime(2026, 11, 13, 17, 0, tzinfo=IST)
    assert next_run_time(friday, run_at) == dt.datetime(2026, 11, 16, 16, 30, tzinfo=IST)
    # A UTC "now" is converted correctly: 12:00 UTC = 17:30 IST, i.e. already past 16:30.
    utc_now = dt.datetime(2026, 11, 12, 12, 0, tzinfo=dt.UTC)
    assert next_run_time(utc_now, run_at).date() == dt.date(2026, 11, 13)
