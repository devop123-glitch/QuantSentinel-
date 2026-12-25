"""Integration tests against a real Postgres (database `h0_test`). Skipped when unavailable.

.\\scripts\\dev_db.ps1 start        # or: docker compose up -d postgres
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from backend.agents.llm_provider import LLMCallRecord
from backend.agents.module_a_graph import ModuleADeps, build_module_a_graph
from backend.core.config import get_settings
from backend.data_layer.market_data import SyntheticMarketData
from backend.data_layer.store import MarketStore
from backend.data_layer.universe import IndexMembership, MembershipInterval
from backend.db.models import Base
from backend.db.research import LLMCall
from backend.db.research_store import (
    DbCallLogger,
    DbResearchStore,
    DbRunStore,
    HypothesisRecord,
    RunState,
    StrategyRecord,
    TestRecord,
)
from tests.agents.helpers import MOMENTUM_SPEC, scripted_llm

pytestmark = pytest.mark.integration
TEST_URL = make_url(get_settings().database_url).set(database="h0_test")


@pytest.fixture(scope="module")
def sf() -> Iterator[sessionmaker[Session]]:
    engine = create_engine(TEST_URL, connect_args={"connect_timeout": 3})
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Postgres test database h0_test is not reachable")
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False)
    Base.metadata.drop_all(engine)
    engine.dispose()


def _prices(n: int = 30) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=n, name="date")
    close = 100 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1000.0},
        index=idx,
    )


def test_market_store_round_trip_and_idempotent_upserts(sf: sessionmaker[Session]) -> None:
    with sf() as s:
        store = MarketStore(s)
        raw = _prices()
        store.upsert_stocks(pd.DataFrame({"symbol": ["AAA"], "name": ["Triple A"]}))
        assert store.upsert_raw_prices("AAA", raw, "nselib") == 30
        store.upsert_raw_prices("AAA", raw.assign(close=raw["close"] + 1), "nselib")  # overwrite
        s.commit()
        back = store.raw_prices("AAA", "nselib")
        assert len(back) == 30  # same primary keys: updated in place, not duplicated
        assert back["close"].iloc[0] == 101.0

        adjusted = raw.assign(adj_factor=1.0)
        store.replace_adjusted_prices("AAA", adjusted, "nselib")
        store.upsert_macro("NIFTY 50", raw["close"], "nselib")
        store.replace_calendar(raw.index)
        store.replace_membership(
            IndexMembership(
                "NIFTY 50", [MembershipInterval("NIFTY 50", "AAA", None, dt.date(2024, 1, 20))]
            )
        )
        store.upsert_earnings(
            pd.DataFrame(
                {
                    "symbol": ["AAA"],
                    "announced_at": [pd.Timestamp("2024-01-10 16:00", tz="Asia/Kolkata")],
                    "available_from": [dt.date(2024, 1, 11)],
                    "eps": [5.0],
                    "eps_estimate": [4.5],
                    "surprise_pct": [11.1],
                }
            ),
            "yfinance",
        )
        s.commit()

        panel = store.adjusted_panel(["AAA"])
        assert panel.shape == (30, 1)
        assert isinstance(panel.index, pd.DatetimeIndex)
        assert store.macro("NIFTY 50").iloc[-1] == 129.0
        assert store.calendar().is_trading_day(dt.date(2024, 1, 2))
        m = store.membership("NIFTY 50")
        assert m.members_as_of(dt.date(2024, 1, 19)) == {"AAA"}
        assert m.members_as_of(dt.date(2024, 1, 20)) == set()
        assert store.earnings(["AAA"])["surprise_pct"].iloc[0] == 11.1
        fresh = store.freshness()
        assert fresh["prices_last_date"] == str(raw.index[-1].date())
        assert fresh["n_symbols_with_prices"] == 1


def test_research_store_persists_everything_needed_to_reproduce(sf: sessionmaker[Session]) -> None:
    store = DbResearchStore(sf)
    before = len(store.ledger_p_values())
    hyp_id = store.save_hypothesis(
        HypothesisRecord(
            module="A",
            raw_claim="Past winners keep winning",
            status="completed",
            run_id="run-1",
            spec={"signal": {"name": "momentum"}},
            results={"primary_test": {"p_value": 0.01}},
            verdict={
                "verdict": "supported",
                "raw_p": 0.01,
                "adjusted_p": 0.02,
                "rules_version": "1.0.0",
                "reasons": [{"code": "R2", "passed": True}],
            },
            explanation="Text.",
            llm_model="ollama/qwen",
            data_snapshot="snap-1",
            engine_version="0.1.0",
            seed=7,
            ledger_p=0.01,
            tests=[TestRecord("newey_west_mean_return", 2.9, 0.01, 0.0001, 0.0009, {"lags": 8})],
        )
    )
    got = store.get_hypothesis(hyp_id)
    assert got is not None
    assert got["verdict"]["verdict"] == "supported"
    assert got["verdict"]["rules_version"] == "1.0.0"
    assert got["llm_model"] == "ollama/qwen"
    assert len(got["spec_hash"]) == 64
    t = got["tests"][0]
    assert (t["data_snapshot"], t["engine_version"], t["seed"]) == ("snap-1", "0.1.0", 7)
    assert len(store.ledger_p_values()) == before + 1
    assert store.list_hypotheses(module="A")[0]["id"] == hyp_id
    assert store.ledger_entries()[-1]["raw_claim"] == "Past winners keep winning"
    assert store.get_hypothesis(10**9) is None

    # A failed run is stored without a ledger entry.
    store.save_hypothesis(HypothesisRecord(module="A", raw_claim="x" * 10, status="failed"))
    assert len(store.ledger_p_values()) == before + 1


def test_strategy_findings_keep_rule_and_message(sf: sessionmaker[Session]) -> None:
    store = DbResearchStore(sf)
    sid = store.save_strategy(
        StrategyRecord(
            name="demo",
            code="def generate_signals(prices):\n    return prices.shift(-1)\n",
            report={"scores": {"trust_score": 40.0, "deductions": [{"reason": "x", "points": 30}]}},
            findings=[
                {
                    "finding_type": "lookahead",
                    "rule": "negative_shift",
                    "severity": "critical",
                    "line_no": 2,
                    "message": "reads the future",
                    "evidence": {"periods": -1},
                    "confirmed": True,
                    "detector": "static",
                }
            ],
            scores={
                "original_sharpe": 9.0,
                "corrected_sharpe": 0.1,
                "deflated_sharpe": 0.4,
                "pbo": None,
                "trust_score": 40.0,
            },
        )
    )
    got = store.get_strategy(sid)
    assert got is not None
    f = got["findings"][0]
    assert (f["rule"], f["message"], f["line_no"]) == ("negative_shift", "reads the future", 2)
    assert f["evidence"] == {"periods": -1}
    assert got["scores"]["deductions"][0]["points"] == 30
    assert len(got["code_hash"]) == 64
    assert store.list_strategies()[0]["scores"]["trust_score"] == 40.0


def test_run_store_and_llm_audit_log(sf: sessionmaker[Session]) -> None:
    runs = DbRunStore(sf)
    runs.create(RunState(id="run-xyz", module="A", status="running", input={"claim": "c"}))
    runs.add_event("run-xyz", "formalize")
    runs.add_event("run-xyz", "audit_spec")
    runs.update("run-xyz", status="awaiting_clarification", question="Which signal?")
    run = runs.get("run-xyz")
    assert run is not None
    assert [e["node"] for e in run.events] == ["formalize", "audit_spec"]
    assert (run.status, run.question, run.current_node) == (
        "awaiting_clarification",
        "Which signal?",
        "audit_spec",
    )
    assert runs.list()[0].id == "run-xyz"
    assert runs.get("missing") is None

    DbCallLogger(sf).log(
        LLMCallRecord(
            run_id="run-xyz",
            node="formalize",
            provider="ollama",
            model="qwen2.5:7b-instruct",
            prompt_version="formalize_hypothesis.v1",
            input={"prompt": "p"},
            output="{}",
            latency_ms=1234,
            cached=False,
            ok=True,
        )
    )
    with sf() as s:
        row = s.query(LLMCall).filter_by(run_id="run-xyz").one()
        assert (row.node, row.model, row.prompt_version, row.latency_ms) == (
            "formalize",
            "qwen2.5:7b-instruct",
            "formalize_hypothesis.v1",
            1234,
        )


def test_paused_run_survives_a_restart_with_the_postgres_checkpointer(
    sf: sessionmaker[Session],
) -> None:
    """Interrupt for clarification, throw the graph away, build a new one on the same
    checkpointer, and resume: the claim and the question must still be there."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.types import Command
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    conninfo = TEST_URL.set(drivername="postgresql").render_as_string(hide_password=False)
    vague = {"needs_clarification": True, "clarification_question": "Which signal?"}
    market = SyntheticMarketData(seed=0, n_days=1500, n_assets=30)
    store = DbResearchStore(sf)
    config: Any = {"configurable": {"thread_id": f"restart-{dt.datetime.now().timestamp()}"}}

    def graph_with(pool: ConnectionPool[Any], specs: list[dict[str, Any]]):
        saver = PostgresSaver(pool)
        saver.setup()
        deps = ModuleADeps(llm=scripted_llm(specs), market=market, store=store, n_boot=50)
        return build_module_a_graph(deps, saver)

    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    with ConnectionPool(conninfo, min_size=1, max_size=2, kwargs=kwargs, open=True) as pool:
        first = graph_with(pool, [vague])
        out = first.invoke({"claim": "Good stocks go up", "run_id": "r"}, config)
        assert "__interrupt__" in out
    # "Restart": a brand-new pool, saver and graph object.
    with ConnectionPool(conninfo, min_size=1, max_size=2, kwargs=kwargs, open=True) as pool:
        second = graph_with(pool, [MOMENTUM_SPEC])
        snapshot = second.get_state(config)
        assert snapshot.next == ("clarify",)
        assert snapshot.values["claim"] == "Good stocks go up"
        final = second.invoke(Command(resume="12-month momentum"), config)
        assert final["status"] == "completed"
        assert final["clarifications"][0] == {
            "question": "Which signal?",
            "answer": "12-month momentum",
        }


def test_ledger_keeps_one_entry_per_distinct_hypothesis(sf: sessionmaker[Session]) -> None:
    store = DbResearchStore(sf)
    key = {"module": "A", "universe": "U", "signal_name": f"sig-{dt.datetime.now().timestamp()}"}

    def record(p: float, claim: str) -> HypothesisRecord:
        return HypothesisRecord(
            module="A",
            raw_claim=claim,
            status="completed",
            test_key=key,
            spec={"wording": claim},
            ledger_p=p,
        )

    before = len(store.ledger_by_key())
    first = store.save_hypothesis(record(0.04, "first wording of the claim"))
    second = store.save_hypothesis(record(0.03, "second wording of the claim"))
    ledger = store.ledger_by_key()
    assert len(ledger) == before + 1  # two runs, one hypothesis
    assert 0.03 in ledger.values()  # the entry now carries the newest p-value
    assert 0.04 not in ledger.values()
    entry = next(e for e in store.ledger_entries() if e["p_value"] == 0.03)
    assert entry["hypothesis_id"] == second != first
    # Both runs remain on record as hypotheses.
    assert store.get_hypothesis(first) is not None
