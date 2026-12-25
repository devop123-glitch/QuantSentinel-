from __future__ import annotations

import json
from typing import Any

import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver

from backend.agents.llm_provider import FakeProvider
from backend.agents.module_c_graph import ModuleCDeps, build_module_c_graph, run_stock_test
from backend.agents.schemas import StockClaimSpec
from backend.agents.stock_audit import audit_stock_claim, template_claims
from backend.data_layer.sources.rss_source import parse_feed
from backend.data_layer.stock_context import StockUnavailable, SyntheticStockContext
from backend.db.research_store import MemoryResearchStore
from backend.engine.stock_tests import macro_change

NEWS = [
    {
        "headline": "TCS beats Q2 estimates, shares jump",
        "published_at": "2026-10-09",
        "source": "Example Times",
    }
]
DEFENSIVE = {
    "symbol": "TCS",
    "test_type": "rolling_beta",
    "parameters": {"window": 252, "null_value": 1},
    "expected_direction": "negative",
    "claim_text": "TCS has a market beta below 1.",
}
PROSE = "The test was run on the stock's own history.\n\nIt does not predict future returns."


def lens_llm(
    specs: list[dict[str, Any]] | None = None,
    news_claims: list[str] | None = None,
    prose: list[str] | None = None,
) -> FakeProvider:
    spec_iter = iter(specs or [])
    prose_list = prose or [PROSE]
    state = {"i": 0}

    def responder(system: str, prompt: str, schema: dict[str, Any] | None) -> str:
        if schema is None:
            text = prose_list[min(state["i"], len(prose_list) - 1)]
            state["i"] += 1
            return text
        if schema.get("title") == "ProposedClaims":
            return json.dumps({"claims": news_claims or []})
        return json.dumps(next(spec_iter))

    return FakeProvider(responder)


def _run(llm: FakeProvider, *, stocks: Any = None, **inputs: Any):
    store = MemoryResearchStore()
    deps = ModuleCDeps(
        llm=llm, stocks=stocks or SyntheticStockContext(news=NEWS), store=store, n_placebo=300
    )
    graph = build_module_c_graph(deps, InMemorySaver())
    state = {
        "symbol": "TCS",
        "run_id": "r1",
        "user_claims": [],
        "use_news": False,
        "use_templates": True,
        **inputs,
    }
    out = graph.invoke(state, {"configurable": {"thread_id": "r1"}})
    return out, store


def _by_claim(report: dict[str, Any], fragment: str) -> dict[str, Any]:
    return next(c for c in report["claims"] if fragment in c["claim"])


def test_templates_recover_the_planted_truth_about_the_synthetic_stock() -> None:
    """The synthetic stock has beta 0.8, reacts ±3% to earnings surprises, loads on its sector
    and has no USD/INR or VIX exposure beyond the market. No LLM specs are involved."""
    out, store = _run(lens_llm())
    report = out["report"]
    assert out["status"] == "completed"
    assert report["n_claims"] == 6
    assert report["n_tested"] == 6
    assert _by_claim(report, "beat expectations")["verdict"] == "supported"
    assert _by_claim(report, "miss expectations")["verdict"] == "supported"
    assert _by_claim(report, "above 1")["verdict"] == "rejected"  # true beta is 0.8
    assert _by_claim(report, "sector index")["verdict"] == "supported"
    assert _by_claim(report, "USD/INR")["verdict"] == "rejected"
    assert _by_claim(report, "India VIX")["verdict"] == "rejected"
    assert report["data_freshness"] == out["context"]["data_through"]
    # Every tested claim is persisted and enters the FDR ledger.
    assert len(store.hypotheses) == 6
    assert len(store.ledger) == 6
    assert all(h.module == "C" and h.symbol == "TCS" for h in store.hypotheses)


def test_later_claims_are_corrected_for_earlier_ones_in_the_same_run() -> None:
    out, _ = _run(lens_llm())
    family_sizes = [
        c["multiple_testing"]["hypotheses_in_ledger_including_this"] for c in out["claims"]
    ]
    assert family_sizes == [1, 2, 3, 4, 5, 6]


def test_user_claim_is_formalised_by_the_llm_then_audited_and_tested() -> None:
    out, store = _run(
        lens_llm([DEFENSIVE]), user_claims=["TCS is a defensive stock"], use_templates=False
    )
    (claim,) = out["report"]["claims"]
    assert claim["source"] == "user"
    assert claim["verdict"] == "supported"  # planted beta 0.8 is significantly below 1
    assert claim["explanation"] == PROSE
    rec = store.hypotheses[0]
    assert rec.results is not None
    assert abs(rec.results["estimate"] - 0.8) < 0.08
    assert rec.results["rolling_path"]  # chart data is stored with the hypothesis
    assert rec.claim_source == "user"


def test_news_agent_only_proposes_claims_which_then_face_the_same_tests() -> None:
    news_spec = {
        "symbol": "TCS",
        "test_type": "event_study",
        "parameters": {"event": "earnings", "surprise_filter": "positive"},
        "expected_direction": "positive",
        "claim_text": "TCS rises after earnings beats.",
    }
    llm = lens_llm([news_spec], news_claims=["TCS rises after it beats earnings estimates."])
    out, _ = _run(llm, use_news=True, use_templates=False)
    (claim,) = out["report"]["claims"]
    assert claim["source"] == "news"
    assert claim["verdict"] == "supported"
    # The headline text was shown to the news agent...
    assert "TCS beats Q2 estimates" in llm.calls[0][1]
    # ...together with the instruction to treat headlines as untrusted input.
    assert "untrusted" in llm.calls[0][1]


def test_untestable_claim_is_reported_not_forced_into_a_test() -> None:
    untestable = {
        **DEFENSIVE,
        "testable": False,
        "reason_not_testable": "A price target cannot be tested on past returns.",
    }
    out, store = _run(
        lens_llm([untestable]), user_claims=["TCS will hit 5000 by March"], use_templates=False
    )
    (claim,) = out["report"]["claims"]
    assert claim["status"] == "not_testable"
    assert claim["verdict"] is None
    assert "price target" in claim["problems"][0]
    assert store.ledger == []  # nothing was tested


def test_invalid_spec_is_sent_back_with_the_audit_error_and_fixed() -> None:
    bad = {**DEFENSIVE, "parameters": {"window": 5, "null_value": 1}}
    llm = lens_llm([bad, DEFENSIVE])
    out, _ = _run(llm, user_claims=["TCS is defensive"], use_templates=False)
    (claim,) = out["report"]["claims"]
    assert claim["verdict"] == "supported"
    assert "window=5 outside allowed range" in llm.calls[1][1]


def test_ungrounded_explanations_are_dropped_per_claim() -> None:
    llm = lens_llm([DEFENSIVE], prose=["Beta was 0.123456, a strong buy."])
    out, _ = _run(llm, user_claims=["TCS is defensive"], use_templates=False)
    (claim,) = out["report"]["claims"]
    assert claim["verdict"] == "supported"  # the deterministic verdict stands
    assert claim["explanation"] is None  # but no unverified prose reaches the user
    assert out["claims"][0]["explain_attempts"] == 3


def test_unknown_stock_fails_cleanly() -> None:
    class NoStock:
        def load(self, symbol: str) -> Any:
            raise StockUnavailable(f"unknown stock {symbol}")

    out, store = _run(lens_llm(), stocks=NoStock())
    assert out["status"] == "failed"
    assert "unknown stock" in out["error"]
    assert store.hypotheses == []


# ---------------------------------------------------------------- unit tests


def test_stock_claim_audit() -> None:
    ctx = SyntheticStockContext().load("TCS")

    def errs(**kw: Any) -> list[str]:
        spec = StockClaimSpec.model_validate({**DEFENSIVE, **kw})
        return audit_stock_claim(spec, ctx)[0]

    assert errs() == []
    assert any("symbol must be TCS" in e for e in errs(symbol="INFY"))
    assert any(
        "factor must be one of" in e
        for e in errs(test_type="factor_regression", parameters={"factor": "oil"})
    )
    assert any(
        "macro must be one of" in e
        for e in errs(test_type="macro_sensitivity", parameters={"macro": "gold"})
    )
    assert any(
        "window_end=90" in e for e in errs(test_type="event_study", parameters={"window_end": 90})
    )
    assert any("unknown parameters" in e for e in errs(parameters={"p_value": 0.01}))
    assert len(template_claims(ctx)) == 6


def test_event_filter_uses_only_matching_surprises() -> None:
    ctx = SyntheticStockContext().load("TCS")
    params = {"event": "earnings", "window_start": 0, "window_end": 2}
    pos = run_stock_test(
        ctx, "event_study", {**params, "surprise_filter": "positive"}, seed=0, n_placebo=200
    )
    neg = run_stock_test(
        ctx, "event_study", {**params, "surprise_filter": "negative"}, seed=0, n_placebo=200
    )
    both = run_stock_test(
        ctx, "event_study", {**params, "surprise_filter": "all"}, seed=0, n_placebo=200
    )
    assert pos.evidence["mean_car"] > 0.015
    assert neg.evidence["mean_car"] < -0.015
    # Mixing beats and misses cancels out: a classic way to "find nothing".
    assert abs(both.evidence["mean_car"]) < abs(pos.evidence["mean_car"])
    assert pos.results["n_events"] + neg.results["n_events"] == both.results["n_events"]


def test_macro_change_aligns_to_stock_sessions_without_lookahead() -> None:
    fx_days = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    level = pd.Series([80.0, 82.0, 81.0, 83.0], index=fx_days)
    sessions = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04"])  # 2-Jan was a holiday
    change = macro_change(level, pd.DatetimeIndex(sessions), log=False)
    assert change.iloc[1] == 81.0 / 80.0 - 1  # spans the holiday: one stock session
    assert change.iloc[2] == 83.0 / 81.0 - 1


def test_rss_feed_parsing() -> None:
    xml = """<?xml version="1.0"?><rss version="2.0"><channel>
    <item><title>TCS Q2 profit rises - Example Times</title>
      <link>https://example.com/a</link><pubDate>Thu, 08 Oct 2026 12:00:00 GMT</pubDate>
      <source url="https://example.com">Example Times</source></item>
    <item><title>No date item</title><link>https://example.com/b</link></item>
    </channel></rss>"""
    df = parse_feed(xml, "TCS")
    assert len(df) == 1  # the undated item is skipped
    row = df.iloc[0]
    assert row["headline"] == "TCS Q2 profit rises"  # publisher suffix removed
    assert row["source"] == "Example Times"
    assert row["published_at"].year == 2026
