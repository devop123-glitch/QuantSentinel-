from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from backend.agents.llm_provider import FakeProvider
from backend.agents.module_b_graph import ModuleBDeps, build_module_b_graph
from backend.critic.ast_rules import analyze_source, extract_param_grid
from backend.critic.canaries import (
    make_noise_panel,
    normalise_weights,
    overfit_analysis,
    run_baseline,
    run_canaries,
    weights_to_returns,
)
from backend.critic.scoring import trust_score, verify_llm_findings
from backend.data_layer.market_data import SyntheticMarketData
from backend.db.research_store import MemoryResearchStore
from backend.engine.costs import IndianCostModel
from backend.engine.synthetic import make_market
from tests.critic.strategies import (
    CLEAN_MOMENTUM,
    EQUAL_WEIGHT,
    GRID_MOMENTUM,
    LOOKAHEAD_SHIFT,
)

# ---------------------------------------------------------------- harness unit tests


def _toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"A": [100, 110, 121, 121, 133.1], "B": [100.0] * 5}, index=idx)
    weights = pd.DataFrame({"A": [1.0] * 5, "B": [0.0] * 5}, index=idx)
    return prices, weights


def test_harness_timing_lag_zero_and_one() -> None:
    prices, w = _toy()
    w.iloc[0] = 0.0  # position opened by the row of day 1
    r0 = weights_to_returns(w, prices, lag=0)
    r1 = weights_to_returns(w, prices, lag=1)
    # Row of day 1 (decided at close 1): with lag 0 it earns day 2 (+10%); with lag 1, day 3.
    assert r0.iloc[2] == pytest.approx(0.10)
    assert r0.iloc[1] == 0.0
    assert r1.iloc[2] == 0.0
    assert r1.iloc[4] == pytest.approx(0.10)


def test_harness_costs_charged_on_turnover() -> None:
    prices, w = _toy()
    model = IndianCostModel()
    free = weights_to_returns(w, prices)
    paid = weights_to_returns(w, prices, cost_model=model)
    # One buy of 100% of the portfolio on the first row; nothing afterwards.
    assert (free - paid).sum() == pytest.approx(model.buy_rate)


def test_normalise_weights_scales_masks_and_cleans() -> None:
    idx = pd.bdate_range("2024-01-01", periods=2)
    like = pd.DataFrame(1.0, index=idx, columns=["A", "B", "C"])
    raw = pd.DataFrame({"A": [2.0, np.inf], "B": [2.0, 3.0], "C": [np.nan, 1.0]}, index=idx)
    w = normalise_weights(raw, like)
    assert w.iloc[0].tolist() == [0.5, 0.5, 0.0]
    assert w.iloc[1].tolist() == [0.0, 0.75, 0.25]
    mask = pd.DataFrame({"A": [True, True], "B": [False, True], "C": [True, True]}, index=idx)
    assert normalise_weights(raw, like, mask).iloc[0].tolist() == [1.0, 0.0, 0.0]


def test_noise_panel_is_driftless_and_reproducible() -> None:
    mk = make_market(n_days=1500, n_assets=20, seed=1)
    a, b = make_noise_panel(mk.prices, 5), make_noise_panel(mk.prices, 5)
    pd.testing.assert_frame_equal(a, b)
    assert abs(a.pct_change().mean().mean()) < 0.0005


# ---------------------------------------------------------------- canaries


@pytest.fixture(scope="module")
def noise_market() -> pd.DataFrame:
    return make_market(n_days=1300, n_assets=25, seed=3).prices


def _analyse(code: str, prices: pd.DataFrame, membership: pd.DataFrame | None = None):
    start = prices.index[260]
    art, res, scramble = run_baseline(code, prices, membership, start)
    assert res.ok, res.error
    assert scramble is not None
    canaries, notes = run_canaries(code, art, param_grid=extract_param_grid(code))
    by_name = {c.name: c for c in [scramble, *canaries]}
    return art, by_name, notes


def test_clean_strategy_passes_every_canary(noise_market: pd.DataFrame) -> None:
    art, c, _ = _analyse(CLEAN_MOMENTUM, noise_market)
    assert c["future_scramble"].status == "pass"
    assert c["lag"].status == "pass"
    assert c["noise"].status == "pass"
    assert c["survivorship"].status == "skipped"  # no membership history in this universe
    assert not art.lookahead
    assert art.corrected_returns is not None


def test_lookahead_strategy_fails_scramble_lag_and_noise(noise_market: pd.DataFrame) -> None:
    art, c, notes = _analyse(LOOKAHEAD_SHIFT, noise_market)
    assert c["future_scramble"].status == "fail"
    assert c["future_scramble"].metrics["n_changed"] > 0
    assert c["lag"].status == "fail"
    assert c["lag"].metrics["sharpe_no_lag"] > 5  # "too good to be true"
    assert abs(c["lag"].metrics["sharpe_one_day_lag"]) < 1.5
    assert c["noise"].status == "fail"
    assert c["noise"].metrics["mean_sharpe_on_noise"] > 5
    # Honest reconstruction: on data with no predictability the real Sharpe is about zero.
    assert art.lookahead
    assert art.corrected_returns is not None
    from backend.critic.canaries import _sharpe

    assert art.original_returns is not None
    assert _sharpe(art.original_returns) > 5
    assert abs(_sharpe(art.corrected_returns)) < 1.5
    assert any("rebuilt" in n for n in notes)


def _survivorship_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """20 survivors with mild positive drift; 10 stocks that fall steadily and are removed
    from the index on day 700."""
    rng = np.random.default_rng(0)
    n, idx = 1200, pd.bdate_range("2019-01-01", periods=1200)
    good = rng.normal(0.0005, 0.012, (n, 20))
    bad = rng.normal(-0.0015, 0.012, (n, 10))
    prices = pd.DataFrame(
        100 * np.cumprod(1 + np.hstack([good, bad]), axis=0),
        index=idx,
        columns=[f"G{i}" for i in range(20)] + [f"B{i}" for i in range(10)],
    )
    membership = pd.DataFrame(True, index=idx, columns=prices.columns)
    membership.iloc[700:, 20:] = False
    return prices, membership


def test_survivorship_canary_measures_the_inflation() -> None:
    prices, membership = _survivorship_universe()
    art, c, _ = _analyse(EQUAL_WEIGHT, prices, membership)
    assert art.survivors == [f"G{i}" for i in range(20)]
    s = c["survivorship"]
    assert s.status == "fail"
    assert s.metrics["n_former_members"] == 10
    assert s.metrics["sharpe_current_members"] > s.metrics["sharpe_point_in_time"] + 0.25
    # The honest weights never hold a stock on a date it was not in the index.
    assert art.honest_weights is not None
    assert float(art.honest_weights.iloc[700:, 20:].abs().sum().sum()) == 0.0
    assert float(art.honest_weights.iloc[300:700, 20:].abs().sum().sum()) > 0.0


def test_parameter_grid_is_run_and_scored(noise_market: pd.DataFrame) -> None:
    art, _, _ = _analyse(GRID_MOMENTUM, noise_market)
    assert art.grid_returns is not None
    assert art.grid_returns.shape[1] == 15
    grid_size = next(
        f.evidence["n_combinations"]
        for f in analyze_source(GRID_MOMENTUM)
        if f.rule == "parameter_grid"
    )
    of = overfit_analysis(art, grid_size)
    assert of["n_trials"] == 15
    assert 0.0 <= of["pbo"] <= 1.0
    # Deflating for 15 trials must lower the probability that the best variant's Sharpe is
    # real, compared with judging that variant as if it were the only thing tried.
    from backend.engine.overfitting import probabilistic_sharpe_ratio

    undeflated = probabilistic_sharpe_ratio(art.grid_returns[of["best_variant"]])
    assert of["deflated_sharpe"] < undeflated
    assert len(of["trial_sharpes"]) == 15


def test_overfit_without_grid_uses_static_trial_count(noise_market: pd.DataFrame) -> None:
    art, _, _ = _analyse(CLEAN_MOMENTUM, noise_market)
    one = overfit_analysis(art, None)
    many = overfit_analysis(art, 200)
    assert one["n_trials"] == 1
    assert many["n_trials"] == 200
    assert many["deflated_sharpe"] <= one["deflated_sharpe"]
    assert one["pbo"] is None


# ---------------------------------------------------------------- scoring


def test_llm_findings_need_deterministic_support() -> None:
    static = analyze_source("y = x.shift(-1)")
    llm = [
        {
            "finding_type": "lookahead",
            "line_no": 1,
            "description": "uses future",
            "suggested_fix": "x",
        },
        {
            "finding_type": "survivorship",
            "line_no": 3,
            "description": "maybe",
            "suggested_fix": "y",
        },
        {"finding_type": "other", "line_no": None, "description": "style", "suggested_fix": "z"},
    ]
    out = verify_llm_findings(llm, static, [], {})
    assert [f["confirmed"] for f in out] == [True, False, False]
    assert out[0]["evidence"]["supported_by"] == ["static:negative_shift"]
    assert out[1]["evidence"]["label"] == "possible issue, unverified"
    # Overfitting claims are confirmed by the overfitting analysis, not by anything else.
    of = [{"finding_type": "overfitting", "description": "tuned", "suggested_fix": ""}]
    assert not verify_llm_findings(of, [], [], {"pbo": 0.2, "deflated_sharpe": 0.99})[0][
        "confirmed"
    ]
    assert verify_llm_findings(of, [], [], {"pbo": 0.7})[0]["confirmed"]


def _finding(
    ftype: str, sev: str, detector: str = "static", confirmed: bool = True
) -> dict[str, Any]:
    return {"finding_type": ftype, "severity": sev, "detector": detector, "confirmed": confirmed}


def test_trust_score_formula() -> None:
    assert trust_score([], {"deflated_sharpe": 0.99}, 1.0, 0.9) == (100.0, [])
    # One critical lookahead: -30. Static + canary evidence for the same type count once.
    score, _ = trust_score(
        [
            _finding("lookahead", "critical"),
            _finding("lookahead", "critical", "canary"),
            _finding("lookahead", "high"),
        ],
        {},
        1.0,
        0.9,
    )
    assert score == 70.0
    # Different problem types add up; overfitting evidence and a collapsed Sharpe as well.
    score, ded = trust_score(
        [
            _finding("lookahead", "critical"),
            _finding("survivorship", "high"),
            _finding("missing_costs", "medium"),
        ],
        {"pbo": 0.8, "deflated_sharpe": 0.1},
        original_sharpe=3.0,
        corrected_sharpe=0.2,
    )
    assert score == 100 - 30 - 20 - 10 - 20 - 15 - 15 == -10 or score == 0.0
    assert {d["points"] for d in ded} == {30, 20, 10, 15}
    # Unverified LLM suggestions cost at most 6 points in total, and confirmed LLM findings
    # add nothing by themselves (their evidence is already counted).
    llm = [_finding("other", "low", "llm", confirmed=False)] * 5
    assert trust_score(llm, {}, 1.0, 0.9)[0] == 94.0
    assert trust_score([_finding("lookahead", "medium", "llm")], {}, 1.0, 0.9)[0] == 100.0
    assert trust_score([], {}, 1.0, None)[0] == 85.0  # could not be re-scored


# ---------------------------------------------------------------- full graph


def _review_llm(findings: list[dict[str, Any]] | None = None) -> FakeProvider:
    return FakeProvider(lambda s, p, schema: json.dumps({"findings": findings or []}))


def _run_graph(code: str, llm: FakeProvider | None = None, **inputs: Any):
    store = MemoryResearchStore()
    deps = ModuleBDeps(
        llm=llm or _review_llm(),
        store=store,
        market=SyntheticMarketData(seed=3, n_days=1300, n_assets=25),
    )
    graph = build_module_b_graph(deps, InMemorySaver())
    state = {
        "run_id": "b1",
        "name": "test",
        "code": code,
        "universe": "SYNTHETIC_NOISE",
        "use_llm_review": True,
        **inputs,
    }
    out = graph.invoke(state, {"configurable": {"thread_id": "b1"}})
    return out, store, deps


def test_graph_clean_strategy_gets_a_high_trust_score() -> None:
    out, store, deps = _run_graph(CLEAN_MOMENTUM)
    assert out["status"] == "completed"
    assert out["report"]["executed"]
    assert out["scores"]["trust_score"] >= 85
    assert [f for f in out["findings"] if f["confirmed"]] == []
    assert out["report"]["chart"]["dates"]
    assert store.strategies[0].scores == out["scores"]
    assert deps.artifacts == {}  # heavy per-run objects are released


def test_graph_lookahead_strategy_is_exposed_and_rescored() -> None:
    llm = _review_llm(
        [
            {
                "finding_type": "lookahead",
                "line_no": 5,
                "description": "shift(-1) uses tomorrow's return.",
                "suggested_fix": "Use shift(1).",
            },
            {
                "finding_type": "survivorship",
                "line_no": 99,
                "description": "Universe may be biased.",
                "suggested_fix": "Use point-in-time lists.",
            },
        ]
    )
    out, _, _ = _run_graph(LOOKAHEAD_SHIFT, llm)
    scores = out["scores"]
    assert scores["original_sharpe"] > 5
    assert abs(scores["corrected_sharpe"]) < 1.5
    assert scores["trust_score"] <= 55
    by = {(f["detector"], f["rule"]): f for f in out["findings"]}
    assert by[("static", "negative_shift")]["line_no"] == 5
    assert ("canary", "canary_future_scramble") in by
    assert ("canary", "canary_noise") in by
    llm_findings = [f for f in out["findings"] if f["detector"] == "llm"]
    assert [f["confirmed"] for f in llm_findings] == [True, False]
    assert llm_findings[1]["line_no"] is None  # line 99 does not exist: hallucination removed
    assert any("less than half" in d["reason"] for d in scores["deductions"])


def test_graph_unsafe_code_is_reported_without_being_executed() -> None:
    code = "import os\nimport pandas as pd\ndef generate_signals(prices):\n    return prices.shift(-1)\n"
    out, store, _ = _run_graph(code)
    assert out["status"] == "completed"
    assert not out["report"]["executed"]
    assert "import of 'os'" in out["report"]["not_executed_reason"]
    assert out["scores"]["corrected_sharpe"] is None
    # Static analysis still ran on the text.
    assert any(f["rule"] == "negative_shift" for f in out["findings"])
    assert store.strategies[0].report is not None


def test_graph_runtime_error_and_llm_failure_are_handled() -> None:
    from backend.agents.llm_provider import LLMError

    def boom(s: str, p: str, schema: Any) -> str:
        raise LLMError("model offline")

    code = "import pandas as pd\ndef generate_signals(prices):\n    return prices['MISSING']\n"
    out, _, _ = _run_graph(code, FakeProvider(boom))
    assert out["status"] == "completed"
    assert not out["report"]["executed"]
    assert "KeyError" in out["report"]["not_executed_reason"]
    assert any("LLM review was unavailable" in n for n in out["report"]["notes"])


def test_graph_can_skip_the_llm_review() -> None:
    llm = _review_llm()
    out, _, _ = _run_graph(CLEAN_MOMENTUM, llm, use_llm_review=False)
    assert llm.calls == []
    assert out["status"] == "completed"
