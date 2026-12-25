from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from backend.engine.backtest import BacktestConfig
from backend.engine.pipeline import StrategyEvaluation, evaluate_signal_hypothesis
from backend.engine.signals import SignalInputs
from backend.engine.synthetic import make_market
from backend.engine.validation import (
    in_out_sample,
    regime_split,
    trend_regime,
    vix_regime,
    walk_forward,
)
from backend.engine.verdict_rules import (
    RULES_VERSION,
    StrategyEvidence,
    Verdict,
    decide_coefficient,
    decide_event_study,
    decide_strategy,
)

# ------------------------------------------------------------------ validation


def test_in_out_sample_is_chronological() -> None:
    r = pd.Series(np.arange(1000.0), index=pd.bdate_range("2020-01-01", periods=1000))
    ins, oos = in_out_sample(r, 0.3)
    assert ins.test is not None
    assert oos.test is not None
    assert ins.test.n == 700
    assert oos.test.n == 300
    assert ins.end < oos.start


def test_walk_forward_folds_cover_sample_without_overlap() -> None:
    r = pd.Series(0.001, index=pd.bdate_range("2020-01-01", periods=1003))
    folds = walk_forward(r, 5)
    assert sum(f.test.n for f in folds if f.test) == 1003
    assert all(folds[i].end < folds[i + 1].start for i in range(4))


def test_regime_labels_use_only_past_data() -> None:
    """Changing the future of the VIX/market series must not change earlier regime labels."""
    idx = pd.bdate_range("2019-01-01", periods=800)
    rng = np.random.default_rng(0)
    vix = pd.Series(15 + np.cumsum(rng.normal(0, 3, 800)) * 0.1, index=idx)
    mkt = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 800)), index=idx)
    vix2, mkt2 = vix.copy(), mkt.copy()
    vix2.iloc[500:] += 50
    mkt2.iloc[500:] *= 0.3
    pd.testing.assert_series_equal(vix_regime(vix).iloc[:501], vix_regime(vix2).iloc[:501])
    pd.testing.assert_series_equal(trend_regime(mkt).iloc[:501], trend_regime(mkt2).iloc[:501])


def test_regime_split_separates_means() -> None:
    idx = pd.bdate_range("2020-01-01", periods=600)
    regime = pd.Series(np.where(np.arange(600) < 300, "bull", "bear"), index=idx)
    rng = np.random.default_rng(1)
    r = pd.Series(
        np.where(np.arange(600) < 300, 0.002, -0.002) + rng.normal(0, 0.005, 600), index=idx
    )
    out = regime_split(r, regime)
    assert out["bull"] is not None
    assert out["bear"] is not None
    assert out["bull"].mean > 0 > out["bear"].mean


# ------------------------------------------------------------------ verdict rules


def _ev(**kw: object) -> StrategyEvidence:
    base: dict[str, object] = dict(
        expected_sign=1,
        n_obs=1500,
        n_rebalances=60,
        oos_n=450,
        adjusted_p=0.01,
        full_mean=0.0004,
        oos_mean=0.0003,
        net_2x_mean=0.0002,
        regime_means={"bull": 0.0005, "bear": -0.0001},
    )
    return StrategyEvidence(**(base | kw))


def test_supported_requires_every_rule() -> None:
    out = decide_strategy(_ev())
    assert out.verdict is Verdict.SUPPORTED
    assert out.rules_version == RULES_VERSION
    assert all(r.passed for r in out.reasons)


@pytest.mark.parametrize(
    ("change", "failed_rule"),
    [
        ({"adjusted_p": 0.2}, "R2_significance"),
        ({"full_mean": -0.0004}, "R3_full_sample_sign"),
        ({"oos_mean": -0.0001}, "R4_out_of_sample_sign"),
        ({"oos_mean": None}, "R4_out_of_sample_sign"),
        ({"net_2x_mean": -0.0001}, "R5_survives_2x_costs"),
        ({"regime_means": {"bull": -0.1, "bear": -0.2}}, "R6_regime_robustness"),
    ],
)
def test_each_failed_rule_rejects(change: dict[str, object], failed_rule: str) -> None:
    out = decide_strategy(_ev(**change))
    assert out.verdict is Verdict.REJECTED
    assert [r.code for r in out.reasons if not r.passed] == [failed_rule]


def test_small_samples_are_inconclusive_not_rejected() -> None:
    assert decide_strategy(_ev(n_obs=200)).verdict is Verdict.INCONCLUSIVE
    assert decide_strategy(_ev(n_rebalances=5)).verdict is Verdict.INCONCLUSIVE
    assert decide_strategy(_ev(oos_n=20)).verdict is Verdict.INCONCLUSIVE


def test_event_and_coefficient_rules() -> None:
    ok = decide_event_study(
        expected_sign=1, n_events=20, adjusted_p=0.01, mean_car=0.02, placebo_p=0.01
    )
    assert ok.verdict is Verdict.SUPPORTED
    assert (
        decide_event_study(
            expected_sign=-1, n_events=20, adjusted_p=0.01, mean_car=0.02, placebo_p=0.01
        ).verdict
        is Verdict.REJECTED
    )
    assert (
        decide_event_study(
            expected_sign=1, n_events=20, adjusted_p=0.01, mean_car=0.02, placebo_p=0.4
        ).verdict
        is Verdict.REJECTED
    )
    assert (
        decide_event_study(
            expected_sign=1, n_events=3, adjusted_p=0.01, mean_car=0.02, placebo_p=0.01
        ).verdict
        is Verdict.INCONCLUSIVE
    )
    # "beta is above 1": estimate 1.3 vs null 1 -> supported; estimate 0.8 -> rejected.
    assert (
        decide_coefficient(
            expected_sign=1, estimate=1.3, null_value=1.0, adjusted_p=0.01, n_obs=1000
        ).verdict
        is Verdict.SUPPORTED
    )
    assert (
        decide_coefficient(
            expected_sign=1, estimate=0.8, null_value=1.0, adjusted_p=0.01, n_obs=1000
        ).verdict
        is Verdict.REJECTED
    )
    assert (
        decide_coefficient(
            expected_sign=1, estimate=1.3, null_value=1.0, adjusted_p=0.01, n_obs=50
        ).verdict
        is Verdict.INCONCLUSIVE
    )


# ------------------------------------------------------------------ full pipeline

CFG = BacktestConfig(n_quantiles=5, min_assets=15)


def _evaluate(seed: int, n_boot: int = 50, momentum: float = 0.0) -> StrategyEvaluation:
    mk = make_market(n_days=1500, n_assets=40, seed=seed, momentum=momentum)
    data = SignalInputs(prices=mk.prices, volume=mk.volume, market=mk.market)
    return evaluate_signal_hypothesis(
        data, "momentum", {}, CFG, vix=mk.vix, n_boot=n_boot, seed=seed
    )


def test_pipeline_results_are_json_serialisable_and_complete() -> None:
    ev = _evaluate(0, n_boot=200, momentum=1.5)
    text = json.dumps(ev.results)  # must not raise: no numpy types, no NaN/inf
    assert "NaN" not in text
    for key in (
        "primary_test",
        "out_of_sample",
        "walk_forward",
        "regimes",
        "cost_stress",
        "bootstrap_sharpe_ratio",
        "quantile_ann_returns",
        "chart",
        "engine_version",
        "seed",
    ):
        assert key in ev.results
    assert set(ev.results["cost_stress"]) == {"1x", "2x", "3x"}
    assert set(ev.results["regimes"]) == {"vix", "trend"}


def test_pipeline_is_deterministic() -> None:
    a, b = _evaluate(3, n_boot=100, momentum=1.0), _evaluate(3, n_boot=100, momentum=1.0)
    assert a.results == b.results


@pytest.mark.slow
def test_planted_momentum_is_supported_across_seeds() -> None:
    supported = 0
    for seed in range(20):
        ev = _evaluate(seed, momentum=2.0)
        supported += decide_strategy(ev.evidence(ev.primary_p)).verdict is Verdict.SUPPORTED
    assert supported >= 17


@pytest.mark.slow
def test_pure_noise_false_positive_rate_is_within_expected_bounds() -> None:
    """150 pure-noise markets. The raw two-sided test should reject ~5% of the time; the full
    verdict (which also demands sign, out-of-sample, cost and regime checks) far less."""
    n, raw_rejections, supported = 150, 0, 0
    for seed in range(1000, 1000 + n):
        ev = _evaluate(seed)
        raw_rejections += ev.primary_p < 0.05
        supported += decide_strategy(ev.evidence(ev.primary_p)).verdict is Verdict.SUPPORTED
    # 99.5% binomial upper bound for n=150, p=0.05 is 16.
    assert raw_rejections <= 16
    assert supported <= 8  # nominal one-sided rate is 2.5% -> expect ~4
