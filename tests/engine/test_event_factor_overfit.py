from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.engine.event_study import (
    EventWindow,
    event_study,
    market_model_car_all,
    placebo_test,
)
from backend.engine.factor_models import beta_stability, factor_regression, rolling_beta
from backend.engine.overfitting import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
)
from backend.engine.synthetic import make_event_returns

W = EventWindow(ev_start=0, ev_end=1)

# ------------------------------------------------------------------ event study


def test_planted_abnormal_return_is_recovered() -> None:
    r, m, events = make_event_returns(seed=1, abnormal_return=0.03, n_events=24)
    res = event_study(r, m, events, W)
    assert res.n_events == 24
    assert res.mean_car == pytest.approx(0.03, abs=0.008)
    assert res.bmp_p < 0.001
    assert res.patell_p < 0.001
    assert res.events["beta"].mean() == pytest.approx(1.1, abs=0.1)
    # The CAAR path jumps on day 0.
    assert res.caar_path.loc[res.caar_path.rel_day == 0, "mean_ar"].iloc[0] > 0.02


@pytest.mark.slow
def test_no_planted_effect_is_not_detected_more_than_expected() -> None:
    """200 seeds with zero abnormal return: the 5% test should reject ~5% of the time."""
    rejections = sum(
        event_study(*make_event_returns(seed=s, abnormal_return=0.0), W).bmp_p < 0.05
        for s in range(200)
    )
    # 99% binomial upper bound for n=200, p=0.05 is 19.
    assert rejections <= 19


@pytest.mark.slow
def test_planted_effect_detected_across_seeds() -> None:
    detected = sum(
        event_study(*make_event_returns(seed=s, abnormal_return=0.02), W).bmp_p < 0.05
        for s in range(50)
    )
    assert detected >= 47


def test_vectorised_car_matches_per_event_loop() -> None:
    r, m, events = make_event_returns(seed=3, abnormal_return=0.01)
    res = event_study(r, m, events, W)
    pos, car, *_ = market_model_car_all(r.to_numpy(), m.to_numpy(), W)
    lookup = dict(zip(pos, car, strict=True))
    for row in res.events.itertuples():
        p = int(r.index.searchsorted(row.date))
        assert lookup[p] == pytest.approx(row.car, abs=1e-10)


def test_events_without_enough_history_are_skipped_with_reason() -> None:
    r, m, _ = make_event_returns(seed=4)
    res = event_study(r, m, [r.index[50], r.index[1000], pd.Timestamp("2016-01-02")], W)
    assert res.n_events == 1
    assert len(res.skipped) == 2
    assert any("not enough history" in s for s in res.skipped)
    assert any("not a trading day" in s for s in res.skipped)


def test_placebo_separates_real_reaction_from_ordinary_days() -> None:
    r, m, events = make_event_returns(seed=5, abnormal_return=0.03)
    res = event_study(r, m, events, W)
    pl = placebo_test(r, m, events, res.mean_car, window=W, n_draws=500, seed=0)
    assert pl.p_value < 0.01
    assert abs(pl.placebo_mean) < 0.005
    r0, m0, ev0 = make_event_returns(seed=6, abnormal_return=0.0)
    res0 = event_study(r0, m0, ev0, W)
    pl0 = placebo_test(r0, m0, ev0, res0.mean_car, window=W, n_draws=500, seed=0)
    assert pl0.p_value > 0.05
    # Reproducible by seed.
    again = placebo_test(r0, m0, ev0, res0.mean_car, window=W, n_draws=500, seed=0)
    assert again.p_value == pl0.p_value


def test_window_validation() -> None:
    with pytest.raises(ValueError, match="windows must satisfy"):
        EventWindow(est_start=-10, est_end=-20)


# ------------------------------------------------------------------ factor models


@pytest.fixture(scope="module")
def factor_data() -> tuple[pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(0)
    n = 1500
    idx = pd.bdate_range("2019-01-01", periods=n)
    f = pd.DataFrame(
        {
            "market": rng.normal(0, 0.01, n),
            "sector": rng.normal(0, 0.008, n),
            "usdinr": rng.normal(0, 0.003, n),
        },
        index=idx,
    )
    y = 0.0002 + 0.8 * f["market"] + 0.5 * f["sector"] + rng.normal(0, 0.008, n)  # no usdinr
    return y, f


def test_regression_recovers_planted_betas(factor_data: tuple[pd.Series, pd.DataFrame]) -> None:
    y, f = factor_data
    res = factor_regression(y, f)
    assert res.coefs["market"].coef == pytest.approx(0.8, abs=0.06)
    assert res.coefs["sector"].coef == pytest.approx(0.5, abs=0.07)
    assert res.coefs["market"].p_value < 1e-10
    assert res.coefs["usdinr"].p_value > 0.01  # no planted exposure
    assert res.n_obs == 1500


def test_null_value_tests_beta_against_one(factor_data: tuple[pd.Series, pd.DataFrame]) -> None:
    y, f = factor_data
    res = factor_regression(y, f, null_values={"market": 1.0})
    c = res.coefs["market"]
    assert c.null_value == 1.0
    assert c.t_stat < -5  # 0.8 is significantly below 1
    assert res.coefs["sector"].null_value == 0.0
    near = factor_regression(y, f, null_values={"market": 0.8})
    assert near.coefs["market"].p_value > 0.05


def test_regression_needs_overlap() -> None:
    y = pd.Series([0.1] * 10, index=pd.bdate_range("2020-01-01", periods=10))
    with pytest.raises(ValueError, match="overlapping observations"):
        factor_regression(y, pd.DataFrame({"m": y}))


def test_rolling_beta_tracks_a_regime_change() -> None:
    rng = np.random.default_rng(1)
    n = 1200
    idx = pd.bdate_range("2019-01-01", periods=n)
    m = pd.Series(rng.normal(0, 0.01, n), index=idx)
    beta = np.where(np.arange(n) < 600, 0.6, 1.6)
    y = pd.Series(beta * m.to_numpy() + rng.normal(0, 0.004, n), index=idx)
    rb = rolling_beta(y, m, window=200)
    assert rb.iloc[500] == pytest.approx(0.6, abs=0.12)
    assert rb.iloc[-1] == pytest.approx(1.6, abs=0.12)
    stab = beta_stability(rb)
    assert stab["max"] - stab["min"] > 0.7


# ------------------------------------------------------------------ overfitting


def test_psr_basics() -> None:
    rng = np.random.default_rng(0)
    good = rng.normal(0.001, 0.01, 2000)
    assert probabilistic_sharpe_ratio(good) > 0.99
    assert probabilistic_sharpe_ratio(rng.normal(0, 0.01, 2000)) == pytest.approx(0.5, abs=0.45)
    # Raising the benchmark lowers the probability of beating it.
    assert probabilistic_sharpe_ratio(good, 0.15) < probabilistic_sharpe_ratio(good, 0.0)


def test_psr_formula_on_known_inputs() -> None:
    # Normal returns: skew 0, kurtosis 3 -> denominator = 1 + SR^2/2.
    rng = np.random.default_rng(1)
    x = rng.normal(0.0005, 0.01, 5000)
    sr = x.mean() / x.std(ddof=1)
    from scipy import stats as st

    skew, kurt = st.skew(x), st.kurtosis(x, fisher=False)
    expected = st.norm.cdf(sr * np.sqrt(4999) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2))
    assert probabilistic_sharpe_ratio(x) == pytest.approx(expected)


def test_expected_max_sharpe_grows_with_trials() -> None:
    v = 1 / 1000
    values = [expected_max_sharpe(n, v) for n in (1, 2, 10, 100, 1000)]
    assert values[0] == 0.0
    assert values == sorted(values)
    # Reference: for N=100, E[max] of standard normals ≈ 2.51.
    assert expected_max_sharpe(100, 1.0) == pytest.approx(2.51, abs=0.03)


def test_dsr_penalises_the_number_of_trials() -> None:
    x = np.random.default_rng(2).normal(0.001, 0.01, 1000)  # per-period Sharpe about 0.1
    one = deflated_sharpe_ratio(x, n_trials=1)
    many = deflated_sharpe_ratio(x, n_trials=200)
    assert one.dsr > 0.95  # convincing if it was the only thing tried
    assert many.dsr < one.dsr - 0.15  # much less so as the best of 200 attempts
    assert many.sr_threshold_per_period > 0


def test_dsr_best_of_many_noise_strategies_is_not_convincing() -> None:
    rng = np.random.default_rng(3)
    trials = rng.normal(0, 0.01, (1000, 100))
    sharpes = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
    best = trials[:, int(np.argmax(sharpes))]
    assert probabilistic_sharpe_ratio(best) > 0.95  # looks great if you ignore selection
    assert deflated_sharpe_ratio(best, trial_sharpes=sharpes).dsr < 0.95  # deflated: no


def test_pbo_high_for_noise_low_for_real_edge() -> None:
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 0.01, (1200, 30))
    assert probability_of_backtest_overfitting(noise, n_splits=10).pbo > 0.3
    real = noise.copy()
    real[:, 7] += 0.002  # one variant has a genuine edge
    res = probability_of_backtest_overfitting(real, n_splits=10)
    assert res.pbo < 0.05
    assert res.n_combinations == 252  # C(10, 5)


def test_pbo_input_validation() -> None:
    x = np.zeros((100, 1))
    with pytest.raises(ValueError, match="at least two"):
        probability_of_backtest_overfitting(x)
    with pytest.raises(ValueError, match="even number"):
        probability_of_backtest_overfitting(np.zeros((100, 3)), n_splits=5)
