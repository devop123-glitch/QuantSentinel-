from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.engine.backtest import BacktestConfig, run_backtest
from backend.engine.costs import ZERO_COSTS, IndianCostModel
from backend.engine.stats_tests import newey_west_ttest
from backend.engine.synthetic import make_market


def _noise_prices(n_days: int = 400, n_assets: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    rets = rng.normal(0, 0.02, (n_days, n_assets))
    return pd.DataFrame(
        100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"S{i}" for i in range(n_assets)]
    )


CFG = BacktestConfig(n_quantiles=5, rebalance_every=1, min_assets=10, cost_model=ZERO_COSTS)


def test_timing_signal_at_t_first_earns_return_of_t_plus_2() -> None:
    """Hand-checkable case: one signal date, then verify exactly which day's return is earned."""
    idx = pd.bdate_range("2024-01-01", periods=6)
    cols = [f"S{i}" for i in range(10)]
    prices = pd.DataFrame(100.0, index=idx, columns=cols)
    prices.loc[idx[3] :, "S9"] = 110.0  # +10% on day 3 only (close 2 -> close 3)
    prices.loc[idx[2] :, "S8"] = 120.0  # +20% on day 2 only
    signal = pd.DataFrame(np.nan, index=idx, columns=cols)
    signal.loc[idx[1]] = np.arange(10.0)  # known at the close of day 1; S9 & S8 rank highest
    cfg = BacktestConfig(
        n_quantiles=5, long_short=False, rebalance_every=100, min_assets=10, cost_model=ZERO_COSTS
    )
    res = run_backtest(prices, signal, cfg)
    # Signal day 1 -> trade at close of day 2 -> first return earned is day 3.
    assert res.gross_returns.index[0] == idx[3]
    # Top quintile = {S8, S9}, equal weight. Day 3: S9 +10%, S8 flat -> +5%.
    assert res.gross_returns.loc[idx[3]] == pytest.approx(0.05)
    # S8's +20% happened on day 2, *before* the position existed: it must not be earned.
    assert res.gross_returns.sum() == pytest.approx(0.05)


def test_perfect_foresight_of_next_day_return_earns_nothing_under_the_lag() -> None:
    """A signal equal to tomorrow's return is the most blatant lookahead possible. Because
    execution is lagged one session, even it cannot profit: structural protection."""
    prices = _noise_prices(seed=3)
    rets = prices.pct_change()
    cheat = rets.shift(-1)  # at t: the return of t+1
    res = run_backtest(prices, cheat, CFG)
    assert abs(newey_west_ttest(res.gross_returns).t_stat) < 3
    # With lag 0 the same signal is hugely profitable — proving the lag is what protects us.
    cheat_cfg = BacktestConfig(
        n_quantiles=5, rebalance_every=1, min_assets=10, cost_model=ZERO_COSTS, execution_lag=0
    )
    leaked = run_backtest(prices, cheat, cheat_cfg)
    assert newey_west_ttest(leaked.gross_returns).t_stat > 20


def test_weights_are_dollar_neutral_and_normalised() -> None:
    prices = _noise_prices()
    signal = prices.pct_change(20)
    res = run_backtest(prices, signal, BacktestConfig(n_quantiles=5, min_assets=10))
    w = res.weights.iloc[30:]
    assert np.allclose(w.sum(axis=1), 0.0)
    assert np.allclose(w.clip(lower=0).sum(axis=1), 1.0)
    assert np.allclose(w.clip(upper=0).sum(axis=1), -1.0)
    lo = run_backtest(
        prices, signal, BacktestConfig(n_quantiles=5, min_assets=10, long_short=False)
    )
    assert np.allclose(lo.weights.iloc[30:].sum(axis=1), 1.0)
    assert (lo.weights >= 0).all().all()


def test_costs_reduce_returns_by_turnover_times_rate() -> None:
    prices = _noise_prices()
    signal = prices.pct_change(5)
    cfg0 = BacktestConfig(n_quantiles=5, min_assets=10, rebalance_every=5, cost_model=ZERO_COSTS)
    cfg1 = BacktestConfig(n_quantiles=5, min_assets=10, rebalance_every=5)
    free, paid = run_backtest(prices, signal, cfg0), run_backtest(prices, signal, cfg1)
    pd.testing.assert_series_equal(free.gross_returns, paid.gross_returns)
    assert free.costs.sum() == 0
    assert paid.costs.sum() > 0
    # First rebalance from cash: buy 1.0 (long leg) and sell 1.0 (short leg).
    m = IndianCostModel()
    assert paid.costs.iloc[0] == pytest.approx(m.buy_rate + m.sell_rate)
    assert paid.net_at_cost_multiple(2).sum() == pytest.approx(
        paid.gross_returns.sum() - 2 * paid.costs.sum()
    )


def test_universe_mask_excludes_non_members() -> None:
    prices = _noise_prices()
    signal = pd.DataFrame(
        np.tile(np.arange(20.0), (len(prices), 1)), index=prices.index, columns=prices.columns
    )  # S19 always ranks highest
    universe = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    universe["S19"] = False
    universe["S0"] = False
    res = run_backtest(
        prices, signal, BacktestConfig(n_quantiles=5, min_assets=10), universe=universe
    )
    assert (res.weights["S19"] == 0).all()
    assert (res.weights["S0"] == 0).all()
    assert res.n_ranked.eq(18).all()


def test_direction_flips_long_and_short_legs() -> None:
    prices = _noise_prices()
    signal = prices.pct_change(20)
    up = run_backtest(
        prices, signal, BacktestConfig(n_quantiles=5, min_assets=10, cost_model=ZERO_COSTS)
    )
    down = run_backtest(
        prices,
        signal,
        BacktestConfig(n_quantiles=5, min_assets=10, direction=-1, cost_model=ZERO_COSTS),
    )
    pd.testing.assert_series_equal(up.gross_returns, -down.gross_returns, check_names=False)
    # Quantile labels stay in the signal's orientation regardless of direction.
    pd.testing.assert_frame_equal(up.quantile_returns, down.quantile_returns)


def test_missing_prices_do_not_crash_and_warmup_is_skipped() -> None:
    prices = _noise_prices()
    prices.iloc[100:130, 3] = np.nan  # a suspension
    signal = prices.pct_change(60)  # first 60 rows NaN
    res = run_backtest(prices, signal, BacktestConfig(n_quantiles=5, min_assets=10))
    assert res.rebalance_dates[0] >= prices.index[60]
    assert res.gross_returns.notna().all()


def test_too_few_assets_raises_clear_error() -> None:
    prices = _noise_prices(n_assets=5)
    with pytest.raises(ValueError, match="no rebalance date had enough"):
        run_backtest(prices, prices.pct_change(5), BacktestConfig(n_quantiles=5, min_assets=10))


def test_planted_momentum_produces_monotone_quantiles() -> None:
    mk = make_market(n_days=2000, n_assets=60, seed=5, momentum=1.5)
    from backend.engine.signals import momentum

    res = run_backtest(mk.prices, momentum(mk.prices), BacktestConfig(n_quantiles=5, min_assets=20))
    q = res.quantile_returns.mean()
    assert q[5] > q[3] > q[1]
    assert newey_west_ttest(res.net_returns).t_stat > 2.5


def test_long_only_is_tested_against_equal_weight_benchmark() -> None:
    """In a rising market any long-only portfolio has a positive mean. The tested series
    must remove the market, or every long-only claim would look 'supported'."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=1000)
    rets = 0.002 + rng.normal(0, 0.01, (1000, 20))  # strong common drift, no cross-section
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"S{i}" for i in range(20)]
    )
    random_signal = pd.DataFrame(rng.normal(size=(1000, 20)), index=idx, columns=prices.columns)
    res = run_backtest(
        prices,
        random_signal,
        BacktestConfig(n_quantiles=5, min_assets=10, long_short=False, cost_model=ZERO_COSTS),
    )
    assert newey_west_ttest(res.gross_returns).t_stat > 5  # raw long-only: "significant"
    assert abs(newey_west_ttest(res.tested_returns()).t_stat) < 3  # vs benchmark: nothing
