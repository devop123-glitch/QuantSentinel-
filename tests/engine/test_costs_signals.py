from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from backend.engine.costs import ZERO_COSTS, IndianCostModel
from backend.engine.signals import (
    SIGNAL_REGISTRY,
    SignalError,
    SignalInputs,
    compute_signal,
    momentum,
    validate_signal_params,
)
from backend.engine.synthetic import make_market

# ------------------------------------------------------------------ costs


def test_indian_cost_components_add_up() -> None:
    m = IndianCostModel()
    fees = (0.0000297 + 0.000001) * 1.18  # exchange + SEBI, plus 18% GST
    assert m.sell_rate == pytest.approx(0.001 + fees + 0.0005)
    assert m.buy_rate == pytest.approx(0.001 + 0.00015 + fees + 0.0005)
    assert m.round_trip_rate == pytest.approx(m.buy_rate + m.sell_rate)
    # Sanity: a round trip costs roughly 0.3% — STT dominates.
    assert 0.003 < m.round_trip_rate < 0.0035


def test_cost_scaling_and_validation() -> None:
    m = IndianCostModel()
    assert m.scaled(2).round_trip_rate == pytest.approx(2 * m.round_trip_rate)
    assert m.cost(100.0, 50.0) == pytest.approx(100 * m.buy_rate + 50 * m.sell_rate)
    assert ZERO_COSTS.round_trip_rate == 0
    with pytest.raises(ValueError, match="non-negative"):
        m.cost(-1, 0)


# ------------------------------------------------------------------ signals


@pytest.fixture(scope="module")
def inputs() -> SignalInputs:
    mk = make_market(n_days=700, n_assets=12, seed=1)
    surprise = pd.DataFrame(1.0, index=mk.prices.index, columns=mk.prices.columns)
    return SignalInputs(prices=mk.prices, volume=mk.volume, market=mk.market, surprise=surprise)


def test_momentum_known_values() -> None:
    idx = pd.bdate_range("2024-01-01", periods=6)
    p = pd.DataFrame({"A": [100.0, 110, 121, 133.1, 146.41, 161.051]}, index=idx)
    out = momentum(p, lookback=3, skip=1)
    # At row 3: price[t-1] / price[t-3] - 1 = 121 / 100 - 1
    assert out["A"].iloc[3] == pytest.approx(0.21)
    assert out["A"].iloc[:3].isna().all()


def test_whitelist_and_parameter_bounds() -> None:
    assert validate_signal_params("momentum", {}) == {"lookback": 252, "skip": 21}
    with pytest.raises(SignalError, match="not in the whitelist"):
        validate_signal_params("day_of_week", {})
    with pytest.raises(SignalError, match="outside allowed range"):
        validate_signal_params("momentum", {"lookback": 5000})
    with pytest.raises(SignalError, match="unknown parameters"):
        validate_signal_params("volatility", {"lookback": 20})
    with pytest.raises(SignalError, match="must be an integer"):
        validate_signal_params("volatility", {"window": 20.5})
    with pytest.raises(SignalError, match="skip must be smaller"):
        validate_signal_params("momentum", {"lookback": 30, "skip": 40})


def test_missing_input_is_an_error(inputs: SignalInputs) -> None:
    with pytest.raises(SignalError, match="needs input 'market'"):
        compute_signal("beta", {}, SignalInputs(prices=inputs.prices))


@pytest.mark.parametrize("name", sorted(SIGNAL_REGISTRY))
def test_every_signal_computes_and_has_values(name: str, inputs: SignalInputs) -> None:
    out = compute_signal(name, {}, inputs)
    assert out.shape == inputs.prices.shape
    assert out.iloc[-1].notna().all()
    assert np.isfinite(out.to_numpy()[~np.isnan(out.to_numpy())]).all()


@pytest.mark.parametrize("name", sorted(SIGNAL_REGISTRY))
@settings(max_examples=8, deadline=None)
@given(cut=st.integers(min_value=560, max_value=690), shock=st.floats(0.5, 2.0))
def test_no_signal_uses_future_data(name: str, cut: int, shock: float) -> None:
    """Changing every price/volume/market value AFTER row `cut` must not change any signal
    value at or before `cut`. This is the engine's own lookahead test."""
    mk = make_market(n_days=700, n_assets=12, seed=1)
    surprise = pd.DataFrame(1.0, index=mk.prices.index, columns=mk.prices.columns)
    base = SignalInputs(prices=mk.prices, volume=mk.volume, market=mk.market, surprise=surprise)
    p2, v2, m2, s2 = mk.prices.copy(), mk.volume.copy(), mk.market.copy(), surprise.copy()
    p2.iloc[cut + 1 :] *= shock
    v2.iloc[cut + 1 :] *= shock
    m2.iloc[cut + 1 :] *= shock
    s2.iloc[cut + 1 :] = 99.0
    changed = SignalInputs(prices=p2, volume=v2, market=m2, surprise=s2)
    a = compute_signal(name, {}, base).iloc[: cut + 1]
    b = compute_signal(name, {}, changed).iloc[: cut + 1]
    pd.testing.assert_frame_equal(a, b)


def test_beta_signal_recovers_true_beta() -> None:
    rng = np.random.default_rng(0)
    n = 1500
    m = rng.normal(0, 0.01, n)
    idx = pd.bdate_range("2018-01-01", periods=n)
    true_betas = {"LOW": 0.5, "HIGH": 1.5}
    prices = pd.DataFrame(
        {k: 100 * np.cumprod(1 + b * m + rng.normal(0, 0.005, n)) for k, b in true_betas.items()},
        index=idx,
    )
    market = pd.Series(1000 * np.cumprod(1 + m), index=idx)
    out = compute_signal("beta", {"window": 504}, SignalInputs(prices=prices, market=market))
    assert out["LOW"].iloc[-1] == pytest.approx(0.5, abs=0.08)
    assert out["HIGH"].iloc[-1] == pytest.approx(1.5, abs=0.08)
