"""Corporate-action adjustment, anchored on a real case: TCS 1:1 bonus, ex-date 31-May-2018.

NSE raw closes around the ex-date were ~3514 (30-May) and 1741.05 (31-May). Yahoo's
split-adjusted series (an independent source) reports 1757.05 for 30-May, i.e. 3514.10 / 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from backend.data_layer.adjust import (
    action_factor,
    adjust_prices,
    compute_adjustment_factors,
    detect_unexplained_jumps,
)

TCS_RAW = pd.Series(
    [3585.80, 3502.05, 3523.50, 3514.10, 1741.05, 1732.45],
    index=pd.to_datetime(
        ["2018-05-25", "2018-05-28", "2018-05-29", "2018-05-30", "2018-05-31", "2018-06-01"]
    ),
)
TCS_BONUS = pd.DataFrame(
    {
        "ex_date": [pd.Timestamp("2018-05-31")],
        "action_type": ["bonus"],
        "ratio_num": [2.0],
        "ratio_den": [1.0],
        "dividend_amount": [None],
    }
)


def test_tcs_bonus_matches_independent_yahoo_adjusted_close() -> None:
    factors = compute_adjustment_factors(TCS_RAW, TCS_BONUS, include_dividends=False)
    adj = TCS_RAW * factors
    assert adj["2018-05-30"] == pytest.approx(1757.05, abs=0.01)  # Yahoo's split-adjusted value
    assert adj["2018-05-31"] == pytest.approx(1741.05)  # on/after ex-date: unchanged
    # The raw series shows a fake -50% "crash"; the adjusted one shows the true -0.9% move.
    assert TCS_RAW.pct_change()["2018-05-31"] < -0.49
    assert adj.pct_change()["2018-05-31"] == pytest.approx(1741.05 / 1757.05 - 1)


def test_unexplained_jump_detected_only_without_the_action() -> None:
    no_actions = TCS_BONUS.iloc[0:0]
    assert list(detect_unexplained_jumps(TCS_RAW, no_actions)) == [pd.Timestamp("2018-05-31")]
    assert len(detect_unexplained_jumps(TCS_RAW, TCS_BONUS)) == 0


def test_split_factor_and_volume_inverse_adjustment() -> None:
    raw = pd.DataFrame(
        {
            "open": [100.0, 20.0],
            "high": [100.0, 20.0],
            "low": [100.0, 20.0],
            "close": [100.0, 20.0],
            "volume": [1000.0, 5000.0],
        },
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    split = pd.DataFrame(
        {
            "ex_date": [pd.Timestamp("2024-01-02")],
            "action_type": ["split"],
            "ratio_num": [10.0],
            "ratio_den": [2.0],
            "dividend_amount": [None],
        }
    )
    adj = adjust_prices(raw, split)
    assert adj["close"].tolist() == [20.0, 20.0]
    assert adj["volume"].tolist() == [5000.0, 5000.0]
    # Turnover (price x volume) is invariant to share-count adjustments.
    assert (adj["close"] * adj["volume"]).tolist() == (raw["close"] * raw["volume"]).tolist()


def test_dividend_total_return_factor() -> None:
    raw = pd.Series([100.0, 95.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    div = pd.DataFrame(
        {
            "ex_date": [pd.Timestamp("2024-01-02")],
            "action_type": ["dividend"],
            "ratio_num": [None],
            "ratio_den": [None],
            "dividend_amount": [5.0],
        }
    )
    f = compute_adjustment_factors(raw, div)
    # Price fell exactly by the dividend: the total return is zero.
    assert (raw * f).pct_change().iloc[-1] == pytest.approx(0.0)
    assert compute_adjustment_factors(raw, div, include_dividends=False).tolist() == [1.0, 1.0]


def test_action_before_history_is_ignored_and_bad_ratio_rejected() -> None:
    old = TCS_BONUS.assign(ex_date=pd.Timestamp("2010-01-01"))
    assert compute_adjustment_factors(TCS_RAW, old).eq(1.0).all()
    with pytest.raises(ValueError, match="invalid ratio"):
        action_factor("split", 0, 1, None, None)


@settings(max_examples=60, deadline=None)
@given(
    ratio=st.sampled_from([(2, 1), (5, 1), (3, 2), (10, 1), (1, 10)]),
    true_ret=st.floats(min_value=-0.1, max_value=0.1),
    n_before=st.integers(min_value=1, max_value=20),
)
def test_property_adjusted_return_equals_economic_return(
    ratio: tuple[int, int], true_ret: float, n_before: int
) -> None:
    """For any share action, the adjusted return across the ex-date equals the true return."""
    num, den = ratio
    rng = np.random.default_rng(n_before)
    before = 100 * np.cumprod(1 + rng.normal(0, 0.01, n_before))
    after_price = before[-1] * (1 + true_ret) * den / num  # raw price mechanically rescaled
    dates = pd.bdate_range("2024-01-01", periods=n_before + 1)
    raw = pd.Series([*before, after_price], index=dates)
    act = pd.DataFrame(
        {
            "ex_date": [dates[-1]],
            "action_type": ["split"],
            "ratio_num": [float(num)],
            "ratio_den": [float(den)],
            "dividend_amount": [None],
        }
    )
    adj = raw * compute_adjustment_factors(raw, act)
    assert adj.pct_change().iloc[-1] == pytest.approx(true_ret, abs=1e-9)
