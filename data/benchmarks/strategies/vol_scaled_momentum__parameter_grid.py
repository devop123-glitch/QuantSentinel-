"""Risk-adjusted momentum: past return divided by volatility."""

import numpy as np
import pandas as pd

COST_PER_UNIT_TURNOVER = 0.0015
PARAM_GRID = {"lookback": [42, 63, 84, 105, 126, 147, 168, 189, 210, 252], "skip": [0, 5, 10, 21], "top": [0.7, 0.8, 0.9]}


def generate_signals(prices: pd.DataFrame, lookback: int = 126, skip: int = 21, top: float = 0.8) -> pd.DataFrame:
    returns = prices.pct_change()
    mom = prices.shift(skip) / prices.shift(lookback) - 1
    vol = returns.rolling(63).std()
    score = mom / vol
    ranks = score.rank(axis=1, pct=True)
    weights = (ranks >= top).astype(float)
    return weights


def backtest(prices: pd.DataFrame) -> pd.Series:
    """The author's own backtest: positions lagged one bar, costs charged on turnover."""
    weights = generate_signals(prices)
    weights = weights.div(weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    position = weights.shift(1)
    returns = prices.pct_change()
    turnover = position.diff().abs().sum(axis=1)
    cost = turnover * COST_PER_UNIT_TURNOVER
    pnl = (position * returns).sum(axis=1) - cost
    return pnl
