"""Trend following: rank stocks by fast/slow moving-average ratio."""

import numpy as np
import pandas as pd

COST_PER_UNIT_TURNOVER = 0.0015
PARAM_GRID = {"fast_n": [5, 10, 15, 20, 30, 40], "slow_n": [50, 75, 100, 150, 200], "top": [0.6, 0.7, 0.8, 0.9]}


def generate_signals(prices: pd.DataFrame, fast_n: int = 20, slow_n: int = 100, top: float = 0.8) -> pd.DataFrame:
    returns = prices.pct_change()
    fast = prices.rolling(fast_n).mean()
    slow = prices.rolling(slow_n).mean()
    score = fast / slow - 1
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
