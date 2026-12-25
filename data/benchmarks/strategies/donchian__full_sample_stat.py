"""Donchian channel position: where price sits in its recent range."""

import numpy as np
import pandas as pd

COST_PER_UNIT_TURNOVER = 0.0015


def generate_signals(prices: pd.DataFrame, window: int = 55, top: float = 0.8) -> pd.DataFrame:
    returns = prices.pct_change()
    upper = prices.rolling(window).max().shift(1)
    lower = prices.rolling(window).min().shift(1)
    score = (prices - lower) / (upper - lower)
    score = (score - score.mean()) / score.std()  # standardise each stock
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
