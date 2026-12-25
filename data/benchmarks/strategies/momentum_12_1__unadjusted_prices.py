"""Cross-sectional 12-1 momentum: hold the top fifth of past winners."""

import numpy as np
import pandas as pd

COST_PER_UNIT_TURNOVER = 0.0015


def generate_signals(prices: pd.DataFrame, lookback: int = 252, skip: int = 21, top: float = 0.8) -> pd.DataFrame:
    returns = prices.pct_change()
    score = prices.shift(skip) / prices.shift(lookback) - 1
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


def load_prices(path: str) -> pd.DataFrame:
    """Load prices from a CSV export (Date, Symbol, Close, Adj Close columns)."""
    raw = pd.read_csv(path, parse_dates=["Date"])
    return raw.set_index(["Date", "Symbol"])["Close"].unstack()
