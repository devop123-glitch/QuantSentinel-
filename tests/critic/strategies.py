"""Small strategy sources used by the critic tests."""

from __future__ import annotations

CLEAN_MOMENTUM = """
import pandas as pd

def generate_signals(prices: pd.DataFrame, lookback: int = 126) -> pd.DataFrame:
    momentum = prices.shift(21) / prices.shift(lookback) - 1
    ranks = momentum.rank(axis=1, pct=True)
    return (ranks > 0.8).astype(float)
"""

LOOKAHEAD_SHIFT = """
import pandas as pd

def generate_signals(prices: pd.DataFrame) -> pd.DataFrame:
    tomorrow = prices.pct_change().shift(-1)      # BUG: tomorrow's return, known today
    ranks = tomorrow.rank(axis=1, pct=True)
    return (ranks > 0.8).astype(float)
"""

EQUAL_WEIGHT = """
import pandas as pd

def generate_signals(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.notna().astype(float)
"""

GRID_MOMENTUM = """
import pandas as pd

PARAM_GRID = {"lookback": [42, 63, 126, 189, 252], "top": [0.7, 0.8, 0.9]}

def generate_signals(prices: pd.DataFrame, lookback: int = 126, top: float = 0.8) -> pd.DataFrame:
    momentum = prices.shift(5) / prices.shift(lookback) - 1
    return (momentum.rank(axis=1, pct=True) > top).astype(float)
"""

OWN_BACKTEST_NO_COSTS = """
import pandas as pd

def generate_signals(prices: pd.DataFrame) -> pd.DataFrame:
    signal = (prices > prices.rolling(50).mean()).astype(float)
    return signal

def backtest(prices: pd.DataFrame) -> float:
    signal = generate_signals(prices)
    returns = prices.pct_change()
    pnl = (signal * returns).sum(axis=1)          # same-bar execution, no costs
    return pnl.mean() / pnl.std()
"""
