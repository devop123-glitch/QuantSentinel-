"""Ridge regression on past returns, trained on an initial window."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

COST_PER_UNIT_TURNOVER = 0.0015


def generate_signals(prices: pd.DataFrame, train_days: int = 500, horizon: int = 5, top: float = 0.8) -> pd.DataFrame:
    returns = prices.pct_change()
    x_short = prices / prices.shift(5) - 1
    x_long = prices.shift(21) / prices.shift(126) - 1
    realised = returns.rolling(horizon).sum()
    frame = pd.DataFrame({
        "x_short": x_short.shift(horizon).stack(),
        "x_long": x_long.shift(horizon).stack(),
        "y": realised.stack(),
    }).dropna()
    split_date = prices.index[min(train_days, len(prices) - 1)]
    train = frame[frame.index.get_level_values(0) < split_date]
    model = Ridge(alpha=1.0)
    model.fit(train[["x_short", "x_long"]], train["y"])
    live = pd.DataFrame({"x_short": x_short.stack(), "x_long": x_long.stack()}).dropna()
    live["score"] = model.predict(live[["x_short", "x_long"]])
    score = live["score"].unstack().reindex(index=prices.index, columns=prices.columns)
    score[prices.index < split_date] = np.nan  # no positions while the model is trained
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
