"""Data-source interfaces.

Every external provider sits behind one of these small abstract classes, so a broken or
rate-limited source is replaced by changing `PRICE_SOURCES` in config (spec rule 6).

Frame conventions (enforced by `validate_price_frame`):
- index: tz-naive `DatetimeIndex` named "date", holding the *Indian* calendar date of the
  session, sorted ascending, unique.
- columns: open, high, low, close, volume (floats).
- Sources must raise `DataSourceError` instead of returning an empty frame — an empty frame
  is indistinguishable from "this stock did not trade" and silently corrupts backtests.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
ACTION_COLUMNS = ["symbol", "ex_date", "action_type", "ratio_num", "ratio_den", "dividend_amount"]


class DataSourceError(RuntimeError):
    """A source could not deliver the requested data (network, parsing, or no rows)."""


class PriceSource(ABC):
    name: str
    #: True if the provider's "close" is already split/bonus adjusted (Yahoo's is).
    #: Such prices are never stored as raw prices; they are used for reconciliation only.
    split_adjusted: bool = False

    @abstractmethod
    def fetch_daily_prices(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Daily OHLCV for an NSE symbol (e.g. "TCS"), inclusive of start and end."""


class IndexSource(ABC):
    name: str

    @abstractmethod
    def fetch_index_close(self, index_name: str, start: date, end: date) -> pd.Series:
        """Daily closing level of an index (e.g. "NIFTY 50", "INDIA VIX")."""


class CorporateActionSource(ABC):
    name: str

    @abstractmethod
    def fetch_corporate_actions(self, start: date, end: date) -> pd.DataFrame:
        """Corporate actions with ex-dates in [start, end], columns ACTION_COLUMNS."""


def validate_price_frame(df: pd.DataFrame, *, source: str, symbol: str) -> pd.DataFrame:
    """Normalise and sanity-check a price frame; raise DataSourceError when unusable."""
    if df is None or df.empty:
        raise DataSourceError(f"{source}: no price rows for {symbol}")
    missing = [c for c in PRICE_COLUMNS if c not in df.columns]
    if missing:
        raise DataSourceError(f"{source}: {symbol} frame missing columns {missing}")

    out = df[PRICE_COLUMNS].astype(float)
    out.index = pd.DatetimeIndex(out.index).normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    if out.empty:
        raise DataSourceError(f"{source}: no valid (positive close) rows for {symbol}")
    return out
