"""Yahoo Finance via `yfinance` — fallback for NSE stocks and source for US tickers, India VIX,
USD/INR and earnings-announcement dates.

Important: Yahoo's "Close" (even with ``auto_adjust=False``) is *split-adjusted* — for TCS the
close on 25-May-2018 is reported as 1792.90 although the stock traded near 3586 before its
1:1 bonus. So Yahoo prices are never stored as raw exchange prices; ``split_adjusted=True``
tells ingestion to use them only for return-based reconciliation or as a last-resort fallback
(with corporate-action adjustment skipped for splits).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

import pandas as pd

from backend.core.http import ca_bundle_path
from backend.data_layer.sources.base import (
    ACTION_COLUMNS,
    DataSourceError,
    IndexSource,
    PriceSource,
    validate_price_frame,
)

log = logging.getLogger(__name__)

# Our index/macro names -> Yahoo tickers.
YAHOO_INDEX_TICKERS = {
    "NIFTY 50": "^NSEI",
    "INDIA VIX": "^INDIAVIX",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "USDINR": "INR=X",
}


@lru_cache(maxsize=1)
def _session() -> Any:
    # yfinance requires a curl_cffi session; give it a CA bundle that includes OS roots.
    from curl_cffi import requests as curl_requests

    return curl_requests.Session(impersonate="chrome", verify=ca_bundle_path())  # type: ignore[arg-type]


def yahoo_symbol(symbol: str) -> str:
    """NSE symbol -> Yahoo ticker. Symbols with a suffix or caret are passed through."""
    if symbol.startswith("^") or "." in symbol or "=" in symbol:
        return symbol
    return f"{symbol}.NS"


def _history(ticker: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    try:
        # yfinance's `end` is exclusive.
        hist = yf.Ticker(ticker, session=_session()).history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
            actions=True,
        )
    except Exception as exc:
        raise DataSourceError(f"yfinance: {ticker}: {type(exc).__name__}: {exc}") from exc
    if hist is None or hist.empty:
        raise DataSourceError(f"yfinance: no rows for {ticker} {start}..{end}")
    idx = pd.DatetimeIndex(hist.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    hist.index = idx.normalize()
    return hist


class YFinancePriceSource(PriceSource):
    name = "yfinance"
    split_adjusted = True

    def fetch_daily_prices(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        hist = _history(yahoo_symbol(symbol), start, end)
        df = hist.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        return validate_price_frame(df, source=self.name, symbol=symbol)

    def fetch_splits(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Yahoo reports splits *and bonuses* as a split ratio (TCS 1:1 bonus -> 2.0)."""
        hist = _history(yahoo_symbol(symbol), start, end)
        splits = hist["Stock Splits"]
        splits = splits[splits > 0]
        return pd.DataFrame(
            {
                "symbol": symbol,
                "ex_date": splits.index,
                "action_type": "split",
                "ratio_num": splits.to_numpy(),
                "ratio_den": 1.0,
                "dividend_amount": None,
            },
            columns=ACTION_COLUMNS,
        )


class YFinanceIndexSource(IndexSource):
    name = "yfinance"

    def fetch_index_close(self, index_name: str, start: date, end: date) -> pd.Series:
        ticker = YAHOO_INDEX_TICKERS.get(index_name.upper(), index_name)
        hist = _history(ticker, start, end)
        s = hist["Close"].astype(float).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s.name = index_name
        s.index.name = "date"
        return s


def fetch_earnings_dates(symbol: str, limit: int = 60) -> pd.DataFrame:
    """Earnings announcements with timestamps, EPS estimate, reported EPS and surprise.

    Returns columns: symbol, announced_at (tz-aware, Asia/Kolkata), eps_estimate, eps_actual,
    surprise_pct. Future (not yet reported) announcements are dropped.
    """
    import yfinance as yf

    try:
        raw = yf.Ticker(yahoo_symbol(symbol), session=_session()).get_earnings_dates(limit=limit)
    except Exception as exc:
        raise DataSourceError(f"yfinance: earnings {symbol}: {exc}") from exc
    if raw is None or raw.empty:
        raise DataSourceError(f"yfinance: no earnings dates for {symbol}")
    idx = pd.DatetimeIndex(raw.index)
    announced = idx.tz_convert("Asia/Kolkata") if idx.tz is not None else idx.tz_localize("UTC")
    out = pd.DataFrame(
        {
            "symbol": symbol,
            "announced_at": announced,
            "eps_estimate": pd.to_numeric(raw["EPS Estimate"], errors="coerce").to_numpy(),
            "eps_actual": pd.to_numeric(raw["Reported EPS"], errors="coerce").to_numpy(),
            "surprise_pct": pd.to_numeric(raw["Surprise(%)"], errors="coerce").to_numpy(),
        }
    )
    return out.dropna(subset=["eps_actual"]).sort_values("announced_at").reset_index(drop=True)
