"""NSE data via the unofficial `jugaad-data` and `nselib` libraries.

Both scrape public NSE endpoints and can break whenever NSE changes its website, so every
call is wrapped to raise `DataSourceError` (never return empty data) and callers fall back to
another source. Two parsing traps are handled here:

1. jugaad-data returns NSE's ``CH_TIMESTAMP`` (a UTC ISO string such as
   ``2018-06-14T18:30:00+00:00``) through ``np.datetime64``, which drops the timezone. The
   session of 15-Jun-2018 IST therefore shows up as 14-Jun 18:30. We shift by +5:30 (IST)
   before taking the date; without this every bar would be stamped one day early, which is
   a silent lookahead bug.
2. jugaad requests ``series=ALL`` even when asked for EQ, so block-deal (BL) and other series
   rows for the same date come back mixed in. We keep only the EQ series.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date, timedelta

import pandas as pd

from backend.core.config import get_settings
from backend.core.http import configure_tls
from backend.data_layer.corporate_actions import parse_subject
from backend.data_layer.sources.base import (
    ACTION_COLUMNS,
    CorporateActionSource,
    DataSourceError,
    IndexSource,
    PriceSource,
    validate_price_frame,
)

log = logging.getLogger(__name__)
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)


def _ddmmyyyy(d: date) -> str:
    return d.strftime("%d-%m-%Y")


def _to_number(s: pd.Series) -> pd.Series:
    """'1,16,92,314' (Indian digit grouping) / '-' -> float."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


def check_completeness(
    dates: pd.DatetimeIndex,
    start: date,
    end: date,
    *,
    what: str,
    min_ratio: float = 0.85,
    allow_early_end: bool = False,
) -> None:
    """Raise if a series covers far fewer sessions than the weekdays in its window.

    NSE trades on ~93-95% of weekdays (holidays). Anything below ``min_ratio`` means the
    response was truncated or has gaps — exactly the silent failure we must not ingest.
    Short windows (< 20 weekdays) are skipped: a few holidays make the ratio meaningless.
    """
    first = max(pd.Timestamp(start), dates.min()) if len(dates) else pd.Timestamp(start)
    last = pd.Timestamp(end)
    if allow_early_end and len(dates):
        # Stocks can stop trading (HDFC Ltd was delisted in July 2023 after its merger), so
        # for prices we only check for gaps *within* the observed range. Ingestion separately
        # records symbols whose history ends early.
        last = min(last, dates.max())
    weekdays = len(pd.bdate_range(first, last))
    if weekdays < 20:
        if len(dates) == 0:
            raise DataSourceError(f"nselib: no rows for {what}")
        return
    ratio = len(dates) / weekdays
    if ratio < min_ratio:
        raise DataSourceError(
            f"nselib: {what} looks truncated: {len(dates)} sessions for {weekdays} weekdays "
            f"({ratio:.0%}) between {first.date()} and {last.date()}"
        )


def utc_stamp_to_ist_date(values: pd.Series) -> pd.DatetimeIndex:
    """Map naive timestamps that are really UTC instants to the IST calendar date."""
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        return idx.tz_convert("Asia/Kolkata").tz_localize(None).normalize()
    # Adding +5:30 to a true IST midnight keeps the same date; to 18:30 UTC moves it forward.
    return (idx + IST_OFFSET).normalize()


class JugaadPriceSource(PriceSource):
    name = "jugaad"

    def __init__(self) -> None:
        # Keep jugaad's on-disk response cache inside the project, not in the user profile.
        os.environ.setdefault("J_CACHE_DIR", str(get_settings().cache_dir / "jugaad"))
        configure_tls()

    def fetch_daily_prices(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        from jugaad_data.nse import stock_df

        try:
            raw = stock_df(symbol=symbol, from_date=start, to_date=end, series="EQ")
        except Exception as exc:  # library raises bare Exceptions / KeyErrors on NSE changes
            raise DataSourceError(f"jugaad: {symbol}: {type(exc).__name__}: {exc}") from exc
        if raw is None or raw.empty:
            raise DataSourceError(f"jugaad: no rows for {symbol} {start}..{end}")
        raw = raw[raw["SERIES"].astype(str).str.strip() == "EQ"]
        df = pd.DataFrame(
            {
                "open": raw["OPEN"].astype(float).to_numpy(),
                "high": raw["HIGH"].astype(float).to_numpy(),
                "low": raw["LOW"].astype(float).to_numpy(),
                "close": raw["CLOSE"].astype(float).to_numpy(),
                "volume": raw["VOLUME"].astype(float).to_numpy(),
            },
            index=utc_stamp_to_ist_date(raw["DATE"]),
        )
        out = validate_price_frame(df, source=self.name, symbol=symbol)
        check_completeness(out.index, start, end, what=f"prices {symbol}", allow_early_end=True)
        return out


class NselibPriceSource(PriceSource):
    name = "nselib"

    def __init__(self) -> None:
        configure_tls()

    def fetch_daily_prices(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        from nselib import capital_market

        try:
            raw = capital_market.price_volume_data(symbol, _ddmmyyyy(start), _ddmmyyyy(end))
        except Exception as exc:
            raise DataSourceError(f"nselib: {symbol}: {type(exc).__name__}: {exc}") from exc
        if raw is None or raw.empty:
            raise DataSourceError(f"nselib: no rows for {symbol}")
        raw = raw[raw["Series"].astype(str).str.strip() == "EQ"]
        df = pd.DataFrame(
            {
                "open": _to_number(raw["OpenPrice"]).to_numpy(),
                "high": _to_number(raw["HighPrice"]).to_numpy(),
                "low": _to_number(raw["LowPrice"]).to_numpy(),
                "close": _to_number(raw["ClosePrice"]).to_numpy(),
                "volume": _to_number(raw["TotalTradedQuantity"]).to_numpy(),
            },
            index=pd.to_datetime(raw["Date"], format="%d-%b-%Y"),
        )
        out = validate_price_frame(df, source=self.name, symbol=symbol)
        check_completeness(out.index, start, end, what=f"prices {symbol}", allow_early_end=True)
        return out


class NselibIndexSource(IndexSource):
    """NSE index levels (NIFTY 50, sector indices) and India VIX."""

    name = "nselib"

    def __init__(self) -> None:
        configure_tls()

    #: NSE's index-history endpoint silently truncates responses at ~70 rows, so a one-year
    #: request returns only the first ~3 months. We request 60-calendar-day windows (~42
    #: sessions) and then verify completeness.
    WINDOW_DAYS = 60

    def fetch_index_close(self, index_name: str, start: date, end: date) -> pd.Series:
        from nselib import capital_market

        frames = []
        cursor = start
        while cursor <= end:
            chunk_end = min(end, cursor + timedelta(days=self.WINDOW_DAYS - 1))
            try:
                if index_name.upper() == "INDIA VIX":
                    raw = capital_market.india_vix_data(_ddmmyyyy(cursor), _ddmmyyyy(chunk_end))
                else:
                    raw = capital_market.index_data(
                        index_name, _ddmmyyyy(cursor), _ddmmyyyy(chunk_end)
                    )
            except Exception as exc:
                raise DataSourceError(f"nselib: index {index_name}: {exc}") from exc
            if raw is not None and not raw.empty:
                frames.append(raw)
            cursor = chunk_end + timedelta(days=1)
        if not frames:
            raise DataSourceError(f"nselib: no rows for index {index_name}")
        raw = pd.concat(frames, ignore_index=True)
        s = pd.Series(
            _to_number(raw["CLOSE_INDEX_VAL"]).to_numpy(),
            index=pd.to_datetime(raw["TIMESTAMP"], format="%d-%b-%Y"),
            name=index_name,
        )
        s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
        s.index.name = "date"
        check_completeness(s.index, start, end, what=f"index {index_name}")
        return s


class NselibCorporateActionSource(CorporateActionSource):
    """Market-wide corporate actions from NSE's corporate-filings API, parsed from free text."""

    name = "nse"

    def __init__(self) -> None:
        configure_tls()

    def fetch_corporate_actions(self, start: date, end: date) -> pd.DataFrame:
        from nselib import capital_market

        delay = get_settings().nse_request_delay_s
        frames = []
        # The NSE endpoint is reliable for windows up to ~1 year; chunk longer ranges.
        cursor = start
        while cursor <= end:
            chunk_end = min(end, date(cursor.year, 12, 31))
            try:
                raw = capital_market.corporate_actions_for_equity(
                    _ddmmyyyy(cursor), _ddmmyyyy(chunk_end)
                )
            except Exception as exc:
                raise DataSourceError(
                    f"nse: corporate actions {cursor}..{chunk_end}: {exc}"
                ) from exc
            frames.append(raw)
            cursor = date(cursor.year + 1, 1, 1)
            time.sleep(delay)
        raw_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return parse_nse_actions(raw_all)


def parse_nse_actions(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn NSE's corporate-action rows into ACTION_COLUMNS (+ description)."""
    rows: list[dict[str, object]] = []
    if raw is None or raw.empty:
        return pd.DataFrame(columns=[*ACTION_COLUMNS, "description"])
    eq = raw[raw["series"].astype(str).str.strip() == "EQ"]
    for rec in eq.itertuples(index=False):
        ex = pd.to_datetime(str(rec.exDate), format="%d-%b-%Y", errors="coerce")
        if pd.isna(ex):
            continue
        for act in parse_subject(str(rec.subject)):
            if act.action_type == "unhandled":
                log.warning(
                    "unhandled corporate action %s %s: %s", rec.symbol, ex.date(), rec.subject
                )
            rows.append(
                {
                    "symbol": str(rec.symbol).strip(),
                    "ex_date": ex.normalize(),
                    "action_type": act.action_type,
                    "ratio_num": act.ratio_num,
                    "ratio_den": act.ratio_den,
                    "dividend_amount": act.dividend_amount,
                    "description": act.description,
                }
            )
    return pd.DataFrame(rows, columns=[*ACTION_COLUMNS, "description"])
