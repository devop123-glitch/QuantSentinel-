from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from backend.data_layer.calendar import TradingCalendar
from backend.data_layer.reconcile import reconcile_closes
from backend.data_layer.sources.base import DataSourceError, validate_price_frame
from backend.data_layer.sources.nse_source import _to_number, utc_stamp_to_ist_date
from backend.data_layer.sources.yfinance_source import yahoo_symbol


def test_jugaad_utc_timestamps_map_to_ist_session_date() -> None:
    # NSE's CH_TIMESTAMP for the 15-Jun-2018 session arrives as 14-Jun 18:30 (UTC, tz dropped).
    stamps = pd.Series(pd.to_datetime(["2018-06-14 18:30:00", "2018-06-13 18:30:00"]))
    assert list(utc_stamp_to_ist_date(stamps)) == [
        pd.Timestamp("2018-06-15"),
        pd.Timestamp("2018-06-14"),
    ]
    # True IST midnights are left on the same date.
    assert list(utc_stamp_to_ist_date(pd.Series(pd.to_datetime(["2018-06-15"])))) == [
        pd.Timestamp("2018-06-15")
    ]


def test_indian_digit_grouping_parsed() -> None:
    assert _to_number(pd.Series(["1,16,92,314", "2,076.00", "-"])).tolist()[:2] == [
        11692314.0,
        2076.0,
    ]
    assert np.isnan(_to_number(pd.Series(["-"])).iloc[0])


def test_validate_price_frame_never_returns_empty() -> None:
    with pytest.raises(DataSourceError):
        validate_price_frame(pd.DataFrame(), source="x", symbol="TCS")
    bad = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [0.0], "volume": [1.0]},
        index=pd.to_datetime(["2024-01-01"]),
    )
    with pytest.raises(DataSourceError):
        validate_price_frame(bad, source="x", symbol="TCS")


def test_validate_dedupes_and_sorts() -> None:
    df = pd.DataFrame(
        {
            "open": [1.0, 2.0, 3.0],
            "high": [1.0, 2.0, 3.0],
            "low": [1.0, 2.0, 3.0],
            "close": [1.0, 2.0, 3.0],
            "volume": [1.0, 1.0, 1.0],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-02"]),
    )
    out = validate_price_frame(df, source="x", symbol="T")
    assert list(out.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]
    assert out["close"].iloc[-1] == 3.0


def test_yahoo_symbol_mapping() -> None:
    assert yahoo_symbol("TCS") == "TCS.NS"
    assert yahoo_symbol("^NSEI") == "^NSEI"
    assert yahoo_symbol("AAPL.US") == "AAPL.US"


@pytest.fixture
def cal() -> TradingCalendar:
    # Fri 1-Mar, Mon 4-Mar, Tue 5-Mar 2024 (pretend Wed 6-Mar was a holiday), Thu 7-Mar.
    return TradingCalendar(pd.to_datetime(["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-07"]))


def test_calendar_queries(cal: TradingCalendar) -> None:
    assert cal.is_trading_day(date(2024, 3, 4))
    assert not cal.is_trading_day(date(2024, 3, 6))  # observed holiday
    assert not cal.is_trading_day(date(2024, 3, 2))  # Saturday
    assert cal.next_session(date(2024, 3, 5)) == pd.Timestamp("2024-03-07")
    assert cal.next_session(date(2024, 3, 2)) == pd.Timestamp("2024-03-04")
    assert cal.next_session(date(2024, 3, 4), inclusive=True) == pd.Timestamp("2024-03-04")
    assert cal.previous_session(date(2024, 3, 4)) == pd.Timestamp("2024-03-01")
    assert cal.offset(date(2024, 3, 1), 3) == pd.Timestamp("2024-03-07")
    with pytest.raises(KeyError):
        cal.offset(date(2024, 3, 6), 1)


def test_calendar_extends_past_observed_data_with_weekdays(cal: TradingCalendar) -> None:
    assert cal.next_session(date(2024, 3, 7)) == pd.Timestamp("2024-03-08")  # Friday
    assert cal.next_session(date(2024, 3, 8)) == pd.Timestamp("2024-03-11")  # skips weekend


def test_reconciliation_is_scale_invariant_and_explains_events() -> None:
    dates = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    raw = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 60)), index=dates)
    # Source B is split-adjusted (a 2:1 split on day 30) — levels differ, returns agree...
    b = raw.copy()
    b.iloc[:30] /= 2
    a = raw.copy()
    a.iloc[30:] /= 2  # ...source A is raw: shows the mechanical -50% on the ex-date
    rep = reconcile_closes(
        a,
        raw.copy(),
        symbol="X",
        source_a="a",
        source_b="b",
        known_event_dates=pd.DatetimeIndex([dates[30]]),
    )
    assert rep.n_common == 60
    assert len(rep.flagged) == 1 and rep.n_unexplained == 0 and rep.ok
    # One bad print in source A that is not an event -> flagged as unexplained.
    a2 = raw.copy()
    a2.iloc[40] *= 1.05
    rep2 = reconcile_closes(a2, raw, symbol="X", source_a="a", source_b="b", tolerance=0.01)
    assert rep2.n_unexplained == 2  # the spike and the reversal next day


def test_truncated_response_is_rejected_not_ingested() -> None:
    from datetime import date as d

    from backend.data_layer.sources.nse_source import check_completeness

    full = pd.bdate_range("2025-11-11", "2026-11-11")
    check_completeness(
        full[: int(len(full) * 0.95)].append(full[-5:]), d(2025, 11, 11), d(2026, 11, 11), what="x"
    )
    # NSE's index endpoint returned only the first 70 sessions of a one-year request.
    with pytest.raises(DataSourceError, match="truncated"):
        check_completeness(full[:70], d(2025, 11, 11), d(2026, 11, 11), what="NIFTY 50")
    # A stock listed mid-window is judged from its first session, not from `start`.
    check_completeness(full[-100:], d(2025, 11, 11), d(2026, 11, 11), what="new listing")
