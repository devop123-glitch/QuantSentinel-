"""Point-in-time earnings data.

Every earnings event carries ``announced_at`` (a timezone-aware timestamp). We derive
``available_from``: the first trading session whose *closing price* can reflect the news.

- Announced before 15:30 IST on a trading day  -> that same session.
- Announced at/after 15:30 IST, or on a holiday -> the next session.
- Time of day unknown (the source gives midnight UTC, i.e. a bare date) -> the next session.
  When in doubt we assume the news came late: being a day late only weakens a real effect,
  while being a day early would let a signal trade on news that was not out yet.
- Announced before the trading calendar begins -> NaT (the event cannot be placed; callers
  drop it). Mapping such events to the first known session would pile years of history onto
  one day.

Any query "what did we know on date d?" filters ``available_from <= d``. Using the fiscal
``period_end`` instead (a classic mistake) leaks results 4–8 weeks before they were public.
"""

from __future__ import annotations

from datetime import time

import pandas as pd

from backend.data_layer.calendar import TradingCalendar

NSE_CLOSE = time(15, 30)
IST = "Asia/Kolkata"


def compute_available_from(announced_at: pd.Series, calendar: TradingCalendar) -> pd.Series:
    """Map announcement timestamps to the first session that can price them in."""
    ts = pd.to_datetime(announced_at)
    if ts.dt.tz is None:
        raise ValueError("announced_at must be timezone-aware (naive timestamps are ambiguous)")
    local = ts.dt.tz_convert(IST)
    utc = ts.dt.tz_convert("UTC")
    out: list[pd.Timestamp] = []
    for stamp, stamp_utc in zip(local, utc, strict=True):
        day = pd.Timestamp(stamp.date())
        if day < calendar.first:
            out.append(pd.NaT)
            continue
        time_unknown = stamp_utc.time() == time(0, 0)
        same_day_ok = not time_unknown and stamp.time() < NSE_CLOSE and calendar.is_trading_day(day)
        out.append(day if same_day_ok else calendar.next_session(day))
    return pd.Series(pd.DatetimeIndex(out), index=announced_at.index, name="available_from")


def events_known_as_of(events: pd.DataFrame, as_of: pd.Timestamp | str) -> pd.DataFrame:
    """Events whose information was public by the close of ``as_of``."""
    cutoff = pd.Timestamp(as_of).normalize()
    return events[pd.to_datetime(events["available_from"]) <= cutoff]


def surprise_panel(
    events: pd.DataFrame,
    dates: pd.DatetimeIndex,
    symbols: list[str],
    *,
    value_col: str = "surprise_pct",
    max_age_days: int = 100,
) -> pd.DataFrame:
    """(date × symbol) panel of the most recent *known* earnings value.

    On each date, takes the latest event with ``available_from <= date`` and keeps it for at
    most ``max_age_days`` calendar days (one quarter plus slack), after which it is NaN —
    a two-year-old surprise is not a current signal.
    """
    panel = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    if events.empty:
        return panel
    left = pd.DataFrame({"date": dates}).sort_values("date")
    for sym in symbols:
        ev = events[events["symbol"] == sym][["available_from", value_col]].dropna()
        if ev.empty:
            continue
        ev = ev.assign(available_from=pd.to_datetime(ev["available_from"])).sort_values(
            "available_from"
        )
        merged = pd.merge_asof(
            left,
            ev,
            left_on="date",
            right_on="available_from",
            direction="backward",  # only events at or before the date: no lookahead
            allow_exact_matches=True,
        )
        age = (merged["date"] - merged["available_from"]).dt.days
        vals = merged[value_col].where(age <= max_age_days)
        panel[sym] = vals.to_numpy()
    return panel
