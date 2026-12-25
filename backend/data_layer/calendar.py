"""NSE trading calendar.

Ground truth = the dates on which the NIFTY 50 index actually printed a close. Hand-typed
holiday lists go stale and miss special sessions (e.g. Muhurat trading on Diwali, or the
Saturday budget-day session of 1-Feb-2025); the exchange's own prints never do.

For dates after the last observed session (needed when scheduling the next run), we fall back
to weekdays minus the holidays listed in ``data/reference/nse_holidays.csv`` if present.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


class TradingCalendar:
    def __init__(self, sessions: Iterable[pd.Timestamp | date], holidays: Iterable[date] = ()):
        idx = pd.DatetimeIndex(pd.to_datetime(list(sessions))).normalize().unique().sort_values()
        if idx.empty:
            raise ValueError("a trading calendar needs at least one observed session")
        self._sessions = idx
        self._holidays = pd.DatetimeIndex(pd.to_datetime(list(holidays))).normalize()

    @classmethod
    def from_observed(
        cls, index_close: pd.Series, holiday_csv: Path | None = None
    ) -> TradingCalendar:
        holidays: list[date] = []
        if holiday_csv is not None and holiday_csv.exists():
            holidays = list(pd.to_datetime(pd.read_csv(holiday_csv)["date"]).dt.date)
        return cls(index_close.dropna().index, holidays)

    @property
    def sessions(self) -> pd.DatetimeIndex:
        return self._sessions

    @property
    def first(self) -> pd.Timestamp:
        return self._sessions[0]

    @property
    def last(self) -> pd.Timestamp:
        return self._sessions[-1]

    def is_trading_day(self, d: date | pd.Timestamp) -> bool:
        ts = pd.Timestamp(d).normalize()
        if ts <= self.last:
            return bool(self._sessions.isin([ts]).any())
        return ts.weekday() < 5 and ts not in self._holidays

    def sessions_in_range(
        self, start: date | pd.Timestamp, end: date | pd.Timestamp
    ) -> pd.DatetimeIndex:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        return self._sessions[(self._sessions >= s) & (self._sessions <= e)]

    def next_session(self, d: date | pd.Timestamp, *, inclusive: bool = False) -> pd.Timestamp:
        """First session on/after ``d`` (strictly after unless ``inclusive``)."""
        ts = pd.Timestamp(d).normalize()
        pos = int(
            np.searchsorted(
                self._sessions.values, ts.to_datetime64(), side="left" if inclusive else "right"
            )
        )
        if pos < len(self._sessions):
            return self._sessions[pos]
        cand = max(ts, self.last) + pd.Timedelta(days=1)
        if inclusive and ts > self.last:
            cand = ts
        while not self.is_trading_day(cand):
            cand += pd.Timedelta(days=1)
        return cand

    def previous_session(self, d: date | pd.Timestamp, *, inclusive: bool = False) -> pd.Timestamp:
        """Last observed session on/before ``d`` (strictly before unless ``inclusive``)."""
        ts = pd.Timestamp(d).normalize()
        pos = int(
            np.searchsorted(
                self._sessions.values, ts.to_datetime64(), side="right" if inclusive else "left"
            )
        )
        if pos == 0:
            raise KeyError(f"no session before {ts.date()} (calendar starts {self.first.date()})")
        return self._sessions[pos - 1]

    def offset(self, d: date | pd.Timestamp, n: int) -> pd.Timestamp:
        """The session ``n`` sessions after (n>0) or before (n<0) session ``d``."""
        ts = pd.Timestamp(d).normalize()
        pos = int(np.searchsorted(self._sessions.values, ts.to_datetime64()))
        if pos >= len(self._sessions) or self._sessions[pos] != ts:
            raise KeyError(f"{ts.date()} is not an observed session")
        target = pos + n
        if not 0 <= target < len(self._sessions):
            raise KeyError(f"offset {n} from {ts.date()} is outside the calendar")
        return self._sessions[target]
