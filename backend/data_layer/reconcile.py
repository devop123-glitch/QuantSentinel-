"""Cross-source reconciliation of daily prices.

Two sources can disagree on *levels* for legitimate reasons (Yahoo's close is split-adjusted,
NSE's is raw), so we compare *daily returns*, which are invariant to a constant scale factor.
A day is flagged when the two returns differ by more than ``tolerance``. Flags on known
corporate-action ex-dates are expected (one source adjusts, the other does not) and are
reported separately as "explained".

A high unexplained-flag rate means at least one source is wrong for that symbol; ingestion
logs it and the data-freshness endpoint surfaces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ReconciliationReport:
    symbol: str
    source_a: str
    source_b: str
    n_common: int
    n_only_a: int
    n_only_b: int
    max_abs_return_diff: float
    flagged: pd.DataFrame = field(repr=False)  # date, ret_a, ret_b, diff, explained
    max_unexplained_fraction: float = 0.01

    @property
    def n_unexplained(self) -> int:
        return int((~self.flagged["explained"]).sum()) if not self.flagged.empty else 0

    @property
    def ok(self) -> bool:
        if self.n_common == 0:
            return False
        return self.n_unexplained / self.n_common <= self.max_unexplained_fraction

    def summary(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "sources": [self.source_a, self.source_b],
            "n_common": self.n_common,
            "n_only_a": self.n_only_a,
            "n_only_b": self.n_only_b,
            "n_flagged": len(self.flagged),
            "n_unexplained": self.n_unexplained,
            "max_abs_return_diff": self.max_abs_return_diff,
            "ok": self.ok,
        }


def reconcile_closes(
    close_a: pd.Series,
    close_b: pd.Series,
    *,
    symbol: str,
    source_a: str,
    source_b: str,
    tolerance: float = 0.005,
    known_event_dates: pd.DatetimeIndex | None = None,
) -> ReconciliationReport:
    """Compare two close-price series for the same instrument via daily returns."""
    a, b = close_a.dropna().sort_index(), close_b.dropna().sort_index()
    common = a.index.intersection(b.index)
    ret_a = a.loc[common].pct_change()
    ret_b = b.loc[common].pct_change()
    diff = (ret_a - ret_b).abs().dropna()

    flagged_idx = diff.index[diff > tolerance]
    events = known_event_dates if known_event_dates is not None else pd.DatetimeIndex([])
    flagged = pd.DataFrame(
        {
            "ret_a": ret_a.loc[flagged_idx],
            "ret_b": ret_b.loc[flagged_idx],
            "diff": diff.loc[flagged_idx],
            "explained": flagged_idx.isin(events),
        },
        index=flagged_idx,
    )
    return ReconciliationReport(
        symbol=symbol,
        source_a=source_a,
        source_b=source_b,
        n_common=len(common),
        n_only_a=len(a.index.difference(b.index)),
        n_only_b=len(b.index.difference(a.index)),
        max_abs_return_diff=float(diff.max()) if not diff.empty else float(np.nan),
        flagged=flagged,
    )
