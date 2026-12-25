"""Point-in-time index membership.

Problem: today's NIFTY 50 list contains only the survivors. Backtesting "NIFTY 50 stocks" with
today's list over 2019–2026 silently drops Yes Bank (removed March 2020 after collapsing) and
adds Trent from before it was a member, inflating returns (survivorship bias).

Approach: start from an official *current snapshot* and walk a curated *change log* backwards.
At each effective date e (newest first): a stock ADDED at e was not a member before e, so its
interval starts at e; a stock REMOVED at e was a member up to e, so an interval ending at e
is opened. What remains at the end has been a member since before the log begins.

Intervals are half-open ``[start, end)``: ``members_as_of(d)`` includes a symbol iff
``start <= d < end``. Every query is by date and can only return symbols whose interval
contains that date, so a symbol added after ``d`` can never appear at ``d``.

Reconstruction validates the log: an ADD for a symbol that is not a member at that point (or a
REMOVE for one that is) raises `MembershipError`, which catches gaps in the curated CSV.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from backend.core.config import get_settings


class MembershipError(ValueError):
    """The change log is inconsistent with the snapshot (missing or duplicated change)."""


@dataclass(frozen=True)
class MembershipInterval:
    index_name: str
    symbol: str
    start: date | None  # None = member since before the change log begins
    end: date | None  # None = still a member (exclusive bound)

    def contains(self, d: date) -> bool:
        return (self.start is None or self.start <= d) and (self.end is None or d < self.end)


class IndexMembership:
    def __init__(
        self,
        index_name: str,
        intervals: Iterable[MembershipInterval],
        coverage_start: date | None = None,
    ):
        self.index_name = index_name
        self.intervals = sorted(intervals, key=lambda i: (i.symbol, i.start or date.min))
        #: Earliest date for which membership is known to be complete and point-in-time.
        self.coverage_start = coverage_start

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_snapshot_and_changes(
        cls,
        index_name: str,
        snapshot_members: Iterable[str],
        changes: pd.DataFrame,
        coverage_start: date | None = None,
    ) -> IndexMembership:
        """``changes`` columns: effective_date, symbol, action (ADD/REMOVE).

        The snapshot must be taken on/after the last change's effective date.
        """
        df = changes.copy()
        df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.date
        df["action"] = df["action"].str.upper().str.strip()
        bad = set(df["action"]) - {"ADD", "REMOVE"}
        if bad:
            raise MembershipError(f"unknown actions {bad}")

        open_end: dict[str, date | None] = {s: None for s in snapshot_members}
        intervals: list[MembershipInterval] = []
        for eff, group in sorted(df.groupby("effective_date"), key=lambda g: g[0], reverse=True):
            for sym in group.loc[group["action"] == "ADD", "symbol"]:
                if sym not in open_end:
                    raise MembershipError(
                        f"{index_name}: {sym} added on {eff} but is not a member afterwards — "
                        "a later REMOVE is missing from the change log"
                    )
                intervals.append(MembershipInterval(index_name, sym, eff, open_end.pop(sym)))
            for sym in group.loc[group["action"] == "REMOVE", "symbol"]:
                if sym in open_end:
                    raise MembershipError(
                        f"{index_name}: {sym} removed on {eff} but is a member afterwards — "
                        "a later ADD is missing from the change log"
                    )
                open_end[sym] = eff
        intervals += [MembershipInterval(index_name, s, None, end) for s, end in open_end.items()]
        return cls(index_name, intervals, coverage_start)

    @classmethod
    def from_reference(
        cls, index_name: str = "NIFTY 50", ref_dir: Path | None = None
    ) -> IndexMembership:
        """Load from ``data/reference/index_meta.json`` and its CSVs."""
        ref = ref_dir or get_settings().reference_data_dir
        meta = json.loads((ref / "index_meta.json").read_text(encoding="utf-8"))[index_name]
        snapshot = pd.read_csv(ref / meta["snapshot_file"])
        changes = pd.read_csv(ref / meta["changes_file"])
        changes = changes[changes["index_name"] == index_name]
        cov = meta.get("coverage_start")
        return cls.from_snapshot_and_changes(
            index_name,
            snapshot["Symbol"].astype(str).str.strip(),
            changes,
            coverage_start=date.fromisoformat(cov) if cov else None,
        )

    # ---------------------------------------------------------------- queries
    def members_as_of(self, d: date | pd.Timestamp) -> set[str]:
        day = pd.Timestamp(d).date()
        return {i.symbol for i in self.intervals if i.contains(day)}

    def all_symbols(self) -> set[str]:
        """Every symbol that was a member at any time (the set to ingest prices for)."""
        return {i.symbol for i in self.intervals}

    def mask(self, dates: pd.DatetimeIndex, symbols: Iterable[str] | None = None) -> pd.DataFrame:
        """Boolean (date × symbol) frame: True where the symbol was a member on that date."""
        cols = sorted(set(symbols) if symbols is not None else self.all_symbols())
        out = pd.DataFrame(False, index=dates, columns=cols)
        day_values = dates.values
        for iv in self.intervals:
            if iv.symbol not in out.columns:
                continue
            sel = pd.Series(True, index=dates)
            if iv.start is not None:
                sel &= day_values >= pd.Timestamp(iv.start).to_datetime64()
            if iv.end is not None:
                sel &= day_values < pd.Timestamp(iv.end).to_datetime64()
            out.loc[sel.to_numpy(), iv.symbol] = True
        return out

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "index_name": i.index_name,
                    "symbol": i.symbol,
                    "start_date": i.start,
                    "end_date": i.end,
                }
                for i in self.intervals
            ]
        )
