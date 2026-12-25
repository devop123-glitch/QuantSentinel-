"""Leak tests: no future index membership and no future fundamentals in any date query."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from backend.data_layer.calendar import TradingCalendar
from backend.data_layer.fundamentals import (
    compute_available_from,
    events_known_as_of,
    surprise_panel,
)
from backend.data_layer.universe import IndexMembership, MembershipError

# ------------------------------------------------------------------ membership


def _simulate(
    seed: int, n_members: int = 10, n_events: int = 12
) -> tuple[dict[date, set[str]], set[str], pd.DataFrame]:
    """Forward-simulate a true membership history with replacement events."""
    import random

    rnd = random.Random(seed)
    pool = [f"S{i:02d}" for i in range(40)]
    members = set(pool[:n_members])
    outside = [s for s in pool if s not in members]
    start = date(2019, 1, 1)
    eff_dates = sorted({start + timedelta(days=rnd.randint(10, 2500)) for _ in range(n_events)})
    truth: dict[date, set[str]] = {}
    changes = []
    current = set(members)
    for eff in eff_dates:
        out_sym = rnd.choice(sorted(current))
        in_sym = rnd.choice(outside)
        outside.remove(in_sym)
        outside.append(out_sym)  # removed stocks can come back later
        current = (current - {out_sym}) | {in_sym}
        truth[eff] = set(current)
        changes += [
            {"effective_date": eff, "symbol": in_sym, "action": "ADD"},
            {"effective_date": eff, "symbol": out_sym, "action": "REMOVE"},
        ]
    truth[start] = set(members)
    return truth, current, pd.DataFrame(changes)


def _truth_at(truth: dict[date, set[str]], d: date) -> set[str]:
    key = max(k for k in truth if k <= d)
    return truth[key]


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_reconstruction_matches_forward_truth_on_every_date(seed: int) -> None:
    truth, snapshot, changes = _simulate(seed)
    m = IndexMembership.from_snapshot_and_changes("TEST", snapshot, changes)
    first = min(truth)
    for offset in range(0, 2600, 7):
        d = first + timedelta(days=offset)
        assert m.members_as_of(d) == _truth_at(truth, d), d


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_no_symbol_is_a_member_before_its_add_date(seed: int) -> None:
    _, snapshot, changes = _simulate(seed)
    m = IndexMembership.from_snapshot_and_changes("TEST", snapshot, changes)
    for row in changes[changes.action == "ADD"].itertuples():
        day_before = row.effective_date - timedelta(days=1)
        later_adds = changes[
            (changes.symbol == row.symbol)
            & (changes.action == "REMOVE")
            & (changes.effective_date < row.effective_date)
        ]
        if later_adds.empty:  # not a re-entry: must be absent on the day before its first ADD
            assert row.symbol not in m.members_as_of(day_before)
        assert row.symbol in m.members_as_of(row.effective_date)


def test_mask_agrees_with_members_as_of() -> None:
    _, snapshot, changes = _simulate(7)
    m = IndexMembership.from_snapshot_and_changes("TEST", snapshot, changes)
    dates = pd.bdate_range("2019-01-01", "2026-01-01", freq="W-MON")
    mask = m.mask(dates)
    for d in dates[::5]:
        assert set(mask.columns[mask.loc[d]]) == m.members_as_of(d)


def test_inconsistent_change_log_is_rejected() -> None:
    changes = pd.DataFrame([{"effective_date": "2024-03-28", "symbol": "NEW", "action": "ADD"}])
    with pytest.raises(MembershipError, match="REMOVE is missing"):
        IndexMembership.from_snapshot_and_changes("T", {"A", "B"}, changes)


def test_real_nifty50_reference_data_is_consistent() -> None:
    m = IndexMembership.from_reference("NIFTY 50")
    # Yes Bank was removed effective 19-Mar-2020.
    assert "YESBANK" in m.members_as_of(date(2020, 3, 18))
    assert "YESBANK" not in m.members_as_of(date(2020, 3, 19))
    # Trent joined on 30-Sep-2024; it must not be in the universe before that.
    assert "TRENT" not in m.members_as_of(date(2024, 9, 27))
    assert "TRENT" in m.members_as_of(date(2024, 9, 30))
    # BSE replaced Wipro effective 30-Sep-2026.
    assert "WIPRO" in m.members_as_of(date(2026, 9, 29)) and "BSE" not in m.members_as_of(
        date(2026, 9, 29)
    )
    # Exactly 50 members on every date in the covered period.
    for d in pd.bdate_range(m.coverage_start, "2026-11-01", freq="MS"):
        assert len(m.members_as_of(d)) == 50, d


# ------------------------------------------------------------------ earnings


@pytest.fixture
def cal() -> TradingCalendar:
    return TradingCalendar(pd.bdate_range("2024-01-01", "2024-12-31"))


def test_available_from_respects_market_close(cal: TradingCalendar) -> None:
    ann = pd.Series(
        pd.to_datetime(
            [
                "2024-04-12 15:45",
                "2024-04-12 11:00",
                "2024-04-13 10:00",
                "2024-04-12 15:30",
            ]
        ).tz_localize("Asia/Kolkata")
    )
    out = compute_available_from(ann, cal)
    assert list(out) == [
        pd.Timestamp("2024-04-15"),  # after the close on Friday -> Monday
        pd.Timestamp("2024-04-12"),  # during the session -> same day's close reflects it
        pd.Timestamp("2024-04-15"),  # Saturday -> next session
        pd.Timestamp("2024-04-15"),  # exactly at the close -> next session
    ]


def test_naive_announcement_times_are_rejected(cal: TradingCalendar) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_available_from(pd.Series(pd.to_datetime(["2024-04-12 10:00"])), cal)


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["TCS", "TCS", "INFY"],
            "available_from": pd.to_datetime(["2024-01-12", "2024-04-15", "2024-04-18"]),
            "surprise_pct": [1.5, -2.0, 3.0],
        }
    )


def test_events_known_as_of_excludes_future() -> None:
    ev = _events()
    assert len(events_known_as_of(ev, "2024-04-14")) == 1
    assert len(events_known_as_of(ev, "2024-04-15")) == 2


@settings(max_examples=30, deadline=None)
@given(future_value=st.floats(-50, 50), days_ahead=st.integers(1, 200))
def test_surprise_panel_unchanged_by_appending_future_events(
    future_value: float, days_ahead: int
) -> None:
    """The defining property of point-in-time data: adding information dated after T must not
    change anything known at or before T."""
    dates = pd.bdate_range("2024-01-01", "2024-06-28")
    base = surprise_panel(_events(), dates, ["TCS", "INFY"])
    cutoff = dates[-1]
    future = pd.DataFrame(
        {
            "symbol": ["TCS", "INFY"],
            "available_from": [cutoff + pd.Timedelta(days=days_ahead)] * 2,
            "surprise_pct": [future_value] * 2,
        }
    )
    extended = surprise_panel(pd.concat([_events(), future]), dates, ["TCS", "INFY"])
    pd.testing.assert_frame_equal(base, extended)


def test_surprise_panel_values_and_staleness() -> None:
    dates = pd.bdate_range("2024-01-01", "2024-09-30")
    p = surprise_panel(_events(), dates, ["TCS", "INFY"], max_age_days=100)
    assert pd.isna(p.loc["2024-01-11", "TCS"])
    assert p.loc["2024-01-12", "TCS"] == 1.5  # known from its available_from session
    assert p.loc["2024-04-12", "TCS"] == 1.5
    assert p.loc["2024-04-15", "TCS"] == -2.0
    assert pd.isna(p.loc["2024-09-30", "TCS"])  # older than 100 days -> stale -> NaN


def test_events_before_the_calendar_are_dropped_not_piled_onto_day_one(
    cal: TradingCalendar,
) -> None:
    """Regression: Yahoo returns earnings from years before our price history. They must not
    all be mapped to the first session of the calendar."""
    ann = pd.Series(
        pd.to_datetime(["2015-01-15 16:00", "2019-07-09 16:00", "2024-04-12 16:00"]).tz_localize(
            "Asia/Kolkata"
        )
    )
    out = compute_available_from(ann, cal)
    assert out.isna().tolist() == [True, True, False]
    assert out.iloc[2] == pd.Timestamp("2024-04-15")


def test_unknown_time_of_day_is_treated_as_after_the_close(cal: TradingCalendar) -> None:
    # A bare date arrives as midnight UTC (05:30 IST). We must not assume it was pre-market.
    ann = pd.Series(pd.to_datetime(["2024-07-09 00:00"]).tz_localize("UTC"))
    assert compute_available_from(ann, cal).iloc[0] == pd.Timestamp("2024-07-10")
