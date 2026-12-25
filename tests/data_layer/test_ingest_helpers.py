from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from backend.data_layer.adjust import adjust_prices, detect_unexplained_jumps
from backend.data_layer.corporate_actions import parse_subject
from backend.data_layer.ingest import demerger_adjustments, resume_start


def test_abbreviated_nse_split_subject_is_parsed() -> None:
    # Real NSE subject for JSW Steel's 10-for-1 split, ex-date 4-Jan-2017.
    (act,) = parse_subject("Fv Splt Frm Rs 10 To Re 1")
    assert act.action_type == "split"
    assert act.ratio_num / act.ratio_den == pytest.approx(10.0)  # type: ignore[operator]


def _tata_motors_raw() -> pd.DataFrame:
    # Raw NSE prices around the Tata Motors demerger (ex-date 14-Oct-2025).
    idx = pd.to_datetime(["2025-10-10", "2025-10-13", "2025-10-14", "2025-10-15"])
    return pd.DataFrame(
        {
            "open": [684.8, 679.0, 400.0, 403.0],
            "high": [690.0, 680.0, 405.0, 404.0],
            "low": [675.0, 655.0, 390.0, 388.0],
            "close": [678.95, 660.75, 395.45, 390.85],
            "volume": [1e6, 1e6, 1e6, 1e6],
        },
        index=idx,
    )


def _demerger_action(ex_date: str = "2025-10-14") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ex_date": [pd.Timestamp(ex_date)],
            "action_type": ["unhandled"],
            "ratio_num": [None],
            "ratio_den": [None],
            "dividend_amount": [None],
            "description": ["Demerger"],
        }
    )


def test_demerger_factor_comes_from_ex_date_open_over_previous_close() -> None:
    raw = _tata_motors_raw()
    adj_rows = demerger_adjustments(raw, _demerger_action())
    assert len(adj_rows) == 1
    factor = 1 / adj_rows["ratio_num"].iloc[0]
    assert factor == pytest.approx(400.0 / 660.75)

    # Without the adjustment the ex-date looks like a -40% crash; with it, an ordinary day.
    assert len(detect_unexplained_jumps(raw["close"], _demerger_action())) == 1
    adjusted = adjust_prices(raw, adj_rows)
    ex_day_return = adjusted["close"].pct_change().loc["2025-10-14"]
    assert ex_day_return == pytest.approx(395.45 / 400.0 - 1)  # just the intraday move
    assert len(detect_unexplained_jumps(raw["close"], adj_rows)) == 0


def test_demerger_adjustment_ignores_other_unhandled_actions_and_bad_factors() -> None:
    raw = _tata_motors_raw()
    rights = _demerger_action().assign(description="Rights 1:15 @ Premium Rs 1247")
    assert demerger_adjustments(raw, rights).empty
    # A "demerger" where the price went UP overnight cannot be a value spin-off: not applied.
    up = raw.copy()
    up.loc["2025-10-14", "open"] = 700.0
    assert demerger_adjustments(up, _demerger_action()).empty
    # Ex-date outside the price history.
    assert demerger_adjustments(raw, _demerger_action("2030-01-01")).empty


def test_resume_start_makes_ingestion_incremental() -> None:
    start = dt.date(2016, 11, 12)
    full = pd.bdate_range("2016-11-14", "2026-11-10")
    # Nothing stored -> fetch everything.
    assert resume_start(pd.DatetimeIndex([]), start) == start
    # Full history stored -> refetch only the last week (late corrections) and new days.
    assert resume_start(full, start) == dt.date(2026, 11, 3)
    # Only recent history stored (e.g. first run was short) -> fetch the full range.
    assert resume_start(full[-100:], start) == start
