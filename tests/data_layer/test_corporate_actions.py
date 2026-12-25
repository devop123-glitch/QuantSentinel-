from __future__ import annotations

import pandas as pd
import pytest

from backend.data_layer.corporate_actions import parse_subject
from backend.data_layer.sources.nse_source import parse_nse_actions


@pytest.mark.parametrize(
    ("subject", "num", "den", "kind"),
    [
        ("Bonus 1:1", 2, 1, "bonus"),
        ("Bonus 3:1", 4, 1, "bonus"),
        ("Bonus 1:2", 3, 2, "bonus"),
        (
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
            10,
            2,
            "split",
        ),
        (
            "Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share",
            2,
            1,
            "split",
        ),
        (
            "Consolidation Of Shares From Rs 1/- Per Share To Rs 10/- Per Share",
            1,
            10,
            "consolidation",
        ),
    ],
)
def test_share_actions(subject: str, num: float, den: float, kind: str) -> None:
    (act,) = parse_subject(subject)
    assert act.action_type == kind
    assert act.ratio_num / act.ratio_den == pytest.approx(num / den)  # type: ignore[operator]


@pytest.mark.parametrize(
    ("subject", "amount"),
    [
        ("Dividend - Rs 14.50 Per Share", 14.5),
        ("Interim Dividend - Rs. - 9.00 Per Share", 9.0),
        ("Dividend - Re 1 Per Share", 1.0),
        ("Final Dividend - Rs 19 Per Share And Special Dividend - Rs 31 Per Share", 50.0),
    ],
)
def test_dividends_including_combined(subject: str, amount: float) -> None:
    (act,) = parse_subject(subject)
    assert act.action_type == "dividend"
    assert act.dividend_amount == pytest.approx(amount)


def test_non_price_events_are_ignored_and_rights_flagged() -> None:
    assert parse_subject("Annual General Meeting") == []
    assert parse_subject("Interest Payment") == []
    (act,) = parse_subject("Rights 1:5 @ Premium Rs 100/-")
    assert act.action_type == "unhandled"


def test_parse_nse_rows_keeps_only_eq_series() -> None:
    raw = pd.DataFrame(
        {
            "symbol": ["ALLCARGO", "83GS2040", "TCS"],
            "series": ["EQ", "GS", "EQ"],
            "exDate": ["02-Jan-2024", "01-Jan-2024", "31-May-2018"],
            "subject": ["Bonus 3:1", "Interest Payment", "Bonus 1:1"],
        }
    )
    out = parse_nse_actions(raw)
    assert list(out["symbol"]) == ["ALLCARGO", "TCS"]
    assert out.loc[out.symbol == "TCS", "ex_date"].iloc[0] == pd.Timestamp("2018-05-31")
