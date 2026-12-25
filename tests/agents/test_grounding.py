from __future__ import annotations

import pytest

from backend.agents.grounding import check_grounding, collect_allowed

RESULTS = {
    "primary_test": {"mean": 0.000412, "t_stat": 2.8731, "p_value": 0.0041, "n": 1890},
    "ann_mean_return": 0.103824,
    "sharpe_ratio": 0.9154,
    "sample": {"start": "2019-03-29", "end": "2026-11-11", "n_rebalances": 90},
    "cost_stress": {"2x": {"mean": -0.00011}},
    "multiple_testing": {"adjusted_p": 0.0123, "hypotheses_in_ledger_including_this": 17},
    "thresholds": {"alpha": 0.05, "confidence_level": 0.95},
    "spec": {"n_quantiles": 5, "rebalance_every": 21},
}


@pytest.mark.parametrize(
    "text",
    [
        "The t-statistic was 2.87 with a p-value of 0.0041 over 1890 days.",
        "The t-statistic was 2.9.",  # coarser rounding of the same value
        "Annualised return was 10.38% and the Sharpe ratio 0.92.",
        "About 10% a year.",  # honest integer rounding of a percentage
        "The mean daily return of 0.0412% is small.",  # fraction shown as a percentage
        "At 2x costs the mean turns negative, a loss of 0.011% a day.",  # sign dropped in prose
        "Tested from 2019-03-29 to 2026-11-11 using 5 groups rebalanced every 21 sessions.",
        "The adjusted p-value of 0.0123 is below the 0.05 threshold (95% confidence).",
        "This was hypothesis number 17 in the ledger.",
        "1,890 daily observations were used.",  # thousands separator
        "No numbers at all, just a verdict: rejected.",
        "1. First point\n2. Second point\nThe t-stat is 2.87.",  # list numbering is not a statistic
        "Rule R2_significance passed; fold_3 was positive.",  # identifiers are not statistics
    ],
)
def test_grounded_text_passes(text: str) -> None:
    report = check_grounding(text, RESULTS)
    assert report.ok, report.errors()


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("The t-statistic was 3.45.", "3.45"),  # invented
        ("The p-value was 0.001.", "0.001"),  # more extreme than the real 0.0041
        ("The Sharpe ratio of 1.5 is excellent.", "1.5"),
        ("Returns were 25% a year.", "25%"),
        ("Tested from 2015-01-01.", "2015-01-01"),  # date not in results
        ("It worked in 8 of 10 years.", "8"),  # plausible-sounding but absent
        ("The t-statistic was 2.88.", "2.88"),  # wrong rounding of 2.8731
        ("The stock rose 3 times.", "3"),  # an integer must match exactly, not 'round to it'
    ],
)
def test_invented_numbers_are_caught(text: str, bad: str) -> None:
    report = check_grounding(text, RESULTS)
    assert not report.ok
    assert bad in report.ungrounded


@pytest.mark.parametrize(
    "text",
    [
        "Given this, you should buy the top quintile.",
        "We recommend selling these names.",
        "This makes TCS a strong buy.",
        "It is a good time to buy.",
        "Investors could hold the stock for longer.",
    ],
)
def test_investment_advice_is_blocked(text: str) -> None:
    report = check_grounding(text, RESULTS)
    assert not report.ok
    assert report.advice_phrases


def test_neutral_language_about_trading_is_allowed() -> None:
    text = "The portfolio buys the top group and sells the bottom group each month."
    assert check_grounding(text, RESULTS).ok


def test_collect_allowed_reads_numbers_from_keys_and_strings() -> None:
    numbers, dates = collect_allowed(RESULTS)
    assert 2.0 in numbers  # from the key "2x"
    assert "2019-03-29" in dates
    assert True not in [n for n in numbers if isinstance(n, bool)]
