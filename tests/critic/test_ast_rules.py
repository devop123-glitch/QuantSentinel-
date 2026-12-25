from __future__ import annotations

import textwrap

import pytest

from backend.critic.ast_rules import analyze_source, extract_param_grid
from tests.critic.strategies import CLEAN_MOMENTUM, GRID_MOMENTUM, OWN_BACKTEST_NO_COSTS


def rules(code: str) -> set[str]:
    return {f.rule for f in analyze_source(textwrap.dedent(code))}


def finding(code: str, rule: str):
    return next(f for f in analyze_source(textwrap.dedent(code)) if f.rule == rule)


def test_clean_strategy_has_no_findings() -> None:
    assert analyze_source(CLEAN_MOMENTUM) == []


# ---------------------------------------------------------------- lookahead rules


@pytest.mark.parametrize(
    "call", ["x.shift(-1)", "x.shift(periods=-5)", "x.pct_change().shift(-21)"]
)
def test_negative_shift(call: str) -> None:
    f = finding(f"y = {call}", "negative_shift")
    assert f.finding_type == "lookahead"
    assert f.severity == "critical"
    assert f.line_no == 1


@pytest.mark.parametrize("call", ["x.shift(1)", "x.shift()", "x.shift(n)", "x.shift(periods=3)"])
def test_positive_or_unknown_shift_is_not_flagged(call: str) -> None:
    assert "negative_shift" not in rules(f"y = {call}")


@pytest.mark.parametrize(
    "call", ["x.shift(-skip)", "x.shift(periods=-horizon)", "x.shift(-(n + 1))"]
)
def test_negated_variable_shift_is_flagged(call: str) -> None:
    # Found by the bug corpus: `prices.shift(-skip)` slipped past the literal-only check.
    assert finding(f"y = {call}", "negative_shift").severity == "critical"


def test_docstring_mentioning_adjusted_prices_does_not_hide_raw_close() -> None:
    # Found by the bug corpus: the words "Adj Close" in a docstring silenced the rule.
    code = '''
    def load_prices(path):
        """Load a CSV with Date, Symbol, Close and Adj Close columns."""
        raw = pd.read_csv(path)
        return raw.set_index(["Date", "Symbol"])["Close"].unstack()
    '''
    assert "unadjusted_prices" in rules(code)
    assert "unadjusted_prices" not in rules(code.replace('["Close"]', '["Adj Close"]'))


def test_fit_on_unsplit_data_after_a_split_exists() -> None:
    code = """
    train = frame[frame.index < split_date]
    model = Ridge()
    model.fit(frame[["x"]], frame["y"])
    """
    f = finding(code, "fit_before_split")
    assert "unsplit data 'frame'" in f.message
    fixed = code.replace(
        'model.fit(frame[["x"]], frame["y"])', 'model.fit(train[["x"]], train["y"])'
    )
    assert "fit_before_split" not in rules(fixed)


def test_centered_rolling() -> None:
    assert "centered_rolling" in rules("y = x.rolling(21, center=True).mean()")
    assert "centered_rolling" not in rules("y = x.rolling(21).mean()")
    assert "centered_rolling" not in rules("y = x.rolling(21, center=False).mean()")


@pytest.mark.parametrize(
    "call",
    [
        "x.bfill()",
        "x.fillna(method='bfill')",
        "x.fillna(method='backfill')",
        "x.reindex(idx, method='bfill')",
        "x.interpolate(limit_direction='both')",
    ],
)
def test_backward_fill(call: str) -> None:
    assert "backward_fill" in rules(f"y = {call}")


def test_forward_fill_is_fine() -> None:
    assert rules("y = x.ffill()\nz = x.fillna(method='ffill')\nw = x.fillna(0)") == set()


def test_same_bar_execution_detected_and_lag_clears_it() -> None:
    bad = """
    returns = prices.pct_change()
    signal = (prices > prices.rolling(50).mean()).astype(float)
    pnl = (signal * returns).sum(axis=1)
    """
    assert "same_bar_execution" in rules(bad)
    lagged = bad.replace("signal * returns", "signal.shift(1) * returns")
    assert "same_bar_execution" not in rules(lagged)
    # The lag may also be applied where the signal is defined.
    lagged_at_definition = bad.replace(".astype(float)", ".astype(float).shift(1)")
    assert "same_bar_execution" not in rules(lagged_at_definition)
    # Forward returns paired with an unlagged signal are the correct convention.
    forward = """
    fwd_returns = prices.pct_change().shift(-1)
    signal = (prices > prices.rolling(50).mean()).astype(float)
    pnl = (signal * fwd_returns).sum(axis=1)
    """
    assert "same_bar_execution" not in rules(forward)


# ---------------------------------------------------------------- leakage / survivorship


def test_fit_on_full_data_before_split() -> None:
    code = """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test = X_scaled[:800], X_scaled[800:]
    """
    f = finding(code, "fit_before_split")
    assert f.finding_type == "data_leakage"
    assert f.line_no == 3
    assert "line 4" in f.message


def test_fit_on_training_data_is_fine() -> None:
    code = """
    X_train, X_test = X[:800], X[800:]
    scaler = StandardScaler().fit(X_train)
    model.fit(X_train, y_train)
    """
    assert "fit_before_split" not in rules(code)


def test_fit_with_no_split_at_all() -> None:
    f = finding("model = Ridge()\nmodel.fit(X, y)\npred = model.predict(X)", "fit_before_split")
    assert "no train/test split" in f.message


def test_current_universe_from_list_or_download() -> None:
    hard_coded = 'tickers = ["TCS", "INFY", "RELIANCE", "HDFCBANK", "ITC", "SBIN"]'
    f = finding(hard_coded, "current_universe")
    assert f.finding_type == "survivorship"
    assert f.evidence["n_tickers"] == 6
    assert "current_universe" in rules("u = capital_market.nifty50_equity_list()")
    assert "current_universe" in rules('u = pd.read_csv("ind_nifty50list.csv")')
    # A short list, or a list not used as a universe, is not flagged.
    assert "current_universe" not in rules('pair = ["TCS", "INFY"]')
    assert "current_universe" not in rules('labels = ["LOW", "MID", "HIGH", "TOP", "BOTTOM"]')


# ---------------------------------------------------------------- overfitting / hygiene


def test_parameter_grid_counts_combinations() -> None:
    f = finding(GRID_MOMENTUM, "parameter_grid")
    assert f.evidence["n_combinations"] == 15
    assert f.severity == "info"  # 15 <= 20: recorded, not penalised
    big = """
    for fast in range(5, 55, 5):
        for slow in [50, 100, 150, 200]:
            for stop in (0.01, 0.02, 0.03):
                run(fast, slow, stop)
    """
    f = finding(big, "parameter_grid")
    assert f.evidence["n_combinations"] == 10 * 4 * 3
    assert f.severity == "medium"
    prod = "import itertools\ncombos = itertools.product(range(10), [1, 2, 3], [True, False])"
    assert finding(prod, "parameter_grid").evidence["n_combinations"] == 60
    gs = 'search = GridSearchCV(model, param_grid={"alpha": [0.1, 1, 10], "l1": [0.2, 0.5]})'
    assert finding(gs, "parameter_grid").evidence["n_combinations"] == 6


def test_unadjusted_prices() -> None:
    assert "unadjusted_prices" in rules(
        'df = yf.download("TCS.NS", auto_adjust=False)\nc = df["Close"]'
    )
    assert "unadjusted_prices" in rules('df = pd.read_csv("prices.csv")\nc = df["Close"]')
    assert "unadjusted_prices" not in rules('df = pd.read_csv("p.csv")\nc = df["Adj Close"]')
    assert "unadjusted_prices" not in rules("c = prices.pct_change()")  # harness data: adjusted


def test_missing_costs_only_when_code_computes_its_own_pnl() -> None:
    assert "missing_costs" in rules(OWN_BACKTEST_NO_COSTS)
    with_costs = OWN_BACKTEST_NO_COSTS.replace(
        "return pnl.mean() / pnl.std()",
        "cost = signal.diff().abs().sum(axis=1) * 0.001\n    pnl = pnl - cost\n"
        "    return pnl.mean() / pnl.std()",
    )
    assert "missing_costs" not in rules(with_costs)
    assert "missing_costs" not in rules(CLEAN_MOMENTUM)  # signals only: the harness adds costs


def test_findings_are_sorted_by_severity_and_have_line_numbers() -> None:
    code = """
    tickers = ["TCS", "INFY", "RELIANCE", "HDFCBANK", "ITC"]
    a = x.bfill()
    b = x.shift(-1)
    """
    out = analyze_source(textwrap.dedent(code))
    assert [f.severity for f in out] == ["critical", "high", "high"]
    assert out[0].line_no == 4
    assert all(f.line_no for f in out)


def test_syntax_error_is_raised() -> None:
    with pytest.raises(SyntaxError):
        analyze_source("def broken(:")


def test_param_grid_is_read_without_executing_code() -> None:
    assert extract_param_grid(GRID_MOMENTUM) == {
        "lookback": [42, 63, 126, 189, 252],
        "top": [0.7, 0.8, 0.9],
    }
    assert extract_param_grid(CLEAN_MOMENTUM) is None
    # A grid built by calling code is not evaluated (literal_eval refuses it).
    assert extract_param_grid("PARAM_GRID = {'n': list(range(5))}") is None
    assert extract_param_grid("PARAM_GRID = __import__('os').system('echo hi')") is None
