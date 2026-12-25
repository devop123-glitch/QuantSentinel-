"""Generator for the bug corpus: clean strategies + variants with exactly one injected bug.

    data/benchmarks/strategies/<base>__clean.py
    data/benchmarks/strategies/<base>__<bug>.py
    data/benchmarks/strategies/labels.json

Every strategy has the same skeleton — `generate_signals` (what the harness runs) and the
author's own `backtest` (lagged positions, transaction costs) — so each bug is injected by one
small, exact text edit and nothing else changes. The label file records the bug, its finding
type and the line it was injected on.

Bug types
  negative_shift      future rows via shift(-n)                    lookahead     (static+dynamic)
  centered_rolling    rolling(center=True)                         lookahead     (static+dynamic)
  full_sample_stat    whole-history mean/std applied to every date lookahead     (dynamic only)
  backward_fill       bfill() of the price panel                   lookahead     (static)
  same_bar_execution  own backtest trades on the bar it signals    lookahead     (static)
  fit_before_split    scaler/model fitted on all data              data_leakage  (static+dynamic)
  current_universe    hard-coded list of today's tickers           survivorship  (static)
  parameter_grid      120-combination parameter grid               overfitting   (static+dynamic)
  missing_costs       own backtest without costs                   missing_costs (static)
  unadjusted_prices   loader using the raw "Close" column          unadjusted_prices (static)

`full_sample_stat` has no static rule on purpose: it shows what only the canaries can catch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from backend.core.config import get_settings

CORPUS_DIR = get_settings().data_dir / "benchmarks" / "strategies"

BUG_FINDING_TYPE = {
    "negative_shift": "lookahead",
    "centered_rolling": "lookahead",
    "full_sample_stat": "lookahead",
    "backward_fill": "lookahead",
    "same_bar_execution": "lookahead",
    "fit_before_split": "data_leakage",
    "current_universe": "survivorship",
    "parameter_grid": "overfitting",
    "missing_costs": "missing_costs",
    "unadjusted_prices": "unadjusted_prices",
}

HEADER = '''"""{doc}"""

import numpy as np
import pandas as pd
{extra_imports}
COST_PER_UNIT_TURNOVER = 0.0015


def generate_signals(prices: pd.DataFrame, {signature}) -> pd.DataFrame:
    returns = prices.pct_change()
{body}
    ranks = score.rank(axis=1, pct=True)
    weights = (ranks >= top).astype(float)
    return weights


def backtest(prices: pd.DataFrame) -> pd.Series:
    """The author's own backtest: positions lagged one bar, costs charged on turnover."""
    weights = generate_signals(prices)
    weights = weights.div(weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    position = weights.shift(1)
    returns = prices.pct_change()
    turnover = position.diff().abs().sum(axis=1)
    cost = turnover * COST_PER_UNIT_TURNOVER
    pnl = (position * returns).sum(axis=1) - cost
    return pnl
'''

TICKERS = '["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "ITC", "SBIN", "LT"]'

LOADER = '''

def load_prices(path: str) -> pd.DataFrame:
    """Load prices from a CSV export (Date, Symbol, Close, Adj Close columns)."""
    raw = pd.read_csv(path, parse_dates=["Date"])
    return raw.set_index(["Date", "Symbol"])["Close"].unstack()
'''


@dataclass
class Base:
    name: str
    doc: str
    signature: str
    body: str
    #: bug name -> (old text, new text); only the bugs applicable to this strategy.
    edits: dict[str, tuple[str, str]] = field(default_factory=dict)
    grid: str = ""
    extra_imports: str = ""
    generic: tuple[str, ...] = ()

    def clean(self) -> str:
        return HEADER.format(
            doc=self.doc, signature=self.signature, body=self.body, extra_imports=self.extra_imports
        )


RIDGE_BODY = """\
    x_short = prices / prices.shift(5) - 1
    x_long = prices.shift(21) / prices.shift(126) - 1
    realised = returns.rolling(horizon).sum()
    frame = pd.DataFrame({
        "x_short": x_short.shift(horizon).stack(),
        "x_long": x_long.shift(horizon).stack(),
        "y": realised.stack(),
    }).dropna()
    split_date = prices.index[min(train_days, len(prices) - 1)]
    train = frame[frame.index.get_level_values(0) < split_date]
    model = Ridge(alpha=1.0)
    model.fit(train[["x_short", "x_long"]], train["y"])
    live = pd.DataFrame({"x_short": x_short.stack(), "x_long": x_long.stack()}).dropna()
    live["score"] = model.predict(live[["x_short", "x_long"]])
    score = live["score"].unstack().reindex(index=prices.index, columns=prices.columns)
    score[prices.index < split_date] = np.nan  # no positions while the model is trained"""

BASES: list[Base] = [
    Base(
        "momentum_12_1",
        "Cross-sectional 12-1 momentum: hold the top fifth of past winners.",
        "lookback: int = 252, skip: int = 21, top: float = 0.8",
        "    score = prices.shift(skip) / prices.shift(lookback) - 1",
        {"negative_shift": ("prices.shift(skip) /", "prices.shift(-skip) /")},
        grid='PARAM_GRID = {"lookback": [63, 84, 105, 126, 147, 168, 189, 210, 231, 252], '
        '"skip": [0, 5, 10, 21], "top": [0.7, 0.8, 0.9]}',
        generic=(
            "full_sample_stat",
            "same_bar_execution",
            "missing_costs",
            "current_universe",
            "parameter_grid",
            "unadjusted_prices",
        ),
    ),
    Base(
        "short_term_reversal",
        "Short-term reversal: buy the biggest losers of the last week.",
        "lookback: int = 5, top: float = 0.8",
        "    score = -(prices / prices.shift(lookback) - 1)",
        {
            "negative_shift": (
                "-(prices / prices.shift(lookback) - 1)",
                "-(prices.shift(-1) / prices.shift(lookback) - 1)",
            )
        },
        generic=("full_sample_stat", "same_bar_execution", "missing_costs", "backward_fill"),
    ),
    Base(
        "low_volatility",
        "Low-volatility: hold the calmest fifth of the universe.",
        "window: int = 63, top: float = 0.8",
        "    vol = returns.rolling(window).std()\n    score = -vol",
        {
            "negative_shift": (
                "returns.rolling(window).std()",
                "returns.shift(-5).rolling(window).std()",
            ),
            "centered_rolling": ("returns.rolling(window)", "returns.rolling(window, center=True)"),
            "fit_before_split": (
                "    score = -vol",
                "    score = -vol\n    score = pd.DataFrame(StandardScaler().fit_transform("
                "score.fillna(0.0)), index=score.index, columns=score.columns)",
            ),
        },
        grid='PARAM_GRID = {"window": [21, 42, 63, 84, 105, 126, 147, 168, 189, 210, 231, 252], '
        '"top": [0.5, 0.6, 0.7, 0.8, 0.9]}',
        generic=("current_universe", "parameter_grid", "unadjusted_prices"),
    ),
    Base(
        "ma_trend",
        "Trend following: rank stocks by fast/slow moving-average ratio.",
        "fast_n: int = 20, slow_n: int = 100, top: float = 0.8",
        "    fast = prices.rolling(fast_n).mean()\n    slow = prices.rolling(slow_n).mean()\n"
        "    score = fast / slow - 1",
        {
            "negative_shift": (
                "fast = prices.rolling(fast_n).mean()",
                "fast = prices.shift(-3).rolling(fast_n).mean()",
            ),
            "centered_rolling": ("prices.rolling(fast_n)", "prices.rolling(fast_n, center=True)"),
        },
        grid='PARAM_GRID = {"fast_n": [5, 10, 15, 20, 30, 40], '
        '"slow_n": [50, 75, 100, 150, 200], "top": [0.6, 0.7, 0.8, 0.9]}',
        generic=(
            "full_sample_stat",
            "same_bar_execution",
            "missing_costs",
            "parameter_grid",
            "backward_fill",
        ),
    ),
    Base(
        "breakout_52w",
        "52-week-high breakout: hold stocks closest to their yearly high.",
        "window: int = 252, top: float = 0.8",
        "    high = prices.rolling(window).max()\n    score = prices / high",
        {
            "negative_shift": ("score = prices / high", "score = prices.shift(-1) / high"),
            "centered_rolling": ("prices.rolling(window)", "prices.rolling(window, center=True)"),
        },
        generic=("same_bar_execution", "current_universe", "unadjusted_prices"),
    ),
    Base(
        "zscore_reversion",
        "Mean reversion: buy stocks furthest below their rolling mean.",
        "window: int = 20, top: float = 0.8",
        "    mean = prices.rolling(window).mean()\n    std = prices.rolling(window).std()\n"
        "    score = -(prices - mean) / std",
        {
            "negative_shift": (
                "score = -(prices - mean) / std",
                "score = -(prices.shift(-1) - mean) / std",
            ),
            "centered_rolling": (
                "mean = prices.rolling(window)",
                "mean = prices.rolling(window, center=True)",
            ),
            "fit_before_split": (
                "    score = -(prices - mean) / std",
                "    score = -(prices - mean) / std\n    score = pd.DataFrame(StandardScaler()"
                ".fit_transform(score.fillna(0.0)), index=score.index, columns=score.columns)",
            ),
        },
        generic=("missing_costs", "backward_fill"),
    ),
    Base(
        "vol_scaled_momentum",
        "Risk-adjusted momentum: past return divided by volatility.",
        "lookback: int = 126, skip: int = 21, top: float = 0.8",
        "    mom = prices.shift(skip) / prices.shift(lookback) - 1\n"
        "    vol = returns.rolling(63).std()\n    score = mom / vol",
        {
            "negative_shift": ("mom = prices.shift(skip) /", "mom = prices.shift(-skip) /"),
            "centered_rolling": ("returns.rolling(63)", "returns.rolling(63, center=True)"),
        },
        grid='PARAM_GRID = {"lookback": [42, 63, 84, 105, 126, 147, 168, 189, 210, 252], '
        '"skip": [0, 5, 10, 21], "top": [0.7, 0.8, 0.9]}',
        generic=("full_sample_stat", "same_bar_execution", "parameter_grid", "current_universe"),
    ),
    Base(
        "ridge_forecast",
        "Ridge regression on past returns, trained on an initial window.",
        "train_days: int = 500, horizon: int = 5, top: float = 0.8",
        RIDGE_BODY,
        {
            "fit_before_split": (
                'model.fit(train[["x_short", "x_long"]], train["y"])',
                'model.fit(frame[["x_short", "x_long"]], frame["y"])',
            )
        },
        extra_imports="from sklearn.linear_model import Ridge\n",
        generic=("missing_costs", "unadjusted_prices"),
    ),
    Base(
        "dual_momentum",
        "Dual momentum: relative winners that also have positive returns.",
        "lookback: int = 189, skip: int = 21, top: float = 0.8",
        "    rel = prices.shift(skip) / prices.shift(lookback) - 1\n    score = rel.where(rel > 0)",
        {"negative_shift": ("rel = prices.shift(skip) /", "rel = prices.shift(-skip) /")},
        grid='PARAM_GRID = {"lookback": [63, 84, 105, 126, 147, 168, 189, 210, 231, 252], '
        '"skip": [0, 5, 10, 21], "top": [0.7, 0.8, 0.9]}',
        generic=("full_sample_stat", "same_bar_execution", "parameter_grid", "current_universe"),
    ),
    Base(
        "donchian",
        "Donchian channel position: where price sits in its recent range.",
        "window: int = 55, top: float = 0.8",
        "    upper = prices.rolling(window).max().shift(1)\n"
        "    lower = prices.rolling(window).min().shift(1)\n"
        "    score = (prices - lower) / (upper - lower)",
        {
            "negative_shift": (
                "prices.rolling(window).max().shift(1)",
                "prices.rolling(window).max().shift(-1)",
            ),
            "centered_rolling": (
                "upper = prices.rolling(window)",
                "upper = prices.rolling(window, center=True)",
            ),
        },
        generic=("full_sample_stat", "backward_fill"),
    ),
]

FIRST_BODY_LINE = "    returns = prices.pct_change()\n"
RANK_LINE = "    ranks = score.rank(axis=1, pct=True)\n"


def _generic_edit(bug: str, base: Base, source: str) -> str:
    if bug == "full_sample_stat":
        return source.replace(
            RANK_LINE,
            "    score = (score - score.mean()) / score.std()  # standardise each stock\n"
            + RANK_LINE,
            1,
        )
    if bug == "backward_fill":
        return source.replace(FIRST_BODY_LINE, "    prices = prices.bfill()\n" + FIRST_BODY_LINE, 1)
    if bug == "same_bar_execution":
        return source.replace("    position = weights.shift(1)\n", "    position = weights\n", 1)
    if bug == "missing_costs":
        out = source.replace("COST_PER_UNIT_TURNOVER = 0.0015\n\n\n", "\n", 1)
        out = out.replace("    turnover = position.diff().abs().sum(axis=1)\n", "", 1)
        out = out.replace("    cost = turnover * COST_PER_UNIT_TURNOVER\n", "", 1)
        out = out.replace(
            "    pnl = (position * returns).sum(axis=1) - cost\n",
            "    pnl = (position * returns).sum(axis=1)\n",
            1,
        )
        return out.replace(
            "positions lagged one bar, costs charged on turnover", "positions lagged one bar"
        )
    if bug == "current_universe":
        return source.replace(
            FIRST_BODY_LINE,
            f"    universe = {TICKERS}\n"
            "    prices = prices[[c for c in prices.columns if c in universe] "
            "or list(prices.columns)]\n" + FIRST_BODY_LINE,
            1,
        )
    if bug == "parameter_grid":
        return source.replace(
            "COST_PER_UNIT_TURNOVER = 0.0015\n",
            f"COST_PER_UNIT_TURNOVER = 0.0015\n{base.grid}\n",
            1,
        )
    if bug == "unadjusted_prices":
        return source + LOADER
    raise ValueError(bug)


def _first_changed_line(clean: str, buggy: str) -> int:
    a, b = clean.splitlines(), buggy.splitlines()
    for i, (x, y) in enumerate(zip(a, b, strict=False), 1):
        if x != y:
            return i
    return min(len(a), len(b)) + 1


def build_corpus() -> dict[str, tuple[str, dict[str, object]]]:
    """Return {filename: (source, label)} for every clean and buggy strategy."""
    files: dict[str, tuple[str, dict[str, object]]] = {}
    for base in BASES:
        clean = base.clean()
        files[f"{base.name}__clean.py"] = (
            clean,
            {
                "base": base.name,
                "clean": True,
                "bug_type": None,
                "finding_type": None,
                "line": None,
            },
        )
        for bug in [*base.edits, *base.generic]:
            if bug in base.edits:
                old, new = base.edits[bug]
                if old not in clean:
                    raise ValueError(f"{base.name}: anchor for {bug} not found")
                buggy = clean.replace(old, new, 1)
                if bug == "fit_before_split" and "StandardScaler" in new:
                    buggy = buggy.replace(
                        "import pandas as pd\n",
                        "import pandas as pd\nfrom sklearn.preprocessing import StandardScaler\n",
                        1,
                    )
            else:
                buggy = _generic_edit(bug, base, clean)
            if buggy == clean:
                raise ValueError(f"{base.name}: injecting {bug} changed nothing")
            compile(buggy, f"{base.name}__{bug}.py", "exec")  # must still be valid Python
            files[f"{base.name}__{bug}.py"] = (
                buggy,
                {
                    "base": base.name,
                    "clean": False,
                    "bug_type": bug,
                    "finding_type": BUG_FINDING_TYPE[bug],
                    "line": _first_changed_line(clean, buggy),
                },
            )
    return files


def write_corpus(directory: Path = CORPUS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.py"):
        old.unlink()
    files = build_corpus()
    for name, (source, _) in files.items():
        (directory / name).write_text(source, encoding="utf-8")
    labels = {name: label for name, (_, label) in sorted(files.items())}
    (directory / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    return directory


def load_corpus(directory: Path = CORPUS_DIR) -> dict[str, tuple[str, dict[str, object]]]:
    if not (directory / "labels.json").exists():
        write_corpus(directory)
    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    return {
        name: ((directory / name).read_text(encoding="utf-8"), label)
        for name, label in labels.items()
    }
