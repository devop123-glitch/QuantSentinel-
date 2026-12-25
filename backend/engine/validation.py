"""Robustness checks: out-of-sample, walk-forward, regime splits and cost stress.

The signals in the whitelist have no fitted parameters, so "walk-forward" here means: the
in-sample period is where a claim might have been discovered, the out-of-sample period is
data the claim has not seen, and each sequential fold is evaluated separately. A real effect
should show the claimed sign in most folds, not just in one lucky stretch.

Regime labels are point-in-time: the label for day t uses data up to the close of t-1
(an expanding median for India VIX, a 200-day moving average for NIFTY). Using the full-sample
median would leak future information into the split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.engine.backtest import BacktestResult
from backend.engine.stats_tests import MeanTestResult, newey_west_ttest


@dataclass(frozen=True)
class SplitResult:
    name: str
    start: str
    end: str
    test: MeanTestResult | None  # None when too few observations

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "start": self.start,
            "end": self.end,
            **(self.test.as_dict() if self.test else {"n": 0}),
        }


def _test_or_none(x: pd.Series, min_obs: int) -> MeanTestResult | None:
    x = x.dropna()
    return newey_west_ttest(x) if len(x) >= min_obs else None


def in_out_sample(
    returns: pd.Series, oos_fraction: float = 0.3, min_obs: int = 60
) -> tuple[SplitResult, SplitResult]:
    """Chronological split: first (1 - oos_fraction) in-sample, the rest out-of-sample."""
    if not 0 < oos_fraction < 1:
        raise ValueError("oos_fraction must be in (0, 1)")
    r = returns.dropna()
    cut = int(len(r) * (1 - oos_fraction))
    ins, oos = r.iloc[:cut], r.iloc[cut:]

    def mk(name: str, part: pd.Series) -> SplitResult:
        if part.empty:
            return SplitResult(name, "", "", None)
        return SplitResult(
            name,
            str(part.index[0].date()),
            str(part.index[-1].date()),
            _test_or_none(part, min_obs),
        )

    return mk("in_sample", ins), mk("out_of_sample", oos)


def walk_forward(returns: pd.Series, n_folds: int = 5, min_obs: int = 60) -> list[SplitResult]:
    """Equal-length sequential folds, each evaluated on its own."""
    r = returns.dropna()
    edges = np.linspace(0, len(r), n_folds + 1).astype(int)
    folds = []
    for k in range(n_folds):
        part = r.iloc[edges[k] : edges[k + 1]]
        if part.empty:
            continue
        folds.append(
            SplitResult(
                f"fold_{k + 1}",
                str(part.index[0].date()),
                str(part.index[-1].date()),
                _test_or_none(part, min_obs),
            )
        )
    return folds


def vix_regime(vix: pd.Series, min_history: int = 120) -> pd.Series:
    """'high_vix' / 'low_vix' per day, known at the previous close (expanding median)."""
    v = vix.sort_index()
    median_so_far = v.expanding(min_periods=min_history).median()
    label = pd.Series(np.where(v > median_so_far, "high_vix", "low_vix"), index=v.index)
    label[median_so_far.isna()] = None
    return label.shift(1).rename("vix_regime")


def trend_regime(market: pd.Series, window: int = 200) -> pd.Series:
    """'bull' if the index closed above its moving average the previous day, else 'bear'."""
    m = market.sort_index()
    ma = m.rolling(window, min_periods=window).mean()
    label = pd.Series(np.where(m > ma, "bull", "bear"), index=m.index)
    label[ma.isna()] = None
    return label.shift(1).rename("trend_regime")


def regime_split(
    returns: pd.Series, regime: pd.Series, min_obs: int = 60
) -> dict[str, MeanTestResult | None]:
    lab = regime.reindex(returns.index)
    out: dict[str, MeanTestResult | None] = {}
    for name in sorted(x for x in lab.dropna().unique()):
        out[str(name)] = _test_or_none(returns[lab == name], min_obs)
    return out


def cost_stress(
    result: BacktestResult, multiples: tuple[float, ...] = (1.0, 2.0, 3.0)
) -> dict[str, MeanTestResult]:
    """Net-return tests at several cost multiples. Gross returns are unchanged; only the
    cost drag scales, so this isolates sensitivity to trading frictions."""
    return {f"{k:g}x": newey_west_ttest(result.tested_returns(k)) for k in multiples}
