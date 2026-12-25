"""Significance tests for strategy returns.

Why Newey–West: daily returns of a portfolio that is held for a month are autocorrelated
(the same positions persist), and volatility clusters. The plain t-test's standard error
assumes i.i.d. observations and is too small, so it rejects too often. The Newey–West HAC
estimator adds weighted autocovariances (Bartlett kernel), giving valid inference under
autocorrelation and heteroskedasticity.

Why a *stationary* block bootstrap (Politis & Romano 1994): resampling single days destroys
the serial dependence; resampling blocks keeps it. Random (geometric) block lengths make the
resampled series stationary, unlike fixed-length blocks.

Test sidedness: p-values are two-sided. The verdict rules additionally require the effect to
have the claimed sign, so the effective test is one-sided at alpha/2 — deliberately
conservative.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


@dataclass(frozen=True)
class MeanTestResult:
    mean: float
    se: float
    t_stat: float
    p_value: float
    n: int
    lags: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    alpha: float
    n_boot: int
    mean_block: float
    seed: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _clean(x: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return arr[~np.isnan(arr)]


def newey_west_lags(n: int) -> int:
    """Newey & West (1994) plug-in rule: floor(4 * (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_variance_of_mean(x: np.ndarray, lags: int) -> float:
    """HAC variance of the sample mean with Bartlett weights w_l = 1 - l/(L+1)."""
    n = x.size
    e = x - x.mean()
    lrv = float(e @ e) / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        lrv += 2.0 * w * float(e[lag:] @ e[:-lag]) / n
    return max(lrv, 0.0) / n


def newey_west_ttest(returns: pd.Series | np.ndarray, lags: int | None = None) -> MeanTestResult:
    """Two-sided test of H0: E[r] = 0 with Newey–West standard errors."""
    x = _clean(returns)
    n = x.size
    if n < 3:
        raise ValueError("need at least 3 observations")
    L = newey_west_lags(n) if lags is None else lags
    se = float(np.sqrt(newey_west_variance_of_mean(x, L)))
    mean = float(x.mean())
    if se > 0.0:
        t = mean / se
    else:  # constant series: no variation, so the mean is either exactly 0 or "infinitely" far
        t = float(np.sign(mean) * np.inf) if mean != 0 else 0.0
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return MeanTestResult(mean=mean, se=se, t_stat=t, p_value=p, n=n, lags=L)


def sharpe_ratio(returns: pd.Series | np.ndarray, periods: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio (returns are already excess or long–short, so no Rf)."""
    x = _clean(returns)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def stationary_bootstrap_indices(
    n: int, n_boot: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """(n_boot × n) resampling indices. Each step continues the current block (wrapping
    around) with probability 1 - 1/mean_block, else jumps to a uniform random start."""
    p_new = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    jumps = rng.random((n_boot, n)) < p_new
    starts = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(jumps[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def default_mean_block(n: int) -> float:
    """Block length ~ n^(1/3), the rate-optimal order for variance estimation."""
    return float(max(2.0, round(n ** (1.0 / 3.0))))


def stationary_bootstrap_ci(
    returns: pd.Series | np.ndarray,
    stat_fn: Callable[[np.ndarray], np.ndarray],
    *,
    n_boot: int = 2000,
    mean_block: float | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile CI for a statistic. ``stat_fn`` maps a (n_boot × n) array to n_boot values
    (vectorised over rows) and is also applied to the original sample as a 1 × n array."""
    x = _clean(returns)
    n = x.size
    if n < 10:
        raise ValueError("need at least 10 observations for a block bootstrap")
    block = default_mean_block(n) if mean_block is None else mean_block
    rng = np.random.default_rng(seed)
    samples = x[stationary_bootstrap_indices(n, n_boot, block, rng)]
    dist = stat_fn(samples)
    estimate = float(stat_fn(x[None, :])[0])
    lo, hi = np.quantile(dist, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(estimate, float(lo), float(hi), alpha, n_boot, block, seed)


def mean_stat(a: np.ndarray) -> np.ndarray:
    return np.asarray(a.mean(axis=1))


def sharpe_stat(a: np.ndarray, periods: int = TRADING_DAYS) -> np.ndarray:
    sd = a.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, a.mean(axis=1) / sd * np.sqrt(periods), 0.0)
    return np.asarray(out)


def bootstrap_mean_ci(returns: pd.Series | np.ndarray, **kw: object) -> BootstrapResult:
    return stationary_bootstrap_ci(returns, mean_stat, **kw)  # type: ignore[arg-type]


def bootstrap_sharpe_ci(returns: pd.Series | np.ndarray, **kw: object) -> BootstrapResult:
    return stationary_bootstrap_ci(returns, sharpe_stat, **kw)  # type: ignore[arg-type]
