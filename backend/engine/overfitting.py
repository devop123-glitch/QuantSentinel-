"""Overfitting diagnostics (Bailey & López de Prado).

Probabilistic Sharpe Ratio (PSR): probability that the true Sharpe exceeds a benchmark SR*,
given the sample length and the non-normality (skew, kurtosis) of returns:

    PSR(SR*) = Φ( (SR - SR*) * sqrt(T - 1) / sqrt(1 - γ3·SR + (γ4 - 1)/4 · SR²) )

with SR, SR* per-period (not annualised), γ3 = skewness, γ4 = kurtosis (normal = 3).

Deflated Sharpe Ratio (DSR, 2014): PSR evaluated at the Sharpe ratio you would *expect* from
the best of N independent trials of a worthless strategy:

    SR* = sqrt(V[SR_n]) · ((1-γ)·Φ⁻¹(1 - 1/N) + γ·Φ⁻¹(1 - 1/(N·e)))      γ ≈ 0.5772

DSR < 0.95 means the observed Sharpe is not convincingly above what selection luck delivers.

Probability of Backtest Overfitting (PBO, CSCV, 2015): split the T × N matrix of trial returns
into S blocks; for every way of choosing S/2 blocks as in-sample, pick the IS-best trial and
find its relative rank out-of-sample. PBO = share of splits where the IS winner ranks in the
bottom half OOS (logit ≤ 0). PBO near 0 = selection generalises; near 0.5 or above = noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def _per_period_sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def probabilistic_sharpe_ratio(returns: pd.Series | np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR of per-period returns against a per-period benchmark Sharpe."""
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x)]
    T = x.size
    if T < 3:
        raise ValueError("need at least 3 observations")
    sr = _per_period_sharpe(x)
    skew = float(stats.skew(x))
    kurt = float(stats.kurtosis(x, fisher=False))
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(T - 1) / np.sqrt(denom)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_trial_sharpe: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` zero-skill trials."""
    if n_trials <= 1 or var_trial_sharpe <= 0:
        return 0.0
    n = float(n_trials)
    z1 = stats.norm.ppf(1 - 1 / n)
    z2 = stats.norm.ppf(1 - 1 / (n * np.e))
    return float(np.sqrt(var_trial_sharpe) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


@dataclass(frozen=True)
class DeflatedSharpe:
    dsr: float
    sharpe_per_period: float
    sr_threshold_per_period: float
    n_trials: int
    var_trial_sharpe: float

    def as_dict(self) -> dict[str, float | int]:
        return vars(self).copy()


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    *,
    n_trials: int = 1,
    trial_sharpes: np.ndarray | None = None,
    var_trial_sharpe: float | None = None,
) -> DeflatedSharpe:
    """DSR of the selected strategy's per-period returns.

    The variance of trial Sharpes comes from ``trial_sharpes`` (per-period SRs of every
    variant tried) when available; otherwise ``var_trial_sharpe``; otherwise the sampling
    variance of a zero-skill Sharpe, 1/T (a conservative-for-the-user default).
    """
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x)]
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        n_trials = len(trial_sharpes)
        v = float(np.var(trial_sharpes, ddof=1))
    elif var_trial_sharpe is not None:
        v = var_trial_sharpe
    else:
        v = 1.0 / x.size
    sr_star = expected_max_sharpe(n_trials, v)
    return DeflatedSharpe(
        dsr=probabilistic_sharpe_ratio(x, sr_star),
        sharpe_per_period=_per_period_sharpe(x),
        sr_threshold_per_period=sr_star,
        n_trials=int(n_trials),
        var_trial_sharpe=v,
    )


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    n_splits: int
    n_combinations: int
    n_trials: int
    logits: np.ndarray
    is_oos_sharpes: np.ndarray  # (combinations × 2): IS Sharpe of winner, its OOS Sharpe

    def as_dict(self) -> dict[str, float | int]:
        return {
            "pbo": self.pbo,
            "n_splits": self.n_splits,
            "n_combinations": self.n_combinations,
            "n_trials": self.n_trials,
            "median_logit": float(np.median(self.logits)),
            "mean_oos_sharpe_of_is_winner": float(self.is_oos_sharpes[:, 1].mean()),
        }


def probability_of_backtest_overfitting(
    trial_returns: pd.DataFrame | np.ndarray, n_splits: int = 12
) -> PBOResult:
    """CSCV PBO for a (T × N) matrix of per-period returns of N strategy variants."""
    M = np.asarray(trial_returns, dtype=float)
    T, N = M.shape
    if N < 2:
        raise ValueError("PBO needs at least two strategy variants")
    if n_splits % 2 or n_splits < 4:
        raise ValueError("n_splits must be an even number >= 4")
    if n_splits * 5 > T:
        raise ValueError("too few observations for this many splits")
    M = np.nan_to_num(M, nan=0.0)
    blocks = np.array_split(np.arange(T), n_splits)
    # Per-block sums let us form any IS/OOS combination's mean and variance cheaply.
    s1 = np.array([M[b].sum(axis=0) for b in blocks])
    s2 = np.array([(M[b] ** 2).sum(axis=0) for b in blocks])
    cnt = np.array([len(b) for b in blocks], dtype=float)

    def sharpe(sel: list[int]) -> np.ndarray:
        n = cnt[sel].sum()
        mean = s1[sel].sum(axis=0) / n
        var = (s2[sel].sum(axis=0) - n * mean**2) / (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(var > 0, mean / np.sqrt(var), 0.0)

    logits, pairs = [], []
    all_blocks = set(range(n_splits))
    for is_sel in combinations(range(n_splits), n_splits // 2):
        oos_sel = sorted(all_blocks - set(is_sel))
        sr_is, sr_oos = sharpe(list(is_sel)), sharpe(oos_sel)
        best = int(np.argmax(sr_is))
        # Relative rank of the IS winner among OOS performances, in (0, 1).
        rank = stats.rankdata(sr_oos)[best]
        omega = rank / (N + 1)
        logits.append(np.log(omega / (1 - omega)))
        pairs.append((sr_is[best], sr_oos[best]))
    lg = np.asarray(logits)
    return PBOResult(
        pbo=float(np.mean(lg <= 0)),
        n_splits=n_splits,
        n_combinations=len(lg),
        n_trials=N,
        logits=lg,
        is_oos_sharpes=np.asarray(pairs),
    )
