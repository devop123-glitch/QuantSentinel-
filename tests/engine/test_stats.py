from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from statsmodels.stats.multitest import multipletests

from backend.engine.multiple_testing import adjusted_p_with_ledger, benjamini_hochberg
from backend.engine.stats_tests import (
    bootstrap_mean_ci,
    bootstrap_sharpe_ci,
    newey_west_lags,
    newey_west_ttest,
    sharpe_ratio,
    stationary_bootstrap_indices,
)


def _ar1(n: int, rho: float, rng: np.random.Generator, mean: float = 0.0) -> np.ndarray:
    e = rng.normal(0, 0.01, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x + mean


# ------------------------------------------------------------------ Newey–West


@pytest.mark.parametrize("lags", [0, 3, 8])
def test_newey_west_matches_statsmodels(lags: int) -> None:
    x = _ar1(600, 0.4, np.random.default_rng(1), mean=0.0005)
    ours = newey_west_ttest(x, lags=lags)
    ref = sm.OLS(x, np.ones_like(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )
    assert ours.se == pytest.approx(float(ref.bse[0]), rel=1e-9)
    assert ours.t_stat == pytest.approx(float(ref.tvalues[0]), rel=1e-9)


def test_zero_lags_equals_plain_t_test_up_to_ddof() -> None:
    x = np.random.default_rng(2).normal(0.001, 0.01, 500)
    ours = newey_west_ttest(x, lags=0)
    plain = stats.ttest_1samp(x, 0.0)
    assert ours.t_stat == pytest.approx(plain.statistic * np.sqrt(500 / 499), rel=1e-9)


def test_default_lag_rule() -> None:
    assert newey_west_lags(100) == 4
    assert newey_west_lags(2500) == 8


@pytest.mark.slow
def test_newey_west_controls_size_under_autocorrelation_where_naive_t_does_not() -> None:
    """300 simulations of zero-mean AR(1) returns (rho = 0.5). The naive t-test rejects far
    more than 5% of the time; Newey–West stays near the nominal level."""
    rng = np.random.default_rng(42)
    n_sims, nw_rej, naive_rej = 300, 0, 0
    for _ in range(n_sims):
        x = _ar1(1000, 0.5, rng)
        nw_rej += newey_west_ttest(x).p_value < 0.05
        naive_rej += stats.ttest_1samp(x, 0.0).pvalue < 0.05
    assert naive_rej / n_sims > 0.15  # badly over-rejects
    assert nw_rej / n_sims < 0.11  # close to nominal (HAC is slightly liberal in finite samples)


def test_detects_planted_mean() -> None:
    x = np.random.default_rng(3).normal(0.001, 0.01, 2000)
    res = newey_west_ttest(x)
    assert res.p_value < 0.001
    assert res.mean > 0


def test_nan_handling_and_small_samples() -> None:
    assert newey_west_ttest(pd.Series([0.01, np.nan, -0.02, 0.03, 0.01])).n == 4
    with pytest.raises(ValueError, match="at least 3"):
        newey_west_ttest([0.1, 0.2])


# ------------------------------------------------------------------ bootstrap


def test_bootstrap_indices_form_blocks_with_requested_mean_length() -> None:
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(5000, 4, mean_block=10.0, rng=rng)
    continues = (np.diff(idx, axis=1) % 5000) == 1
    # P(continue) should be about 1 - 1/10.
    assert continues.mean() == pytest.approx(0.9, abs=0.02)
    assert idx.min() >= 0
    assert idx.max() < 5000


def test_bootstrap_is_reproducible_by_seed() -> None:
    x = np.random.default_rng(1).normal(0.0005, 0.01, 800)
    a, b = bootstrap_mean_ci(x, n_boot=300, seed=7), bootstrap_mean_ci(x, n_boot=300, seed=7)
    c = bootstrap_mean_ci(x, n_boot=300, seed=8)
    assert a == b
    assert a.ci_low != c.ci_low


def test_bootstrap_ci_contains_estimate_and_excludes_zero_for_strong_effect() -> None:
    x = np.random.default_rng(2).normal(0.002, 0.01, 1500)
    ci = bootstrap_mean_ci(x, n_boot=500, seed=0)
    assert ci.ci_low < ci.estimate < ci.ci_high
    assert ci.ci_low > 0
    sr = bootstrap_sharpe_ci(x, n_boot=500, seed=0)
    assert sr.estimate == pytest.approx(sharpe_ratio(x))
    assert sr.ci_low > 0


@pytest.mark.slow
def test_bootstrap_ci_coverage_is_near_nominal() -> None:
    """Across 200 samples with true mean 0.0005, the 90% CI should contain it ~90% of the time."""
    rng = np.random.default_rng(11)
    true_mean, hits, n_sims = 0.0005, 0, 200
    for i in range(n_sims):
        x = _ar1(500, 0.2, rng, mean=true_mean)
        ci = bootstrap_mean_ci(x, n_boot=400, alpha=0.10, seed=i)
        hits += ci.ci_low <= true_mean <= ci.ci_high
    assert 0.82 <= hits / n_sims <= 0.96


# ------------------------------------------------------------------ Benjamini–Hochberg


def test_bh_textbook_example() -> None:
    p = [0.01, 0.04, 0.03, 0.005, 0.20]
    adj = benjamini_hochberg(p)
    # sorted: .005 .01 .03 .04 .20 -> x5/1, x5/2, x5/3, x5/4, x5/5 = .025 .025 .05 .05 .20
    assert adj.tolist() == pytest.approx([0.025, 0.05, 0.05, 0.025, 0.20])


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=1, max_size=60))
def test_bh_matches_statsmodels_and_is_never_below_raw(p: list[float]) -> None:
    ours = benjamini_hochberg(p)
    ref = multipletests(p, method="fdr_bh")[1]
    assert np.allclose(ours, ref)
    assert (ours >= np.asarray(p) - 1e-12).all()
    assert (ours <= 1.0).all()


def test_bh_preserves_order_and_handles_nan() -> None:
    adj = benjamini_hochberg([0.5, np.nan, 0.001])
    assert np.isnan(adj[1])
    assert adj[2] < adj[0]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        benjamini_hochberg([1.2])


def test_ledger_makes_the_bar_higher() -> None:
    """A p-value of 0.03 passes alone but fails after 40 unrelated null tests are on record —
    exactly the 'try many variations' behaviour the ledger is there to penalise."""
    alone, m1 = adjusted_p_with_ledger(0.03, [])
    rng = np.random.default_rng(0)
    crowded, m2 = adjusted_p_with_ledger(0.03, rng.uniform(0.05, 1, 40).tolist())
    assert (alone, m1) == (0.03, 1)
    assert m2 == 41
    assert crowded > 0.05


@pytest.mark.slow
def test_bh_controls_false_discovery_rate_in_simulation() -> None:
    """90 true nulls + 10 real effects, repeated 300 times: the average share of false
    discoveries among rejections must stay below the 5% target."""
    rng = np.random.default_rng(5)
    fdps = []
    for _ in range(300):
        null_p = rng.uniform(0, 1, 90)
        alt_p = stats.norm.sf(rng.normal(3.5, 1, 10))  # strong one-sided effects
        adj = benjamini_hochberg(np.concatenate([null_p, alt_p]))
        rejected = adj < 0.05
        fdps.append(int(rejected[:90].sum()) / max(int(rejected.sum()), 1))
    assert np.mean(fdps) < 0.05
