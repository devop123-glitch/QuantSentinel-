"""Factor and macro regressions for single stocks, with HAC (Newey–West) standard errors.

- ``factor_regression``: r_stock = a + Σ b_k f_k + e (e.g. NIFTY 50, sector index, IIMA
  SMB/HML/WML). Coefficient tests are against any null value (H0: b = b0), so a claim like
  "TCS has a beta above 1" tests b0 = 1, not b0 = 0.
- ``rolling_beta``: time-varying market beta for charts and stability checks.
- Macro sensitivity (India VIX changes, USD/INR returns) is a factor regression with the
  market as a control, so the macro coefficient is the *incremental* exposure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from backend.engine.stats_tests import newey_west_lags


@dataclass(frozen=True)
class CoefTest:
    name: str
    coef: float
    se: float
    null_value: float
    t_stat: float
    p_value: float

    def as_dict(self) -> dict[str, float | str]:
        return vars(self).copy()


@dataclass
class RegressionResult:
    coefs: dict[str, CoefTest]
    r_squared: float
    n_obs: int
    hac_lags: int
    start: str
    end: str

    def as_dict(self) -> dict[str, object]:
        return {
            "coefs": {k: v.as_dict() for k, v in self.coefs.items()},
            "r_squared": self.r_squared,
            "n_obs": self.n_obs,
            "hac_lags": self.hac_lags,
            "start": self.start,
            "end": self.end,
        }


def factor_regression(
    y: pd.Series,
    factors: pd.DataFrame,
    *,
    null_values: dict[str, float] | None = None,
    hac_lags: int | None = None,
    min_obs: int = 60,
) -> RegressionResult:
    """OLS of ``y`` on ``factors`` (+ intercept "alpha") with Newey–West covariance."""
    data = pd.concat([y.rename("__y__"), factors], axis=1).dropna()
    if len(data) < min_obs:
        raise ValueError(f"only {len(data)} overlapping observations (need {min_obs})")
    X = sm.add_constant(data[factors.columns], prepend=True).rename(columns={"const": "alpha"})
    lags = newey_west_lags(len(data)) if hac_lags is None else hac_lags
    fit = sm.OLS(data["__y__"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    nulls = null_values or {}
    df_resid = int(fit.df_resid)
    coefs = {}
    for name in X.columns:
        b, se = float(fit.params[name]), float(fit.bse[name])
        b0 = float(nulls.get(name, 0.0))
        t = (b - b0) / se if se > 0 else np.nan
        p = float(2 * stats.t.sf(abs(t), df=df_resid)) if np.isfinite(t) else np.nan
        coefs[name] = CoefTest(name, b, se, b0, float(t), p)
    return RegressionResult(
        coefs=coefs,
        r_squared=float(fit.rsquared),
        n_obs=int(fit.nobs),
        hac_lags=lags,
        start=str(data.index[0].date()),
        end=str(data.index[-1].date()),
    )


def rolling_beta(y: pd.Series, x: pd.Series, window: int = 252) -> pd.Series:
    """Rolling OLS slope of y on x (uses only data up to each date)."""
    df = pd.concat({"y": y, "x": x}, axis=1).dropna()
    minp = int(window * 0.8)
    cov = df["y"].rolling(window, min_periods=minp).cov(df["x"])
    var = df["x"].rolling(window, min_periods=minp).var()
    return (cov / var).rename("rolling_beta")


def beta_stability(betas: pd.Series) -> dict[str, float]:
    """Summary of a rolling-beta path: level, dispersion and range."""
    b = betas.dropna()
    if b.empty:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "last": np.nan}
    return {
        "mean": float(b.mean()),
        "std": float(b.std(ddof=1)),
        "min": float(b.min()),
        "max": float(b.max()),
        "last": float(b.iloc[-1]),
    }
