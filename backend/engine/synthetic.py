"""Synthetic markets with *known* properties, for tests and the evaluation benchmark.

A statistical engine can only be trusted if it finds effects that are really there and stays
silent when they are not. Real data cannot tell us which is which; a simulation can.

Return model for stock i on day t:

    r_it = beta_i * m_t + mu_it + e_it + (u_it - u_i,t-1)

- m_t: market factor; e_it: idiosyncratic noise with stock-specific volatility sigma_i.
- ``momentum`` > 0 plants persistent drift: mu_it follows a slow AR(1) (half-life ≈ 1.4 years),
  so past winners keep winning. Strength 1 ≈ 12% annualised cross-sectional s.d. of drift.
- ``low_vol`` > 0 plants a low-volatility premium: drift decreases linearly in sigma_i.
- ``reversal`` > 0 plants short-term reversal: u_it is a mean-reverting transitory price
  component (half-life ≈ 7 sessions), so recent losers bounce back.
All three default to 0: pure noise, no predictability of any kind.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticMarket:
    prices: pd.DataFrame
    volume: pd.DataFrame
    market: pd.Series  # index level
    vix: pd.Series
    params: dict[str, float | int]


def make_market(
    n_days: int = 1500,
    n_assets: int = 50,
    seed: int = 0,
    *,
    momentum: float = 0.0,
    low_vol: float = 0.0,
    reversal: float = 0.0,
    start: str = "2015-01-01",
) -> SyntheticMarket:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    symbols = [f"SYN{i:03d}" for i in range(n_assets)]

    market_ret = rng.normal(0.0003, 0.01, n_days)
    beta = rng.uniform(0.6, 1.4, n_assets)
    sigma = rng.uniform(0.012, 0.028, n_assets)
    eps = rng.normal(0.0, 1.0, (n_days, n_assets)) * sigma

    mu = np.zeros((n_days, n_assets))
    if momentum > 0:
        rho, target_sd = 0.998, momentum * 0.0005
        shocks = rng.normal(0.0, target_sd * np.sqrt(1 - rho**2), (n_days, n_assets))
        level = rng.normal(0.0, target_sd, n_assets)
        for t in range(n_days):
            level = rho * level + shocks[t]
            mu[t] = level
    if low_vol > 0:
        z = (sigma - sigma.mean()) / sigma.std()
        mu += -low_vol * 0.0004 * z

    transitory = np.zeros((n_days, n_assets))
    if reversal > 0:
        phi = 0.9
        nu = rng.normal(0.0, reversal * 0.01, (n_days, n_assets))
        u = np.zeros(n_assets)
        for t in range(n_days):
            u = phi * u + nu[t]
            transitory[t] = u
    d_transitory = np.diff(transitory, axis=0, prepend=np.zeros((1, n_assets)))

    returns = beta * market_ret[:, None] + mu + eps + d_transitory
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=symbols)

    base_volume = rng.lognormal(13.0, 1.0, n_assets)
    volume = pd.DataFrame(
        base_volume * rng.lognormal(0.0, 0.3, (n_days, n_assets)), index=dates, columns=symbols
    )
    market = pd.Series(10_000.0 * np.exp(np.cumsum(market_ret)), index=dates, name="SYNTHETIC")
    realised = pd.Series(market_ret, index=dates).rolling(21, min_periods=5).std()
    vix = (realised * np.sqrt(252) * 100).bfill().rename("SYNTHETIC VIX")
    return SyntheticMarket(
        prices=prices,
        volume=volume,
        market=market,
        vix=vix,
        params={
            "n_days": n_days,
            "n_assets": n_assets,
            "seed": seed,
            "momentum": momentum,
            "low_vol": low_vol,
            "reversal": reversal,
        },
    )


def make_event_returns(
    n_days: int = 2000,
    n_events: int = 20,
    seed: int = 0,
    *,
    abnormal_return: float = 0.0,
    beta: float = 1.1,
    idio_vol: float = 0.015,
    start: str = "2016-01-01",
) -> tuple[pd.Series, pd.Series, pd.DatetimeIndex]:
    """Stock and market returns with ``abnormal_return`` added on each event day (day 0).

    Returns (stock_returns, market_returns, event_dates). With abnormal_return = 0 the event
    dates are ordinary days: an event study must not detect anything.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    m = rng.normal(0.0003, 0.01, n_days)
    r = 0.0001 + beta * m + rng.normal(0.0, idio_vol, n_days)
    # Events roughly quarterly, after the estimation window has filled.
    positions = np.linspace(300, n_days - 20, n_events).astype(int)
    positions = positions + rng.integers(-5, 6, n_events)
    r[positions] += abnormal_return
    return (
        pd.Series(r, index=dates, name="stock"),
        pd.Series(m, index=dates, name="market"),
        dates[positions],
    )
