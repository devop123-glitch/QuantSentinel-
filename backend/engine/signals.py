"""Whitelisted cross-sectional signals.

The LLM may only reference signals in ``SIGNAL_REGISTRY``, with parameters inside the
declared bounds; anything else fails the spec audit. Every signal value at date t uses data
up to and including the close of t — never later. (Execution is lagged separately by the
backtester, so a signal computed at t is traded at the close of t+1.) A property test checks
that changing prices *after* t never changes any signal value at t.

Inputs are wide (date × symbol) frames of *adjusted* data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class SignalInputs:
    prices: pd.DataFrame
    volume: pd.DataFrame | None = None
    market: pd.Series | None = None  # benchmark index level (e.g. NIFTY 50)
    surprise: pd.DataFrame | None = None  # point-in-time earnings surprise panel


@dataclass(frozen=True)
class ParamSpec:
    default: int
    low: int
    high: int
    description: str


@dataclass(frozen=True)
class SignalDef:
    name: str
    description: str
    fn: Callable[..., pd.DataFrame]
    params: dict[str, ParamSpec] = field(default_factory=dict)
    requires: tuple[str, ...] = ("prices",)
    #: Direction documented in the literature (+1: high values outperform). Informational
    #: only; the hypothesis spec states its own expected direction.
    literature_direction: int = 1

    #: Days of history consumed before the first valid value (for warm-up checks).
    def warmup(self, params: dict[str, int]) -> int:
        return max(params.values(), default=1) + 1


def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Return from t-lookback to t-skip (Jegadeesh–Titman "12-1" momentum by default).

    Skipping the most recent month avoids contamination by short-term reversal.
    """
    if skip >= lookback:
        raise ValueError("skip must be smaller than lookback")
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def short_term_reversal(prices: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
    """Return over the last ``lookback`` sessions (literature: past losers bounce back)."""
    return prices / prices.shift(lookback) - 1.0


def volatility(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Annualised rolling volatility of daily log returns (low-volatility anomaly)."""
    logret = np.log(prices / prices.shift(1))
    return logret.rolling(window, min_periods=int(window * 0.8)).std() * np.sqrt(TRADING_DAYS)


def size_proxy(prices: pd.DataFrame, volume: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Log of average daily traded value (price × volume).

    A liquidity-based stand-in for market capitalisation, which is not available point-in-time
    for free. Documented as a proxy; high values = large/liquid stocks.
    """
    traded_value = prices * volume.reindex_like(prices)
    return np.log(traded_value.rolling(window, min_periods=int(window * 0.8)).mean())


def earnings_surprise(surprise: pd.DataFrame) -> pd.DataFrame:
    """Most recent point-in-time EPS surprise (%), already aligned by `available_from`."""
    return surprise.astype(float)


def distance_from_52w_high(prices: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Price / trailing max price (George & Hwang 2004). 1.0 = at the 52-week high."""
    return prices / prices.rolling(window, min_periods=int(window * 0.8)).max()


def rolling_beta_signal(prices: pd.DataFrame, market: pd.Series, window: int = 252) -> pd.DataFrame:
    """Rolling CAPM beta of each stock to the market index (betting-against-beta)."""
    r = prices.pct_change()
    m = market.reindex(prices.index).pct_change()
    minp = int(window * 0.8)
    mean_m = m.rolling(window, min_periods=minp).mean()
    var_m = m.rolling(window, min_periods=minp).var()
    cov = (
        (r.mul(m, axis=0))
        .rolling(window, min_periods=minp)
        .mean()
        .sub(r.rolling(window, min_periods=minp).mean().mul(mean_m, axis=0))
    )
    # rolling().var() uses ddof=1; rescale the population covariance to match.
    n = r.notna().astype(float).rolling(window, min_periods=minp).sum()
    cov = cov * n / (n - 1)
    return cov.div(var_m, axis=0)


SIGNAL_REGISTRY: dict[str, SignalDef] = {
    "momentum": SignalDef(
        "momentum",
        "Past return from t-lookback to t-skip sessions",
        momentum,
        {
            "lookback": ParamSpec(252, 21, 504, "formation period in sessions"),
            "skip": ParamSpec(21, 0, 63, "most recent sessions excluded"),
        },
        literature_direction=1,
    ),
    "short_term_reversal": SignalDef(
        "short_term_reversal",
        "Return over the last `lookback` sessions",
        short_term_reversal,
        {"lookback": ParamSpec(21, 1, 63, "sessions")},
        literature_direction=-1,
    ),
    "volatility": SignalDef(
        "volatility",
        "Annualised volatility of daily returns",
        volatility,
        {"window": ParamSpec(63, 21, 252, "sessions")},
        literature_direction=-1,
    ),
    "size_proxy": SignalDef(
        "size_proxy",
        "Log average daily traded value (liquidity proxy for size)",
        size_proxy,
        {"window": ParamSpec(63, 21, 252, "sessions")},
        requires=("prices", "volume"),
        literature_direction=-1,
    ),
    "earnings_surprise": SignalDef(
        "earnings_surprise",
        "Latest EPS surprise vs consensus (%), point-in-time",
        earnings_surprise,
        {},
        requires=("surprise",),
        literature_direction=1,
    ),
    "distance_from_52w_high": SignalDef(
        "distance_from_52w_high",
        "Price divided by trailing 52-week high",
        distance_from_52w_high,
        {"window": ParamSpec(252, 63, 504, "sessions")},
        literature_direction=1,
    ),
    "beta": SignalDef(
        "beta",
        "Rolling beta to the NIFTY 50",
        rolling_beta_signal,
        {"window": ParamSpec(252, 63, 504, "sessions")},
        requires=("prices", "market"),
        literature_direction=-1,
    ),
}


class SignalError(ValueError):
    """Unknown signal, missing input, or parameter outside the whitelist bounds."""


def validate_signal_params(name: str, params: dict[str, Any]) -> dict[str, int]:
    """Fill defaults and check bounds. Returns the full parameter dict."""
    if name not in SIGNAL_REGISTRY:
        raise SignalError(f"signal '{name}' is not in the whitelist {sorted(SIGNAL_REGISTRY)}")
    spec = SIGNAL_REGISTRY[name]
    unknown = set(params) - set(spec.params)
    if unknown:
        raise SignalError(f"unknown parameters for {name}: {sorted(unknown)}")
    full: dict[str, int] = {}
    for key, ps in spec.params.items():
        value = params.get(key, ps.default)
        if not isinstance(value, int | np.integer) or isinstance(value, bool):
            raise SignalError(f"{name}.{key} must be an integer, got {value!r}")
        if not ps.low <= int(value) <= ps.high:
            raise SignalError(f"{name}.{key}={value} outside allowed range [{ps.low}, {ps.high}]")
        full[key] = int(value)
    if name == "momentum" and full["skip"] >= full["lookback"]:
        raise SignalError("momentum.skip must be smaller than momentum.lookback")
    return full


def compute_signal(name: str, params: dict[str, Any], data: SignalInputs) -> pd.DataFrame:
    full = validate_signal_params(name, params)
    spec = SIGNAL_REGISTRY[name]
    kwargs: dict[str, Any] = {}
    for req in spec.requires:
        value = getattr(data, req)
        if value is None:
            raise SignalError(f"signal '{name}' needs input '{req}'")
        kwargs[req] = value
    out = spec.fn(**kwargs, **full)
    return out.replace([np.inf, -np.inf], np.nan)
