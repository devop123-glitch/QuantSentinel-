"""Corporate-action adjustment of raw exchange prices.

Convention: ``adj_close_t = raw_close_t * F_t`` where ``F_t`` is the product of the factors of
every action whose ex-date is *after* t. Prices on and after the most recent ex-date are
therefore unchanged (adjustment is "backward"), and returns computed from adjusted closes are
economically continuous across ex-dates.

Factors
- split / bonus / consolidation: ``ratio_den / ratio_num`` (= shares before / shares after).
- dividend (only when ``include_dividends``): ``(C - D) / C`` where C is the last raw close
  *before* the ex-date and D the dividend per share (the CRSP total-return convention).

Why backward adjustment is not lookahead: the factor at t depends on future ex-dates, so an
adjusted *level* is not something a trader at t could see. But every *return* computed from
adjusted prices equals a return an investor actually earned, and signals in the engine use
returns or ratios of prices within a window, never absolute adjusted levels compared across
an ex-date. Volume is adjusted inversely so turnover (price × volume) is unchanged.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SHARE_ACTIONS = {"split", "bonus", "consolidation"}


def action_factor(
    action_type: str,
    ratio_num: float | None,
    ratio_den: float | None,
    dividend_amount: float | None,
    prev_close: float | None,
) -> float:
    """Multiplicative factor applied to prices strictly before the ex-date."""
    if action_type in SHARE_ACTIONS:
        if not ratio_num or not ratio_den or ratio_num <= 0 or ratio_den <= 0:
            raise ValueError(f"invalid ratio {ratio_num}:{ratio_den} for {action_type}")
        return ratio_den / ratio_num
    if action_type == "dividend":
        if not dividend_amount or prev_close is None or prev_close <= 0:
            return 1.0
        if dividend_amount >= prev_close:
            # A dividend larger than the share price is a data error, not an event to adjust.
            log.warning(
                "ignoring dividend %.2f >= previous close %.2f", dividend_amount, prev_close
            )
            return 1.0
        return (prev_close - dividend_amount) / prev_close
    return 1.0


def compute_adjustment_factors(
    raw_close: pd.Series,
    actions: pd.DataFrame,
    *,
    include_dividends: bool = True,
) -> pd.Series:
    """Cumulative backward adjustment factor for every date in ``raw_close``.

    ``actions`` needs columns ex_date, action_type, ratio_num, ratio_den, dividend_amount.
    """
    raw_close = raw_close.sort_index()
    factors = pd.Series(1.0, index=raw_close.index, name="adj_factor")
    if actions is None or actions.empty:
        return factors

    for act in actions.sort_values("ex_date").itertuples(index=False):
        ex_date = pd.Timestamp(act.ex_date)
        if act.action_type == "dividend" and not include_dividends:
            continue
        before = raw_close.index < ex_date
        if not before.any():
            continue  # action predates our history: nothing to adjust
        prev_close = float(raw_close[before].iloc[-1])
        f = action_factor(
            act.action_type,
            _none_if_nan(act.ratio_num),
            _none_if_nan(act.ratio_den),
            _none_if_nan(act.dividend_amount),
            prev_close,
        )
        factors[before] *= f
    return factors


def adjust_prices(
    raw: pd.DataFrame, actions: pd.DataFrame, *, include_dividends: bool = True
) -> pd.DataFrame:
    """Return ``raw`` (columns open/high/low/close/volume) adjusted for corporate actions,
    plus ``adj_factor``."""
    factors = compute_adjustment_factors(raw["close"], actions, include_dividends=include_dividends)
    out = raw.sort_index().copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col] * factors
    # Only share actions change the share count; dividends do not.
    share_factors = compute_adjustment_factors(raw["close"], actions, include_dividends=False)
    out["volume"] = out["volume"] / share_factors
    out["adj_factor"] = factors
    return out


def detect_unexplained_jumps(
    raw_close: pd.Series, actions: pd.DataFrame, *, threshold: float = 0.35
) -> pd.DatetimeIndex:
    """Dates where the adjusted close moves more than ``threshold`` in one day.

    Large one-day moves in adjusted data usually mean a missing corporate action (e.g. a bonus
    the parser did not recognise). Ingestion logs them for manual review instead of trusting
    them — a missed 1:1 bonus looks exactly like a -50% crash.
    """
    adj = raw_close.sort_index() * compute_adjustment_factors(raw_close, actions)
    rets = adj.pct_change()
    return pd.DatetimeIndex(rets.index[np.abs(rets) > threshold])


def _none_if_nan(x: object) -> float | None:
    if x is None:
        return None
    try:
        f = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f
