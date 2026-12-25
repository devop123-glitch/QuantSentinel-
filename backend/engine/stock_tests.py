"""Single-stock claim evaluations (Module C). Pure functions: pandas in, JSON-safe dict out.

Each returns a `ClaimEvaluation` with
- ``results``: every number the explanation may quote, plus chart data;
- ``primary_p``: the p-value entered in the FDR ledger (None if no test could be run);
- ``kind`` + ``evidence``: what the verdict rules need.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from backend.engine import ENGINE_VERSION
from backend.engine.event_study import EventWindow, event_study, placebo_test
from backend.engine.factor_models import beta_stability, factor_regression, rolling_beta
from backend.engine.pipeline import _json_safe


@dataclass
class ClaimEvaluation:
    kind: Literal["event", "coefficient"]
    results: dict[str, Any]
    primary_p: float | None
    evidence: dict[str, Any]


def _hist(values: np.ndarray, bins: int = 30) -> dict[str, list[float]]:
    counts, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    return {"x": [float(c) for c in centres], "count": [int(c) for c in counts]}


def evaluate_event_claim(
    stock_returns: pd.Series,
    market_returns: pd.Series,
    event_dates: pd.DatetimeIndex,
    *,
    window: EventWindow,
    event_label: str,
    n_placebo: int = 2000,
    seed: int = 0,
) -> ClaimEvaluation:
    """Event study + placebo for a set of event days (day 0 = first session pricing the news)."""
    es = event_study(stock_returns, market_returns, event_dates, window)
    results: dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "seed": seed,
        "test_type": "event_study",
        "event": event_label,
        "n_event_dates_given": len(event_dates),
        **es.as_dict(),
        "caar_path": es.caar_path.to_dict(orient="records"),
        "event_cars": [
            {"date": d.strftime("%Y-%m-%d"), "car": float(c)}
            for d, c in zip(es.events["date"], es.events["car"], strict=True)
        ],
    }
    placebo_p: float | None = None
    if es.n_events >= 2:
        try:
            pl = placebo_test(
                stock_returns,
                market_returns,
                pd.DatetimeIndex(es.events["date"]),
                es.mean_car,
                window=window,
                n_draws=n_placebo,
                seed=seed,
            )
            placebo_p = pl.p_value
            results["placebo"] = {**pl.as_dict(), "histogram": _hist(pl.distribution)}
        except ValueError as exc:
            results["placebo"] = {"error": str(exc)}
    primary_p = es.bmp_p if es.n_events >= 2 and np.isfinite(es.bmp_p) else None
    return ClaimEvaluation(
        kind="event",
        results=_json_safe(results),
        primary_p=primary_p,
        evidence={"n_events": es.n_events, "mean_car": es.mean_car, "placebo_p": placebo_p},
    )


def evaluate_coefficient_claim(
    stock_returns: pd.Series,
    regressors: pd.DataFrame,
    *,
    target: str,
    null_value: float = 0.0,
    test_type: str,
    rolling_window: int | None = None,
) -> ClaimEvaluation:
    """HAC regression of the stock on ``regressors``; the claim is about ``target``'s coefficient.

    With ``rolling_window`` the rolling slope of the stock on the target alone is added for the
    stability chart (the test itself is still the full-sample coefficient).
    """
    reg = factor_regression(stock_returns, regressors, null_values={target: null_value})
    coef = reg.coefs[target]
    results: dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "test_type": test_type,
        "target": target,
        "null_value": null_value,
        "estimate": coef.coef,
        "std_error": coef.se,
        "t_stat": coef.t_stat,
        "p_value": coef.p_value,
        "controls": [c for c in regressors.columns if c != target],
        **reg.as_dict(),
    }
    if rolling_window:
        rb = rolling_beta(stock_returns, regressors[target], rolling_window).dropna()
        results["rolling"] = {"window": rolling_window, **beta_stability(rb)}
        step = max(1, len(rb) // 300)
        results["rolling_path"] = [
            {"date": d.strftime("%Y-%m-%d"), "beta": float(v)} for d, v in rb.iloc[::step].items()
        ]
    return ClaimEvaluation(
        kind="coefficient",
        results=_json_safe(results),
        primary_p=coef.p_value if np.isfinite(coef.p_value) else None,
        evidence={"estimate": coef.coef, "null_value": null_value, "n_obs": reg.n_obs},
    )


def macro_change(level: pd.Series, sessions: pd.DatetimeIndex, *, log: bool = True) -> pd.Series:
    """Session-to-session change of a macro level series, aligned to the stock's sessions.

    The level is forward-filled onto the stock's trading sessions first (USD/INR trades on
    some Indian market holidays), so each change spans exactly one stock session and uses only
    values observed up to that session.
    """
    aligned = level.sort_index().reindex(level.index.union(sessions)).ffill().reindex(sessions)
    return np.log(aligned).diff() if log else aligned.pct_change()
