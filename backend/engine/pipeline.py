"""End-to-end evaluation of a signal hypothesis: backtest + every statistical check.

This is the single deterministic entry point Module A calls. It takes plain pandas inputs and
returns (a) a JSON-serialisable ``results`` dict — the *only* source of numbers the
explanation layer may quote — and (b) the evidence the verdict rules consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.engine import ENGINE_VERSION
from backend.engine.backtest import TRADING_DAYS, BacktestConfig, BacktestResult, run_backtest
from backend.engine.signals import SignalInputs, compute_signal, validate_signal_params
from backend.engine.stats_tests import (
    bootstrap_mean_ci,
    bootstrap_sharpe_ci,
    newey_west_ttest,
    sharpe_ratio,
)
from backend.engine.validation import (
    cost_stress,
    in_out_sample,
    regime_split,
    trend_regime,
    vix_regime,
    walk_forward,
)
from backend.engine.verdict_rules import StrategyEvidence


@dataclass
class StrategyEvaluation:
    backtest: BacktestResult
    results: dict[str, Any]
    primary_p: float
    _evidence: dict[str, Any]

    def evidence(self, adjusted_p: float) -> StrategyEvidence:
        return StrategyEvidence(adjusted_p=adjusted_p, **self._evidence)


def _maybe(test: Any) -> dict[str, Any] | None:
    return test.as_dict() if test is not None else None


def evaluate_signal_hypothesis(
    data: SignalInputs,
    signal_name: str,
    signal_params: dict[str, Any],
    config: BacktestConfig,
    *,
    universe: pd.DataFrame | None = None,
    vix: pd.Series | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    oos_fraction: float = 0.3,
    n_boot: int = 2000,
    seed: int = 0,
) -> StrategyEvaluation:
    """Run the full test battery for "stocks ranked by <signal> out/under-perform".

    The portfolio is built in the *claimed* direction (``config.direction``), so the claim is
    always "the tested return series has a positive mean" (expected_sign = +1).
    """
    params = validate_signal_params(signal_name, signal_params)
    signal = compute_signal(signal_name, params, data)
    return evaluate_signal_panel(
        data.prices,
        signal,
        config,
        signal_label={"name": signal_name, "params": params},
        market=data.market,
        universe=universe,
        vix=vix,
        start=start,
        end=end,
        oos_fraction=oos_fraction,
        n_boot=n_boot,
        seed=seed,
    )


def evaluate_signal_panel(
    prices: pd.DataFrame,
    signal: pd.DataFrame,
    config: BacktestConfig,
    *,
    signal_label: dict[str, Any],
    market: pd.Series | None = None,
    universe: pd.DataFrame | None = None,
    vix: pd.Series | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    oos_fraction: float = 0.3,
    n_boot: int = 2000,
    seed: int = 0,
) -> StrategyEvaluation:
    """The test battery for an arbitrary (date × symbol) signal panel.

    Whitelisted signals go through `evaluate_signal_hypothesis`; this entry point also lets
    the evaluation benchmark push *placebo* signals (e.g. a random score per ticker) through
    exactly the same tests, to measure the false-acceptance rate on real data.
    """
    signal_name, params = signal_label["name"], signal_label.get("params", {})
    bt = run_backtest(prices, signal, config, universe=universe, start=start, end=end)

    tested = bt.tested_returns(1.0)
    primary = newey_west_ttest(tested)
    ins, oos = in_out_sample(tested, oos_fraction)
    folds = walk_forward(tested)
    stress = cost_stress(bt)

    regimes: dict[str, dict[str, Any]] = {}
    regime_means: dict[str, float | None] = {}
    if vix is not None:
        split = regime_split(tested, vix_regime(vix))
        regimes["vix"] = {k: _maybe(v) for k, v in split.items()}
        regime_means |= {k: (v.mean if v else None) for k, v in split.items()}
    if market is not None:
        split = regime_split(tested, trend_regime(market))
        regimes["trend"] = {k: _maybe(v) for k, v in split.items()}
        regime_means |= {k: (v.mean if v else None) for k, v in split.items()}

    boot_mean = bootstrap_mean_ci(tested, n_boot=n_boot, seed=seed)
    boot_sharpe = bootstrap_sharpe_ci(tested, n_boot=n_boot, seed=seed)

    q_means = (bt.quantile_returns.mean() * TRADING_DAYS).round(6)
    cum = (1 + tested).cumprod()
    # Thin the chart series to at most ~500 points.
    step = max(1, len(cum) // 500)
    chart = {
        "dates": [d.strftime("%Y-%m-%d") for d in cum.index[::step]],
        "cumulative_tested": [round(float(v), 6) for v in cum.iloc[::step]],
        "cumulative_gross": [
            round(float(v), 6) for v in (1 + bt.gross_returns).cumprod().iloc[::step]
        ],
        "oos_start": oos.start,
    }

    results: dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "seed": seed,
        "signal": {"name": signal_name, "params": params},
        "portfolio": {
            "type": "long_short" if config.long_short else "long_only_vs_equal_weight",
            "n_quantiles": config.n_quantiles,
            "direction": config.direction,
            "rebalance_every_sessions": config.rebalance_every,
            "execution_lag_sessions": config.execution_lag,
        },
        "sample": {
            "start": str(tested.index[0].date()),
            "end": str(tested.index[-1].date()),
            **bt.summary(),
        },
        "costs": config.cost_model.as_dict(),
        "primary_test": {
            "name": "newey_west_t_test_of_mean_daily_return",
            **primary.as_dict(),
            "ann_mean_return": primary.mean * TRADING_DAYS,
        },
        "sharpe_ratio": sharpe_ratio(tested),
        "bootstrap_mean_daily_return": boot_mean.as_dict(),
        "bootstrap_sharpe_ratio": boot_sharpe.as_dict(),
        "in_sample": ins.as_dict(),
        "out_of_sample": oos.as_dict(),
        "walk_forward": [f.as_dict() for f in folds],
        "walk_forward_folds_with_claimed_sign": int(
            sum(1 for f in folds if f.test is not None and f.test.mean > 0)
        ),
        "regimes": regimes,
        "cost_stress": {k: v.as_dict() for k, v in stress.items()},
        "quantile_ann_returns": {str(k): float(v) for k, v in q_means.items()},
        "chart": chart,
    }
    evidence = {
        "expected_sign": 1,
        "n_obs": primary.n,
        "n_rebalances": len(bt.rebalance_dates),
        "oos_n": oos.test.n if oos.test else 0,
        "full_mean": primary.mean,
        "oos_mean": oos.test.mean if oos.test else None,
        "net_2x_mean": stress["2x"].mean,
        "regime_means": regime_means,
    }
    return StrategyEvaluation(bt, _json_safe(results), primary.p_value, evidence)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars and non-finite floats for JSON storage."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
