"""Dynamic "canary" tests for strategy code, and the harness that re-scores it honestly.

Static analysis finds *suspicious code*. Canaries find *suspicious behaviour*: each one changes
something a correct strategy cannot be affected by, and checks whether the strategy notices.

- future-scramble: shuffle all data AFTER a decision date. A correct strategy gives exactly
  the same weights on that date.
- lag: execute one session later. A correct strategy loses a little, not everything.
- noise: replace prices with driftless random walks. A correct strategy earns about nothing.
- survivorship: today's index members versus point-in-time members. A correct strategy
  scores about the same on both.

Harness conventions
- Weights row t = portfolio decided with data up to the close of t. Rows are normalised to
  gross exposure 1 (so results are comparable across strategies).
- ``lag=0`` (the strategy author's implicit assumption): the row-t portfolio is established
  at the close of t and earns the return of t+1.
- ``lag=1`` (honest): it is established at the close of t+1 and first earns the return of t+2.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backend.critic.sandbox import SandboxResult, run_in_sandbox
from backend.engine.costs import IndianCostModel
from backend.engine.overfitting import (
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
)
from backend.engine.stats_tests import sharpe_ratio

Sandbox = Callable[..., SandboxResult]

# Thresholds (documented so every verdict can be defended).
SCRAMBLE_TOL = 1e-8  # weights are deterministic functions of the past: any change is a fail
LAG_DROP_FAIL = 0.5  # lose more than half the Sharpe from one extra session of delay
LAG_MIN_SHARPE = 0.5  # ...and only meaningful if there was a Sharpe to lose
NOISE_SHARPE_FAIL = 1.0  # mean Sharpe on driftless random walks (expected 0, s.d. about 0.2)
SURVIVOR_GAP_FAIL = 0.25  # Sharpe inflation from using today's index members
MAX_GRID_COMBOS = 60
N_SCRAMBLE_DATES = 24
RECON_STEP = 5
N_NOISE_PANELS = 3


@dataclass
class CanaryResult:
    name: str
    status: str  # pass | fail | skipped | error
    finding_type: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return vars(self).copy()


@dataclass
class Artifacts:
    """Heavy intermediate results of one critic run (kept out of the graph state)."""

    prices: pd.DataFrame
    membership: pd.DataFrame | None
    survivors: list[str]
    eval_start: pd.Timestamp
    base_pit: pd.DataFrame | None = None
    base_surv: pd.DataFrame | None = None
    honest_weights: pd.DataFrame | None = None
    original_returns: pd.Series | None = None
    corrected_returns: pd.Series | None = None
    lookahead: bool = False
    grid_returns: pd.DataFrame | None = None


# ====================================================================== harness
def normalise_weights(
    weights: pd.DataFrame, like: pd.DataFrame, mask: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Align to ``like``'s shape, zero non-members, scale each row to gross exposure 1."""
    w = weights.reindex(index=like.index, columns=like.columns).astype(float)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if mask is not None:
        w = w.where(mask.reindex(index=like.index, columns=like.columns).fillna(False), 0.0)
    gross = w.abs().sum(axis=1)
    return w.div(gross.where(gross > 0), axis=0).fillna(0.0)


def weights_to_returns(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    lag: int = 0,
    cost_model: IndianCostModel | None = None,
    start: pd.Timestamp | None = None,
) -> pd.Series:
    """Daily portfolio returns for normalised ``weights`` (see module docstring for timing)."""
    rets = prices.pct_change(fill_method=None).fillna(0.0)
    held = weights.shift(1 + lag).fillna(0.0)
    out = (held * rets).sum(axis=1)
    if cost_model is not None:
        delta = weights.diff()
        delta.iloc[0] = weights.iloc[0]
        cost = (
            delta.clip(lower=0).sum(axis=1) * cost_model.buy_rate
            + (-delta).clip(lower=0).sum(axis=1) * cost_model.sell_rate
        )
        out = out - cost.shift(1 + lag).fillna(0.0)
    if start is not None:
        out = out[out.index >= start]
    return out.rename("returns")


def _sharpe(returns: pd.Series) -> float:
    return float(sharpe_ratio(returns)) if len(returns) > 20 else 0.0


def make_noise_panel(prices: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Driftless random walks with each stock's own volatility. Nothing here is predictable."""
    rng = np.random.default_rng(seed)
    vol = prices.pct_change(fill_method=None).std().fillna(0.02).clip(lower=0.005).to_numpy()
    steps = rng.normal(0.0, 1.0, prices.shape) * vol
    return pd.DataFrame(
        100.0 * np.exp(np.cumsum(steps - 0.5 * vol**2, axis=0)),
        index=prices.index,
        columns=prices.columns,
    )


def _eval_positions(index: pd.DatetimeIndex, start: pd.Timestamp, n: int, seed: int) -> list[int]:
    first = int(index.searchsorted(start))
    lo, hi = first + 5, len(index) - 30
    if hi <= lo:
        return []
    rng = np.random.default_rng(seed)
    return sorted({int(x) for x in rng.integers(lo, hi, size=n)})


# ====================================================================== stage 1: baseline
def run_baseline(
    code: str,
    prices: pd.DataFrame,
    membership: pd.DataFrame | None,
    eval_start: pd.Timestamp,
    *,
    seed: int = 0,
    timeout_s: float = 120.0,
    sandbox: Sandbox = run_in_sandbox,
) -> tuple[Artifacts, SandboxResult, CanaryResult | None]:
    """Run the strategy on the full data and on the survivor universe, plus the
    future-scramble canary (same sandbox process, so it adds little time)."""
    survivors = (
        list(membership.columns[membership.iloc[-1].to_numpy()])
        if membership is not None
        else list(prices.columns)
    )
    art = Artifacts(
        prices=prices, membership=membership, survivors=survivors, eval_start=eval_start
    )
    positions = _eval_positions(prices.index, eval_start, N_SCRAMBLE_DATES, seed)
    ops: list[dict[str, Any]] = [
        {"op": "signals", "id": "base_pit", "dataset": "pit"},
        {"op": "signals", "id": "base_surv", "dataset": "surv"},
        {
            "op": "scrambled",
            "id": "scramble",
            "dataset": "pit",
            "positions": positions,
            "seed": seed,
        },
    ]
    res = sandbox(code, {"pit": prices, "surv": prices[survivors]}, ops, timeout_s=timeout_s)
    if not res.ok or not res.op_ok("base_pit") or not res.op_ok("base_surv"):
        return art, res, None
    art.base_pit = normalise_weights(res.frames["base_pit"], prices)
    art.base_surv = normalise_weights(res.frames["base_surv"], prices[survivors])
    if float(art.base_pit.abs().sum().sum()) == 0.0:
        res.ok, res.error = False, "the strategy never takes a position (all weights are zero)"
        return art, res, None

    # ---- future-scramble canary
    if not res.op_ok("scramble") or not positions:
        canary = CanaryResult(
            "future_scramble",
            "error",
            "lookahead",
            f"could not run: {res.op_error('scramble') or 'no usable dates'}",
        )
    else:
        scr = res.frames["scramble"]
        dates = prices.index[positions]
        scr_w = normalise_weights(scr.reindex(dates), prices.loc[dates])
        base_w = art.base_pit.loc[dates]
        diff = (scr_w - base_w).abs().max(axis=1)
        changed = diff[diff > SCRAMBLE_TOL]
        art.lookahead = len(changed) > 0
        canary = CanaryResult(
            "future_scramble",
            "fail" if art.lookahead else "pass",
            "lookahead",
            (
                f"On {len(changed)} of {len(dates)} decision dates the weights changed when only "
                "FUTURE prices were shuffled. The strategy is reading data that was not available "
                "at decision time."
                if art.lookahead
                else f"Weights on {len(dates)} decision dates were identical after shuffling all "
                "future prices: no dependence on future data was found."
            ),
            {
                "n_dates": len(dates),
                "n_changed": len(changed),
                "max_abs_weight_change": float(diff.max()),
                "first_changed_date": str(changed.index[0].date()) if len(changed) else None,
            },
        )
    return art, res, canary


# ====================================================================== stage 2: canaries
def run_canaries(
    code: str,
    art: Artifacts,
    *,
    param_grid: dict[str, list[Any]] | None = None,
    seed: int = 0,
    timeout_s: float = 120.0,
    sandbox: Sandbox = run_in_sandbox,
) -> tuple[list[CanaryResult], list[str]]:
    """Lag, noise and survivorship canaries; honest reconstruction; parameter-grid runs.

    The three sandbox jobs are independent, so they run in parallel.
    """
    assert art.base_pit is not None
    assert art.base_surv is not None
    prices, notes = art.prices, []
    mask = art.membership
    costs = IndianCostModel()

    jobs: dict[str, tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]] = {}
    noise = {
        f"noise{i}": make_noise_panel(prices[art.survivors], seed + 100 + i)
        for i in range(N_NOISE_PANELS)
    }
    jobs["noise"] = (noise, [{"op": "signals", "id": k, "dataset": k} for k in noise])
    recon_positions: list[int] = []
    if art.lookahead:
        first = int(prices.index.searchsorted(art.eval_start))
        recon_positions = list(range(max(first - 1, 0), len(prices), RECON_STEP))
        jobs["recon"] = (
            {"pit": prices},
            [{"op": "truncated", "id": "recon", "dataset": "pit", "positions": recon_positions}],
        )
    combos: list[dict[str, Any]] = []
    if param_grid and art.lookahead:
        # Every variant reads the future, so ranking their backtests would only measure which
        # variant cheats most. PBO on contaminated returns would be a meaningless number.
        notes.append(
            "The parameter variants were not compared: the strategy reads future data, so "
            "their backtests cannot be ranked honestly. Fix the lookahead first."
        )
    elif param_grid:
        keys = list(param_grid)
        combos = [
            dict(zip(keys, vals, strict=True)) for vals in itertools.product(*param_grid.values())
        ]
        if len(combos) > MAX_GRID_COMBOS:
            notes.append(
                f"Parameter grid has {len(combos)} combinations; only the first "
                f"{MAX_GRID_COMBOS} were run."
            )
            combos = combos[:MAX_GRID_COMBOS]
        jobs["grid"] = (
            {"pit": prices},
            [{"op": "grid", "id": "grid", "dataset": "pit", "combos": combos}],
        )

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {
            name: pool.submit(sandbox, code, data, ops, timeout_s=timeout_s)
            for name, (data, ops) in jobs.items()
        }
        results = {name: f.result() for name, f in futures.items()}

    canaries: list[CanaryResult] = []
    start = art.eval_start

    # ---- original (what a naive backtest reports): survivor universe, no lag, no costs
    surv_prices = prices[art.survivors]
    art.original_returns = weights_to_returns(art.base_surv, surv_prices, start=start)
    original = _sharpe(art.original_returns)

    # ---- lag canary
    lagged = _sharpe(weights_to_returns(art.base_surv, surv_prices, lag=1, start=start))
    lag_fail = original > LAG_MIN_SHARPE and lagged < (1 - LAG_DROP_FAIL) * original
    canaries.append(
        CanaryResult(
            "lag",
            "fail" if lag_fail else "pass",
            "lookahead",
            (
                "Delaying execution by one session destroys most of the performance. Real "
                "edges decay gradually; a collapse like this means the result depends on "
                "trading at prices the signal has already seen."
                if lag_fail
                else "Delaying execution by one session changes performance only moderately."
            ),
            {"sharpe_no_lag": original, "sharpe_one_day_lag": lagged},
        )
    )

    # ---- noise canary
    nres = results["noise"]
    noise_sharpes = []
    for name, panel in noise.items():
        if nres.ok and nres.op_ok(name):
            w = normalise_weights(nres.frames[name], panel)
            noise_sharpes.append(_sharpe(weights_to_returns(w, panel, start=start)))
    if not noise_sharpes:
        canaries.append(
            CanaryResult(
                "noise",
                "error",
                "lookahead",
                f"could not run: {nres.error or nres.op_error('noise0')}",
            )
        )
    else:
        mean_noise = float(np.mean(noise_sharpes))
        noise_fail = mean_noise > NOISE_SHARPE_FAIL
        canaries.append(
            CanaryResult(
                "noise",
                "fail" if noise_fail else "pass",
                "lookahead",
                (
                    "The strategy is highly profitable on driftless random walks, where no "
                    "real strategy can be. Its backtest earns money from the way it is "
                    "computed, not from the market."
                    if noise_fail
                    else "On driftless random-walk prices the strategy earns about nothing, "
                    "as it should."
                ),
                {
                    "mean_sharpe_on_noise": mean_noise,
                    "sharpes": noise_sharpes,
                    "n_panels": len(noise_sharpes),
                },
            )
        )

    # ---- survivorship canary
    if mask is None:
        canaries.append(
            CanaryResult(
                "survivorship",
                "skipped",
                "survivorship",
                "This universe has no index-membership history.",
            )
        )
        pit_sharpe = original
    else:
        pit_w = normalise_weights(art.base_pit, prices, mask)
        pit_sharpe = _sharpe(weights_to_returns(pit_w, prices, start=start))
        gap = original - pit_sharpe
        surv_fail = gap > SURVIVOR_GAP_FAIL
        n_dropped = int(prices.shape[1] - len(art.survivors))
        canaries.append(
            CanaryResult(
                "survivorship",
                "fail" if surv_fail else "pass",
                "survivorship",
                (
                    f"Using today's index members instead of the members at each date inflates the "
                    f"Sharpe ratio. {n_dropped} stocks that left the index are invisible to a "
                    "backtest built on the current list."
                    if surv_fail
                    else "Performance is similar with today's members and with "
                    "point-in-time members."
                ),
                {
                    "sharpe_current_members": original,
                    "sharpe_point_in_time": pit_sharpe,
                    "sharpe_gap": gap,
                    "n_former_members": n_dropped,
                },
            )
        )

    # ---- honest weights: no lookahead (reconstructed if needed), PIT universe
    honest_src = art.base_pit
    if art.lookahead:
        rres = results["recon"]
        if rres.ok and rres.op_ok("recon"):
            recon = rres.frames["recon"].reindex(prices.index).ffill()
            honest_src = normalise_weights(recon, prices)
            notes.append(
                "Because the strategy reads future data, its honest performance was rebuilt by "
                f"re-running it every {RECON_STEP} sessions on data truncated at that date "
                "(weights held in between)."
            )
            if float(honest_src.abs().sum().sum()) == 0.0:
                notes.append(
                    "Given only past data the strategy takes no positions at all: its signal "
                    "cannot be computed without future prices. Its honest Sharpe ratio is "
                    "therefore zero."
                )
        else:
            honest_src = None
            notes.append(
                "Honest reconstruction failed: "
                f"{rres.error or rres.op_error('recon')}. No corrected Sharpe."
            )
    if honest_src is not None:
        art.honest_weights = normalise_weights(honest_src, prices, mask)
        art.corrected_returns = weights_to_returns(
            art.honest_weights, prices, lag=1, cost_model=costs, start=start
        )

    # ---- parameter grid: honest returns of every variant
    if combos:
        gres = results["grid"]
        cols = {}
        for i, combo in enumerate(combos):
            key = f"grid_{i}"
            if gres.ok and key in gres.frames:
                w = normalise_weights(gres.frames[key], prices, mask)
                label = ",".join(f"{k}={v}" for k, v in combo.items())
                cols[label] = weights_to_returns(w, prices, lag=1, cost_model=costs, start=start)
        if len(cols) >= 2:
            art.grid_returns = pd.DataFrame(cols)
        else:
            notes.append(f"Parameter grid could not be evaluated: {gres.error or 'no results'}.")
    return canaries, notes


# ====================================================================== stage 3: overfitting
def overfit_analysis(art: Artifacts, static_grid_size: int | None) -> dict[str, Any]:
    """Deflated Sharpe, PBO and in-sample/out-of-sample decay on honest returns."""
    out: dict[str, Any] = {
        "n_trials": 1,
        "pbo": None,
        "deflated_sharpe": None,
        "is_sharpe": None,
        "oos_sharpe": None,
        "trial_sharpes": None,
    }
    r = art.corrected_returns
    if r is None or len(r) < 60 or float(r.std()) == 0.0:
        out["note"] = (
            "Not computed: the corrected strategy has no return series to analyse "
            "(it takes no positions, or could not be re-scored)."
        )
        return out
    cut = int(len(r) * 0.7)
    out["is_sharpe"], out["oos_sharpe"] = _sharpe(r.iloc[:cut]), _sharpe(r.iloc[cut:])

    if art.grid_returns is not None and art.grid_returns.shape[1] >= 2:
        grid = art.grid_returns.fillna(0.0)
        per_period = grid.mean() / grid.std(ddof=1).replace(0, np.nan)
        trial_sharpes = per_period.dropna().to_numpy()
        out["n_trials"] = int(grid.shape[1])
        out["trial_sharpes"] = {k: float(v * np.sqrt(252)) for k, v in per_period.dropna().items()}
        best = grid[per_period.idxmax()]
        dsr = deflated_sharpe_ratio(best, trial_sharpes=trial_sharpes)
        out["deflated_sharpe"] = dsr.dsr
        out["best_variant"] = str(per_period.idxmax())
        try:
            n_splits = 10 if len(grid) >= 500 else 6
            pbo = probability_of_backtest_overfitting(grid, n_splits=n_splits)
            out["pbo"] = pbo.pbo
            out["pbo_detail"] = pbo.as_dict()
        except ValueError as exc:
            out["pbo_note"] = str(exc)
    else:
        n_trials = max(1, static_grid_size or 1)
        out["n_trials"] = n_trials
        out["deflated_sharpe"] = deflated_sharpe_ratio(r, n_trials=n_trials).dsr
        if n_trials > 1:
            out["note"] = (
                f"{n_trials} parameter combinations were detected in the code but "
                "could not be run (no PARAM_GRID), so PBO is unavailable; the "
                "Sharpe ratio is deflated for that many trials."
            )
    return out


def cumulative_chart(art: Artifacts, max_points: int = 400) -> dict[str, Any]:
    """Cumulative growth of the reported vs the honest strategy (for the UI)."""
    series = {"original": art.original_returns, "corrected": art.corrected_returns}
    frame = pd.DataFrame({k: (1 + v).cumprod() for k, v in series.items() if v is not None})
    if frame.empty:
        return {"dates": []}
    frame = frame.ffill().iloc[:: max(1, len(frame) // max_points)]
    out: dict[str, Any] = {"dates": [d.strftime("%Y-%m-%d") for d in frame.index]}
    for col in frame.columns:
        out[col] = [None if pd.isna(v) else round(float(v), 5) for v in frame[col]]
    return out
