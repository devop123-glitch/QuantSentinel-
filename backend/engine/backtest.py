"""Vectorised daily quantile-portfolio backtester.

Timing (the most important design decision in the engine)
---------------------------------------------------------
``r_t`` is the return from close t-1 to close t. ``H_t`` is the weight vector held *during*
day t, so the daily portfolio return is ``sum_i H_{t,i} * r_{t,i}``.

- A signal row dated t uses information up to the close of t.
- The trade based on it executes at the close of t + ``execution_lag`` (default 1 session).
- Those weights first earn the return of day t + lag + 1.

So with the default lag, the signal at t earns r_{t+2}: there is one full session between
"we know the signal" and "we hold the position". This lag is applied *by construction*;
callers cannot opt out of it except by setting lag explicitly (the Backtest Critic does this
to measure how much of a strategy's performance depends on same-bar execution).

Portfolio construction
- On each rebalance date, stocks with a valid signal, a valid price and (optionally) index
  membership on that date are ranked and split into ``n_quantiles`` groups.
- Long–short: long the top quantile, short the bottom (flipped when ``direction=-1``),
  equal weight within legs; each leg sums to 1 (gross exposure 2, net 0).
- Long-only: equal weight in the top quantile; weights sum to 1.
- Weights are held constant between rebalances (i.e. implicitly rebalanced daily to target).
  Drift-induced turnover is ignored; with ~monthly rebalancing this understates costs by a
  small amount, documented in DECISIONS.md.

Costs: on each execution date, buy value = sum of weight increases, sell value = sum of weight
decreases (covering a short is a buy); cost = model.cost(buy, sell) as a fraction of NAV,
deducted from that day's return.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from backend.engine.costs import IndianCostModel

TRADING_DAYS = 252


@dataclass(frozen=True)
class BacktestConfig:
    n_quantiles: int = 10
    long_short: bool = True
    direction: Literal[1, -1] = 1  # +1: high signal values expected to outperform
    rebalance_every: int = 21  # sessions between rebalances (= holding period)
    execution_lag: int = 1  # sessions between signal date and trade
    min_assets: int = 10  # skip a rebalance with fewer rankable stocks
    cost_model: IndianCostModel = field(default_factory=IndianCostModel)

    def __post_init__(self) -> None:
        if self.n_quantiles < 2:
            raise ValueError("n_quantiles must be >= 2")
        if self.rebalance_every < 1 or self.execution_lag < 0:
            raise ValueError("rebalance_every must be >= 1 and execution_lag >= 0")
        if self.min_assets < self.n_quantiles:
            raise ValueError("min_assets must be at least n_quantiles")


@dataclass
class BacktestResult:
    gross_returns: pd.Series
    costs: pd.Series
    quantile_returns: pd.DataFrame  # columns 1..n_quantiles (1 = lowest signal)
    benchmark_returns: pd.Series  # equal-weight return of all ranked stocks
    weights: pd.DataFrame  # H_t: weights held during day t
    turnover: pd.Series  # one-way turnover on execution dates
    rebalance_dates: pd.DatetimeIndex  # signal dates actually used
    n_ranked: pd.Series  # number of stocks ranked at each signal date
    config: BacktestConfig

    @property
    def net_returns(self) -> pd.Series:
        return self.net_at_cost_multiple(1.0)

    def net_at_cost_multiple(self, k: float) -> pd.Series:
        """Net returns if every cost were k times larger (cost-stress test)."""
        return (self.gross_returns - k * self.costs).rename(f"net_{k:g}x")

    def tested_returns(self, cost_multiple: float = 1.0) -> pd.Series:
        """The series whose mean is tested against zero.

        Long–short: the net spread return. Long-only: net return *minus the equal-weight
        universe*, because a long-only stock portfolio earns the equity premium regardless
        of the signal — testing its raw mean would "support" any claim in a rising market.
        """
        net = self.net_at_cost_multiple(cost_multiple)
        if self.config.long_short:
            return net
        return (net - self.benchmark_returns).rename(net.name)

    def summary(self) -> dict[str, float | int]:
        net = self.net_returns
        return {
            "n_days": int(net.size),
            "n_rebalances": len(self.rebalance_dates),
            "avg_stocks_ranked": float(self.n_ranked.mean()) if len(self.n_ranked) else 0.0,
            "ann_gross_return": float(self.gross_returns.mean() * TRADING_DAYS),
            "ann_net_return": float(net.mean() * TRADING_DAYS),
            "ann_volatility": float(net.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            "ann_cost_drag": float(self.costs.mean() * TRADING_DAYS),
            "avg_turnover_per_rebalance": float(self.turnover[self.turnover > 0].mean())
            if (self.turnover > 0).any()
            else 0.0,
        }


def _quantile_labels(values: pd.Series, n: int) -> pd.Series:
    """Labels 1..n by rank (ties broken by order, so bins are as equal as possible)."""
    ranks = values.rank(method="first")
    return pd.Series(np.ceil(ranks / len(values) * n).clip(1, n).astype(int), index=values.index)


def run_backtest(
    prices: pd.DataFrame,
    signal: pd.DataFrame,
    config: BacktestConfig | None = None,
    universe: pd.DataFrame | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> BacktestResult:
    """Backtest a quantile strategy on ``signal`` (date × symbol, same labels as ``prices``)."""
    cfg = config or BacktestConfig()
    prices = prices.sort_index()
    signal = signal.reindex(index=prices.index, columns=prices.columns)
    returns = prices.pct_change(fill_method=None)
    if universe is not None:
        member = universe.reindex(index=prices.index, columns=prices.columns).fillna(False)
        member = member.astype(bool)
    else:
        member = pd.DataFrame(True, index=prices.index, columns=prices.columns)

    dates = prices.index
    lo = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start)))
    hi = len(dates) if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right"))

    n_assets = len(prices.columns)
    targets = np.full((len(dates), n_assets), np.nan)
    labels = np.full((len(dates), n_assets), np.nan)
    used_dates: list[pd.Timestamp] = []
    n_ranked: list[int] = []

    pos = lo
    while pos < hi:
        exec_pos = pos + cfg.execution_lag
        if exec_pos >= hi - 1:  # need at least one return day after execution
            break
        sig_row = signal.iloc[pos]
        valid = sig_row.notna() & prices.iloc[pos].notna() & member.iloc[pos]
        values = sig_row[valid]
        if len(values) < cfg.min_assets:
            pos += 1  # not enough stocks yet (warm-up); try the next session
            continue
        q = _quantile_labels(values * cfg.direction, cfg.n_quantiles)
        w = pd.Series(0.0, index=prices.columns)
        top = q.index[q == cfg.n_quantiles]
        w[top] = 1.0 / len(top)
        if cfg.long_short:
            bottom = q.index[q == 1]
            w[bottom] = -1.0 / len(bottom)
        targets[exec_pos] = w.to_numpy()
        lab = pd.Series(np.nan, index=prices.columns)
        # Store labels in the *signal's* orientation: 1 = lowest raw signal value.
        lab[q.index] = q if cfg.direction == 1 else cfg.n_quantiles + 1 - q
        labels[exec_pos] = lab.to_numpy()
        used_dates.append(dates[pos])
        n_ranked.append(len(values))
        pos += cfg.rebalance_every

    if not used_dates:
        raise ValueError(
            "no rebalance date had enough rankable stocks; check warm-up, universe and dates"
        )

    target_df = pd.DataFrame(targets, index=dates, columns=prices.columns)
    held = target_df.ffill().shift(1)  # weights set at close t-1 are held during day t
    label_df = pd.DataFrame(labels, index=dates, columns=prices.columns).ffill().shift(1)

    first_exec = int(np.where(~np.isnan(targets).all(axis=1))[0][0])
    active = slice(first_exec + 1, hi)
    held = held.iloc[active].fillna(0.0)
    rets = returns.iloc[active]
    # A held stock with a missing return (suspension, delisting) contributes 0 that day —
    # i.e. it is treated as cash rather than dropped, which would re-weight the portfolio.
    gross = (held * rets.fillna(0.0)).sum(axis=1).rename("gross")

    # Turnover and costs on execution dates.
    executed = target_df.dropna(how="all")
    prev = executed.shift(1).fillna(0.0)
    delta = executed - prev
    buys = delta.clip(lower=0).sum(axis=1)
    sells = (-delta).clip(lower=0).sum(axis=1)
    model = cfg.cost_model
    cost_on_exec = buys * model.buy_rate + sells * model.sell_rate
    costs = pd.Series(0.0, index=gross.index, name="costs")
    turnover = pd.Series(0.0, index=gross.index, name="turnover")
    # Costs are paid at the execution close; the first execution day precedes the active
    # window, so its cost is charged on the first active day.
    for d, c in cost_on_exec.items():
        key = d if d in costs.index else gross.index[0]
        costs[key] += c
        turnover[key] += (buys[d] + sells[d]) / 2

    lab_active = label_df.iloc[active]
    qrets = {}
    for qn in range(1, cfg.n_quantiles + 1):
        mask = lab_active == qn
        qrets[qn] = rets.where(mask).mean(axis=1)
    quantile_returns = pd.DataFrame(qrets).fillna(0.0)
    # Equal-weight return of every stock that was ranked: the fair benchmark for a
    # long-only quantile portfolio (same universe, same dates, no selection).
    benchmark = rets.where(lab_active.notna()).mean(axis=1).fillna(0.0).rename("benchmark")

    return BacktestResult(
        gross_returns=gross,
        costs=costs,
        quantile_returns=quantile_returns,
        benchmark_returns=benchmark,
        weights=held,
        turnover=turnover,
        rebalance_dates=pd.DatetimeIndex(used_dates),
        n_ranked=pd.Series(n_ranked, index=pd.DatetimeIndex(used_dates), name="n_ranked"),
        config=cfg,
    )
