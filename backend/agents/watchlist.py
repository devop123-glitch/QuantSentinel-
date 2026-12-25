"""Watchlist: re-test previously *supported* claims on the latest data and flag weakening.

A claim that was supported last year can stop being true. After each daily ingestion this job
re-runs the stored spec of every supported hypothesis — deterministically, with no LLM — and
records whether the evidence still holds.

A claim is flagged as **weakened** if either
- it would no longer be "supported" today (same verdict rules, BH-adjusted against the current
  ledger with this claim's old p-value replaced by the new one), or
- its test statistic has shrunk by more than 25% since it was first supported.

Re-checks are monitoring, not new discoveries, so they do not add entries to the FDR ledger.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.agents.module_c_graph import run_stock_test
from backend.data_layer.market_data import MarketDataProvider, UniverseUnavailable
from backend.data_layer.stock_context import StockContextProvider, StockUnavailable
from backend.db.research_store import ResearchStore
from backend.engine.backtest import BacktestConfig
from backend.engine.multiple_testing import benjamini_hochberg
from backend.engine.pipeline import evaluate_signal_hypothesis
from backend.engine.verdict_rules import (
    Verdict,
    decide_coefficient,
    decide_event_study,
    decide_strategy,
)

log = logging.getLogger(__name__)
STAT_SHRINK_LIMIT = 0.75


@dataclass
class WatchResult:
    hypothesis_id: int
    module: str
    symbol: str | None
    claim: str
    verdict_now: str
    weakened: bool
    reason: str
    stat_then: float | None
    stat_now: float | None
    raw_p_then: float | None
    raw_p_now: float | None
    adjusted_p_now: float | None
    data_through: str | None


def _adjusted_p(new_p: float, hypothesis_id: int, ledger: list[dict[str, Any]]) -> float:
    """BH-adjusted p of ``new_p`` within the current ledger, replacing this claim's old entry."""
    ps = [e["p_value"] for e in ledger if e["hypothesis_id"] != hypothesis_id]
    return float(benjamini_hochberg([*ps, new_p])[-1])


def _recheck_strategy(
    hyp: dict[str, Any], market: MarketDataProvider, ledger: list[dict[str, Any]], seed: int
) -> tuple[str, float | None, float | None, float | None, str]:
    r = hyp["results"]["spec"]  # the resolved spec that was actually run
    data = market.load_universe(r["universe"])
    config = BacktestConfig(
        n_quantiles=r["n_quantiles"],
        long_short=r["long_short"],
        direction=1 if r["direction"] > 0 else -1,
        rebalance_every=r["rebalance_every"],
        min_assets=r["min_assets"],
    )
    ev = evaluate_signal_hypothesis(
        data.signal_inputs(),
        r["signal_name"],
        r["signal_params"],
        config,
        universe=data.membership,
        vix=data.vix,
        start=pd.Timestamp(r["start"]),
        end=None,
        n_boot=200,
        seed=seed,
    )
    adj = _adjusted_p(ev.primary_p, hyp["id"], ledger)
    verdict = decide_strategy(ev.evidence(adj)).verdict.value
    return verdict, ev.results["primary_test"]["t_stat"], ev.primary_p, adj, str(data.data_end)


def _recheck_stock_claim(
    hyp: dict[str, Any], stocks: StockContextProvider, ledger: list[dict[str, Any]], seed: int
) -> tuple[str, float | None, float | None, float | None, str]:
    spec = hyp["spec"]
    ctx = stocks.load(hyp["symbol"])
    ev = run_stock_test(ctx, spec["test_type"], spec["parameters"], seed=seed, n_placebo=1000)
    sign = 1 if spec["expected_direction"] == "positive" else -1
    adj = _adjusted_p(ev.primary_p, hyp["id"], ledger) if ev.primary_p is not None else 1.0
    e = ev.evidence
    if ev.kind == "event":
        verdict = decide_event_study(
            expected_sign=sign,
            n_events=e["n_events"],
            adjusted_p=adj,
            mean_car=e["mean_car"],
            placebo_p=e["placebo_p"] if e["placebo_p"] is not None else 1.0,
        ).verdict.value
        stat = ev.results.get("bmp_t")
    else:
        verdict = decide_coefficient(
            expected_sign=sign,
            estimate=e["estimate"],
            null_value=e["null_value"],
            adjusted_p=adj,
            n_obs=e["n_obs"],
        ).verdict.value
        stat = ev.results.get("t_stat")
    return verdict, stat, ev.primary_p, adj, ctx.data_through


def _stat_then(hyp: dict[str, Any]) -> float | None:
    res = hyp.get("results") or {}
    if hyp["module"] == "A":
        return (res.get("primary_test") or {}).get("t_stat")
    return res.get("bmp_t") if res.get("test_type") == "event_study" else res.get("t_stat")


def run_watchlist(
    store: ResearchStore,
    market: MarketDataProvider,
    stocks: StockContextProvider,
    *,
    seed: int = 0,
    limit: int = 500,
) -> list[WatchResult]:
    """Re-test every supported hypothesis; persist and return the outcomes."""
    ledger = store.ledger_entries()
    out: list[WatchResult] = []
    for summary in store.list_hypotheses(limit=limit):
        if (summary.get("verdict") or {}).get("verdict") != Verdict.SUPPORTED.value:
            continue
        hyp = store.get_hypothesis(summary["id"])
        if hyp is None or not hyp.get("results") or not hyp.get("spec"):
            continue
        then = _stat_then(hyp)
        try:
            if hyp["module"] == "A":
                verdict, now, raw_p, adj, through = _recheck_strategy(hyp, market, ledger, seed)
            elif hyp["module"] == "C":
                verdict, now, raw_p, adj, through = _recheck_stock_claim(hyp, stocks, ledger, seed)
            else:
                continue
        except (UniverseUnavailable, StockUnavailable, ValueError, KeyError) as exc:
            log.warning("watchlist: could not re-test hypothesis %s: %s", hyp["id"], exc)
            continue
        if verdict != Verdict.SUPPORTED.value:
            weakened, reason = True, f"would now be '{verdict}' with the latest data and ledger"
        elif (
            then is not None
            and now is not None
            and np.isfinite(then)
            and np.isfinite(now)
            and abs(now) < STAT_SHRINK_LIMIT * abs(then)
        ):
            weakened, reason = True, "still supported, but the test statistic shrank by over 25%"
        else:
            weakened, reason = False, "evidence holds on the latest data"
        result = WatchResult(
            hypothesis_id=hyp["id"],
            module=hyp["module"],
            symbol=hyp.get("symbol"),
            claim=hyp["raw_claim"],
            verdict_now=verdict,
            weakened=weakened,
            reason=reason,
            stat_then=then,
            stat_now=now,
            raw_p_then=(hyp.get("verdict") or {}).get("raw_p"),
            raw_p_now=raw_p,
            adjusted_p_now=adj,
            data_through=through,
        )
        detail = {
            k: v
            for k, v in asdict(result).items()
            if k not in {"hypothesis_id", "verdict_now", "weakened"}
        }
        store.save_watch_check(hyp["id"], verdict, weakened, detail)
        out.append(result)
    log.info(
        "watchlist: re-tested %d supported claims, %d weakened",
        len(out),
        sum(r.weakened for r in out),
    )
    return out
