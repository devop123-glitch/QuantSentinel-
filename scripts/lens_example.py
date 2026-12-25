"""Run the Stock Lens templates on real data for one stock, without an LLM.

    uv run python scripts/lens_example.py TCS

Uses the deterministic template claims only (no formalisation, no prose), so it shows exactly
what the statistical engine concludes. With an LLM configured, the API adds user/news claims
and explanations on top of the same tests.
"""

from __future__ import annotations

import sys

import pandas as pd

from backend.agents.module_c_graph import run_stock_test
from backend.agents.stock_audit import template_claims
from backend.core.db import get_engine, get_sessionmaker
from backend.data_layer.stock_context import DbStockContext
from backend.engine.multiple_testing import adjusted_p_with_ledger
from backend.engine.verdict_rules import decide_coefficient, decide_event_study


def main(symbol: str) -> None:
    ctx = DbStockContext(get_sessionmaker(), refresh_news=True).load(symbol)
    summary = ctx.summary()
    print(
        {
            k: summary[k]
            for k in (
                "symbol",
                "name",
                "industry",
                "sector_index",
                "data_from",
                "data_through",
                "n_earnings_events",
                "n_news_headlines",
            )
        }
    )
    for n in ctx.news[:5]:
        print("  news:", n["published_at"], "|", n["headline"][:90])
    ledger: list[float] = []
    rows = []
    for text, spec in template_claims(ctx):
        ev = run_stock_test(ctx, spec["test_type"], spec["parameters"], seed=0, n_placebo=2000)
        sign = 1 if spec["expected_direction"] == "positive" else -1
        adj = float("nan")
        if ev.primary_p is not None:
            adj, _ = adjusted_p_with_ledger(ev.primary_p, ledger)
            ledger.append(ev.primary_p)
        if ev.kind == "event":
            e = ev.evidence
            out = decide_event_study(
                expected_sign=sign,
                n_events=e["n_events"],
                adjusted_p=adj,
                mean_car=e["mean_car"],
                placebo_p=e["placebo_p"] or 1.0,
            )
            stat = f"n={e['n_events']} meanCAR={e['mean_car']:+.4f} placebo_p={e['placebo_p']}"
        else:
            e = ev.evidence
            out = decide_coefficient(
                expected_sign=sign,
                estimate=e["estimate"],
                null_value=e["null_value"],
                adjusted_p=adj,
                n_obs=e["n_obs"],
            )
            stat = f"coef={e['estimate']:+.4f} (H0: {e['null_value']:g}) n={e['n_obs']}"
        rows.append(
            {
                "claim": text[:68],
                "verdict": out.verdict.value,
                "raw_p": None if ev.primary_p is None else round(ev.primary_p, 4),
                "adj_p": round(adj, 4),
                "evidence": stat,
            }
        )
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(pd.DataFrame(rows).to_string())
    get_engine().dispose()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "TCS")
