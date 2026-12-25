"""Smoke test of the real-data path (no LLM): run the full test battery on NIFTY 50.

uv run python scripts/smoke_real_data.py
"""

from __future__ import annotations

import json

import pandas as pd

from backend.agents.audit import audit_hypothesis_spec
from backend.agents.schemas import HypothesisSpec
from backend.core.db import get_engine, get_sessionmaker
from backend.data_layer.market_data import DbMarketData
from backend.engine.backtest import BacktestConfig
from backend.engine.pipeline import evaluate_signal_hypothesis
from backend.engine.verdict_rules import decide_strategy

CLAIMS = [
    ("momentum", "positive", {}),
    ("short_term_reversal", "negative", {}),
    ("volatility", "negative", {}),
    ("beta", "negative", {}),
    ("distance_from_52w_high", "positive", {}),
    ("size_proxy", "negative", {}),
    ("earnings_surprise", "positive", {}),
]


def main() -> None:
    data = DbMarketData(get_sessionmaker()).load_universe("NIFTY 50")
    print(json.dumps(data.describe(), indent=1))
    rows = []
    for signal, direction, params in CLAIMS:
        spec = HypothesisSpec.model_validate(
            {
                "universe": "NIFTY 50",
                "signal": {"name": signal, "params": params},
                "expected_direction": direction,
            }
        )
        audit = audit_hypothesis_spec(spec, data)
        if not audit.ok:
            rows.append({"signal": signal, "verdict": "AUDIT FAILED", "detail": audit.errors})
            continue
        r = audit.resolved
        assert r is not None
        ev = evaluate_signal_hypothesis(
            data.signal_inputs(),
            r.signal_name,
            r.signal_params,
            BacktestConfig(
                n_quantiles=r.n_quantiles,
                direction=1 if r.direction > 0 else -1,
                rebalance_every=r.rebalance_every,
                min_assets=r.min_assets,
            ),
            universe=data.membership,
            vix=data.vix,
            start=pd.Timestamp(r.start),
            end=pd.Timestamp(r.end),
            n_boot=500,
        )
        outcome = decide_strategy(ev.evidence(ev.primary_p))
        p = ev.results["primary_test"]
        rows.append(
            {
                "signal": signal,
                "claimed": direction,
                "start": ev.results["sample"]["start"],
                "ann_ret": round(p["ann_mean_return"], 4),
                "t": round(p["t_stat"], 2),
                "p": round(p["p_value"], 4),
                "sharpe": round(ev.results["sharpe_ratio"], 2),
                "n_ranked": round(ev.results["sample"]["avg_stocks_ranked"], 1),
                "verdict": outcome.verdict.value,
                "failed": [x.code for x in outcome.reasons if not x.passed],
            }
        )
    print(pd.DataFrame(rows).to_string())
    get_engine().dispose()


if __name__ == "__main__":
    main()
