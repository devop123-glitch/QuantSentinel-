"""Start one run per module against a running stack and print links to the results.

    uv run python scripts/demo_runs.py            # API on :8000, frontend on :5173

Works without a language model: the hypothesis is submitted with an explicit spec, the
strategy review skips the LLM reviewer, and the Stock Lens uses its standard checks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

from backend.core.config import REPO_ROOT, get_settings

API = "http://localhost:8000"
UI = "http://localhost:5173"
HEADERS = {"X-API-Key": get_settings().api_key.get_secret_value()}

STRATEGY = '''import pandas as pd

# Variants that were tried while developing the strategy.
PARAM_GRID = {"lookback": [21, 42, 63, 126, 189, 252], "top": [0.7, 0.8, 0.9]}


def generate_signals(prices: pd.DataFrame, lookback: int = 126, top: float = 0.8) -> pd.DataFrame:
    """Return target weights per date. Row t may only use data up to the close of t."""
    momentum = prices / prices.shift(lookback) - 1
    # BUG (for demonstration): this adds next week's return to the signal.
    momentum = momentum + prices.shift(-5) / prices - 1
    ranks = momentum.rank(axis=1, pct=True)
    return (ranks >= top).astype(float)
'''


def wait(client: httpx.Client, run_id: str, timeout: float = 600) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/runs/{run_id}/status").json()
        if run["status"] != "running":
            return run
        time.sleep(2)
    raise TimeoutError(run_id)


def main() -> None:
    out: dict[str, dict] = {}
    with httpx.Client(base_url=API, headers=HEADERS, timeout=60) as client:
        jobs = {
            "A": client.post(
                "/hypotheses",
                json={
                    "claim": "High-momentum NIFTY 50 stocks outperform over the next month",
                    "spec": {
                        "universe": "NIFTY 50",
                        "signal": {"name": "momentum", "params": {}},
                        "expected_direction": "positive",
                        "holding_period_days": 21,
                    },
                },
            ),
            "A_planted": client.post(
                "/hypotheses",
                json={
                    "claim": "In the simulated momentum market, past winners keep winning",
                    "spec": {
                        "universe": "SYNTHETIC_MOMENTUM",
                        "signal": {"name": "momentum", "params": {}},
                        "expected_direction": "positive",
                        "holding_period_days": 21,
                    },
                },
            ),
            "B": client.post(
                "/strategies",
                json={
                    "name": "momentum with a lookahead bug",
                    "code": STRATEGY,
                    "universe": "NIFTY 50",
                    "use_llm_review": False,
                },
            ),
            "C": client.post(
                "/stocks/TCS/lens",
                json={
                    "claims": [],
                    "use_news": False,
                    "use_templates": True,
                },
            ),
        }
        for key, resp in jobs.items():
            resp.raise_for_status()
            run = wait(client, resp.json()["run_id"])
            out[key] = {
                "run_id": run["id"],
                "status": run["status"],
                "error": run["error"],
                "result": {k: v for k, v in (run["result"] or {}).items() if k != "report"},
            }
            print(key, run["status"], json.dumps(out[key]["result"])[:300], run["error"] or "")
    links = {
        "A": f"{UI}/verify?run={out['A']['run_id']}",
        "A_planted": f"{UI}/verify?run={out['A_planted']['run_id']}",
        "B": f"{UI}/critic?run={out['B']['run_id']}",
        "C": f"{UI}/lens/TCS?run={out['C']['run_id']}",
    }
    for key, link in links.items():
        print(f"{key}: {link}")
    Path(REPO_ROOT / ".local" / "demo_links.json").write_text(json.dumps(links, indent=1))
    if any(v["status"] != "completed" for v in out.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
