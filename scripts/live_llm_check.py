"""End-to-end check with a real language model: free-text claims through all three modules.

    uv run python scripts/live_llm_check.py                 # all three modules
    uv run python scripts/live_llm_check.py --modules B C   # only some (saves API quota)

Needs a running stack (API on :8000) and a reachable LLM. It prints, for each run, the spec the
model produced, the deterministic verdict, whether the explanation passed the grounding check,
and the explanation itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

from backend.core.config import REPO_ROOT, get_settings

API = "http://localhost:8000"
UI = "http://localhost:5173"
HEADERS = {"X-API-Key": get_settings().api_key.get_secret_value()}

CLAIMS = [
    "In the simulated momentum market, stocks that did well over the past year keep outperforming",
    "Low-volatility NIFTY 50 stocks beat high-volatility ones over the next month",
    "Stocks go up when the vibes are good",  # too vague: should ask for clarification
]
CLARIFICATION = "I mean NIFTY 50 stocks trading close to their 52-week high outperform next month"

STRATEGY = '''import pandas as pd


def generate_signals(prices: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Buy the stocks that are cheapest relative to their own history."""
    returns = prices.pct_change()
    # Standardise each stock using its mean and volatility.
    zscore = (prices - prices.mean()) / prices.std()
    smooth = zscore.rolling(window).mean()
    ranks = smooth.rank(axis=1, pct=True)
    return (ranks <= 0.2).astype(float)


def backtest(prices: pd.DataFrame) -> pd.Series:
    weights = generate_signals(prices)
    weights = weights.div(weights.sum(axis=1), axis=0).fillna(0.0)
    returns = prices.pct_change()
    return (weights * returns).sum(axis=1)
'''


def wait(client: httpx.Client, run_id: str, timeout: float = 900) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/runs/{run_id}/status").json()
        if run["status"] != "running":
            return run
        time.sleep(3)
    raise TimeoutError(run_id)


def show_hypothesis(client: httpx.Client, hyp_id: int) -> None:
    h = client.get(f"/hypotheses/{hyp_id}").json()
    spec = h.get("spec") or {}
    print(
        "   spec:",
        json.dumps(
            {
                k: spec.get(k)
                for k in (
                    "universe",
                    "signal",
                    "portfolio",
                    "holding_period_days",
                    "expected_direction",
                )
            }
        ),
    )
    if spec.get("assumptions"):
        print("   assumptions:", spec["assumptions"])
    if h.get("verdict"):
        v = h["verdict"]
        print(
            f"   verdict: {v['verdict']}  raw p={v['raw_p']:.4g}  adjusted p={v['adjusted_p']:.4g}"
        )
    print(
        "   explanation (grounding check passed):"
        if h.get("explanation")
        else "   explanation: none shown"
    )
    if h.get("explanation"):
        print("   | " + h["explanation"].replace("\n", "\n   | "))


def main() -> int:
    parser = argparse.ArgumentParser(description="Live LLM check of the three modules")
    parser.add_argument(
        "--modules",
        nargs="+",
        choices=["A", "B", "C"],
        default=["A", "B", "C"],
        help="which modules to run (a free-tier API key has a small daily quota)",
    )
    modules = set(parser.parse_args().modules)
    links_path = REPO_ROOT / ".local" / "live_links.json"
    # Keep the links of modules that are not re-run this time.
    links: dict[str, str] = json.loads(links_path.read_text()) if links_path.exists() else {}
    with httpx.Client(base_url=API, headers=HEADERS, timeout=120) as client:
        meta = client.get("/meta").json()
        print("LLM:", meta["llm"])
        if "A" in modules:
            check_verifier(client, links)
        if "B" in modules:
            check_critic(client, links)
        if "C" in modules:
            check_lens(client, links)

    links_path.parent.mkdir(exist_ok=True)
    links_path.write_text(json.dumps(links, indent=1))
    print("\nLinks:", json.dumps(links, indent=1))
    return 0


def check_verifier(client: httpx.Client, links: dict[str, str]) -> None:
    """Module A: free-text claims (no spec supplied)."""
    for i, claim in enumerate(CLAIMS, 1):
        print(f"\n[A{i}] {claim}")
        run = wait(client, client.post("/hypotheses", json={"claim": claim}).json()["run_id"])
        if run["status"] == "awaiting_clarification":
            print("   model asks:", run["question"])
            print("   answer   :", CLARIFICATION)
            client.post(f"/hypotheses/{run['id']}/clarify", json={"answer": CLARIFICATION})
            run = wait(client, run["id"])
        print("   status:", run["status"], "|", run.get("error") or "")
        if run.get("result_id"):
            show_hypothesis(client, run["result_id"])
        links[f"A{i}"] = f"{UI}/verify?run={run['id']}"


def check_critic(client: httpx.Client, links: dict[str, str]) -> None:
    """Module B: a strategy with a bug no static rule covers, plus the LLM reviewer."""
    print("\n[B] strategy with a whole-history z-score (no static rule for it)")
    run = wait(
        client,
        client.post(
            "/strategies",
            json={
                "name": "cheap versus own history",
                "code": STRATEGY,
                "universe": "NIFTY 50",
                "use_llm_review": True,
            },
        ).json()["run_id"],
    )
    print("   status:", run["status"], "| result:", json.dumps(run.get("result")))
    if run.get("result_id"):
        s = client.get(f"/strategies/{run['result_id']}").json()
        for f in s["findings"]:
            tag = "confirmed" if f["confirmed"] else "UNVERIFIED"
            print(
                f"   - [{f['detector']:6}] {f['finding_type']:<17} line {f['line_no']} "
                f"{tag}: {(f['message'] or '')[:110]}"
            )
    links["B"] = f"{UI}/critic?run={run['id']}"


def check_lens(client: httpx.Client, links: dict[str, str]) -> None:
    """Module C: a user claim, the news agent and the standard checks."""
    print("\n[C] Stock Lens on TCS: a user claim, headline-suggested claims, standard checks")
    run = wait(
        client,
        client.post(
            "/stocks/TCS/lens",
            json={
                "claims": ["TCS is a defensive stock that moves less than the market"],
                "use_news": True,
                "use_templates": True,
            },
        ).json()["run_id"],
    )
    print("   status:", run["status"], "|", run.get("error") or "")
    report = (run.get("result") or {}).get("report") or {}
    for c in report.get("claims", []):
        prose = "prose ok" if c["explanation"] else "no prose"
        print(f"   - [{c['source']:8}] {c['verdict']!s:<12} {prose:8} {c['claim'][:88]}")
        for p in c["problems"]:
            print(f"       problem: {p[:120]}")
    first = next((c for c in report.get("claims", []) if c["explanation"]), None)
    if first:
        print("   sample explanation:\n   | " + first["explanation"].replace("\n", "\n   | "))
    links["C"] = f"{UI}/lens/TCS?run={run['id']}"


if __name__ == "__main__":
    sys.exit(main())
