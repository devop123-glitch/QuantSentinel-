from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.agents.llm_provider import FakeProvider
from backend.api.container import build_test_container
from backend.api.main import create_app
from backend.core.config import get_settings
from tests.critic.strategies import CLEAN_MOMENTUM, LOOKAHEAD_SHIFT

KEY = {"X-API-Key": get_settings().api_key.get_secret_value()}


def _llm() -> FakeProvider:
    def responder(system: str, prompt: str, schema: dict[str, Any] | None) -> str:
        if schema is None:
            return "The test was run on the stock's own history."
        if schema.get("title") == "CodeReview":
            return json.dumps({"findings": []})
        if schema.get("title") == "ProposedClaims":
            return json.dumps({"claims": []})
        return json.dumps(
            {
                "symbol": "TCS",
                "test_type": "rolling_beta",
                "parameters": {"window": 252, "null_value": 1},
                "expected_direction": "negative",
                "claim_text": "TCS has a market beta below 1.",
            }
        )

    return FakeProvider(responder)


class FakeStockApi:
    def search(self, q: str, limit: int = 20) -> list[dict[str, Any]]:
        return (
            [
                {
                    "symbol": "TCS",
                    "name": "Tata Consultancy Services",
                    "industry": "IT",
                    "sector": "NIFTY IT",
                }
            ]
            if "TCS".startswith(q.upper()) or not q
            else []
        )

    def profile(self, symbol: str, years: float = 5.0) -> dict[str, Any] | None:
        if symbol.upper() != "TCS":
            return None
        return {
            "symbol": "TCS",
            "name": "Tata Consultancy Services",
            "prices": [],
            "earnings": [],
            "news": [],
            "index_memberships": ["NIFTY 50"],
            "data_through": "2026-11-11",
        }


@pytest.fixture
def client() -> Iterator[TestClient]:
    container = build_test_container(_llm(), stock_api=FakeStockApi())
    with TestClient(create_app(container)) as c:
        yield c


def test_strategy_upload_runs_the_critic_and_stores_a_report(client: TestClient) -> None:
    resp = client.post(
        "/strategies",
        headers=KEY,
        json={"name": "lookahead demo", "code": LOOKAHEAD_SHIFT, "universe": "SYNTHETIC_NOISE"},
    )
    assert resp.status_code == 202
    status = client.get(f"/runs/{resp.json()['run_id']}/status", headers=KEY).json()
    assert status["status"] == "completed"
    assert status["module"] == "B"
    nodes = [e["node"] for e in status["events"]]
    assert nodes == [
        "ingest_code",
        "static_scan",
        "sandbox_run",
        "canary_tests",
        "overfit_analysis",
        "llm_review",
        "verify_llm_claims",
        "rescore",
        "persist",
    ]
    assert status["result"]["trust_score"] <= 55

    strategy = client.get(f"/strategies/{status['result_id']}", headers=KEY).json()
    assert strategy["scores"]["original_sharpe"] > 5
    assert any(f["rule"] == "negative_shift" and f["line_no"] == 5 for f in strategy["findings"])
    assert {c["name"] for c in strategy["report"]["canaries"]} >= {
        "future_scramble",
        "lag",
        "noise",
    }
    assert strategy["report"]["chart"]["dates"]
    assert "investment advice" in strategy["disclaimer"]
    assert client.get("/strategies", headers=KEY).json()[0]["name"] == "lookahead demo"


def test_strategy_validation(client: TestClient) -> None:
    assert client.post("/strategies", json={"code": CLEAN_MOMENTUM}).status_code == 401
    short = client.post("/strategies", headers=KEY, json={"code": "x = 1"})
    assert short.status_code == 422
    bad = client.post(
        "/strategies", headers=KEY, json={"code": CLEAN_MOMENTUM, "universe": "NASDAQ 100"}
    )
    assert bad.status_code == 400
    assert "unknown universe" in bad.json()["error"]["message"]
    assert client.get("/strategies/999", headers=KEY).status_code == 404


def test_stock_search_and_profile(client: TestClient) -> None:
    hits = client.get("/stocks/search", params={"q": "tc"}, headers=KEY).json()
    assert hits[0]["symbol"] == "TCS"
    prof = client.get("/stocks/tcs", headers=KEY).json()
    assert prof["symbol"] == "TCS"
    assert "disclaimer" in prof
    assert client.get("/stocks/NOPE", headers=KEY).status_code == 404
    assert client.get("/stocks/search", params={"q": "tc"}).status_code == 401


def test_stock_lens_run_returns_a_report_card(client: TestClient) -> None:
    resp = client.post(
        "/stocks/TCS/lens",
        headers=KEY,
        json={"claims": ["TCS is a defensive stock"], "use_news": False, "use_templates": True},
    )
    assert resp.status_code == 202
    status = client.get(f"/runs/{resp.json()['run_id']}/status", headers=KEY).json()
    assert status["status"] == "completed"
    report = status["result"]["report"]
    assert report["symbol"] == "TCS"
    assert report["n_claims"] == 7  # one user claim + six templates
    assert report["data_freshness"]
    user_claim = next(c for c in report["claims"] if c["source"] == "user")
    assert user_claim["verdict"] == "supported"

    # Each claim is retrievable with its chart data, and listed under the stock.
    hyp = client.get(f"/hypotheses/{user_claim['hypothesis_id']}", headers=KEY).json()
    assert hyp["module"] == "C"
    assert hyp["results"]["rolling_path"]
    reports = client.get("/stocks/TCS/reports", headers=KEY).json()
    assert len(reports) == 7
    # All seven tests entered the shared FDR ledger.
    assert client.get("/history/ledger", headers=KEY).json()["n_tested"] == 7


def test_lens_rejects_too_many_claims(client: TestClient) -> None:
    resp = client.post("/stocks/TCS/lens", headers=KEY, json={"claims": ["c"] * 6})
    assert resp.status_code == 422
