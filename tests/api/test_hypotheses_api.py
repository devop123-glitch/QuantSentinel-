from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api.container import Container, build_test_container
from backend.api.main import create_app
from backend.core.config import get_settings
from tests.agents.helpers import MOMENTUM_SPEC, scripted_llm

KEY = {"X-API-Key": get_settings().api_key.get_secret_value()}
VAGUE = {"needs_clarification": True, "clarification_question": "Which signal do you mean?"}


def _client(specs: Any) -> Iterator[tuple[TestClient, Container]]:
    container = build_test_container(scripted_llm(specs))
    with TestClient(create_app(container)) as c:
        yield c, container


@pytest.fixture
def api() -> Iterator[tuple[TestClient, Container]]:
    yield from _client(lambda _prompt: MOMENTUM_SPEC)


def test_all_endpoints_require_the_api_key(api: tuple[TestClient, Container]) -> None:
    client, _ = api
    for method, path in [
        ("get", "/meta"),
        ("get", "/runs"),
        ("get", "/history/ledger"),
        ("get", "/data/freshness"),
        ("get", "/hypotheses/1"),
    ]:
        resp = getattr(client, method)(path)
        assert resp.status_code == 401, path
        assert resp.json()["error"]["code"] == "unauthorized"
    assert client.post("/hypotheses", json={"claim": "momentum works"}).status_code == 401
    assert client.get("/meta", headers={"X-API-Key": "wrong"}).status_code == 401


def test_validation_errors_use_the_common_error_shape(api: tuple[TestClient, Container]) -> None:
    client, _ = api
    resp = client.post("/hypotheses", json={"claim": "x"}, headers=KEY)
    assert resp.status_code == 422
    err = resp.json()["error"]
    assert err["code"] == "validation_error"
    assert err["details"][0]["field"] == "body.claim"
    assert client.get("/hypotheses/999", headers=KEY).json()["error"]["code"] == "not_found"
    assert client.get("/runs/nope/status", headers=KEY).status_code == 404


def test_full_run_over_http(api: tuple[TestClient, Container]) -> None:
    client, _ = api
    resp = client.post("/hypotheses", json={"claim": "Past winners keep winning"}, headers=KEY)
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]

    status = client.get(f"/runs/{run_id}/status", headers=KEY).json()
    assert status["status"] == "completed"
    assert status["result"]["verdict"] == "supported"
    nodes = [e["node"] for e in status["events"]]
    assert nodes == [
        "formalize",
        "audit_spec",
        "run_tests",
        "apply_verdict",
        "explain",
        "grounding_check",
        "persist",
    ]

    hyp = client.get(f"/hypotheses/{status['result_id']}", headers=KEY).json()
    assert hyp["verdict"]["verdict"] == "supported"
    assert hyp["spec"]["signal"]["name"] == "momentum"
    assert hyp["results"]["primary_test"]["p_value"] < 0.05
    assert hyp["results"]["chart"]["dates"]
    assert "investment advice" in hyp["disclaimer"]
    assert hyp["explanation"]

    ledger = client.get("/history/ledger", headers=KEY).json()
    assert ledger["n_tested"] == 1
    assert ledger["entries"][0]["adjusted_p_now"] == ledger["entries"][0]["p_value"]
    assert len(client.get("/hypotheses", headers=KEY).json()) == 1
    assert client.get("/runs", headers=KEY).json()[0]["id"] == run_id


def test_clarification_round_trip_over_http() -> None:
    for client, _ in _client([VAGUE, MOMENTUM_SPEC]):
        run_id = client.post(
            "/hypotheses", json={"claim": "Good stocks go up"}, headers=KEY
        ).json()["run_id"]
        status = client.get(f"/runs/{run_id}/status", headers=KEY).json()
        assert status["status"] == "awaiting_clarification"
        assert status["question"] == "Which signal do you mean?"
        assert status["result"] is None

        resp = client.post(
            f"/hypotheses/{run_id}/clarify", json={"answer": "12-month momentum"}, headers=KEY
        )
        assert resp.status_code == 202
        done = client.get(f"/runs/{run_id}/status", headers=KEY).json()
        assert done["status"] == "completed"
        # A finished run cannot be "clarified" again.
        again = client.post(f"/hypotheses/{run_id}/clarify", json={"answer": "x"}, headers=KEY)
        assert again.status_code == 409
        assert (
            client.post(
                "/hypotheses/unknown/clarify", json={"answer": "x"}, headers=KEY
            ).status_code
            == 404
        )


def test_failed_run_reports_a_clean_error() -> None:
    bad = {**MOMENTUM_SPEC, "end_date": "2099-01-01"}
    for client, _ in _client(lambda _prompt: bad):
        run_id = client.post(
            "/hypotheses", json={"claim": "Momentum works next century"}, headers=KEY
        ).json()["run_id"]
        status = client.get(f"/runs/{run_id}/status", headers=KEY).json()
        assert status["status"] == "failed"
        assert "future data" in status["error"]
        assert client.get("/history/ledger", headers=KEY).json()["n_tested"] == 0


def test_meta_lists_whitelist_and_universes(api: tuple[TestClient, Container]) -> None:
    client, _ = api
    meta = client.get("/meta", headers=KEY).json()
    assert {s["name"] for s in meta["signals"]} >= {"momentum", "volatility", "beta"}
    assert "SYNTHETIC_NOISE" in meta["universes"]
    assert meta["llm"] == {"provider": "fake", "model": "fake-model", "available": True}


def test_user_supplied_spec_skips_the_llm_but_not_the_audit() -> None:
    """Expert path: with a spec in the request no LLM is needed to formalise the claim. The
    spec is still audited, and an invalid one fails cleanly instead of being 'repaired'."""
    from backend.agents.llm_provider import FakeProvider, LLMError

    def offline(system: str, prompt: str, schema: Any) -> str:
        raise LLMError("no model available")

    container = build_test_container(FakeProvider(offline, max_transport_retries=0))
    with TestClient(create_app(container)) as client:
        body = {"claim": "Past winners keep winning", "spec": MOMENTUM_SPEC}
        run_id = client.post("/hypotheses", json=body, headers=KEY).json()["run_id"]
        status = client.get(f"/runs/{run_id}/status", headers=KEY).json()
        assert status["status"] == "completed"
        assert status["result"]["verdict"] == "supported"
        assert status["result"]["has_explanation"] is False  # the offline model wrote nothing
        hyp = client.get(f"/hypotheses/{status['result_id']}", headers=KEY).json()
        assert hyp["explanation"] is None
        assert hyp["verdict"]["verdict"] == "supported"

        bad = {
            "claim": "Momentum in the future",
            "spec": {**MOMENTUM_SPEC, "end_date": "2099-01-01"},
        }
        run_id = client.post("/hypotheses", json=bad, headers=KEY).json()["run_id"]
        failed = client.get(f"/runs/{run_id}/status", headers=KEY).json()
        assert failed["status"] == "failed"
        assert failed["error"].startswith("The specification is not valid")
        assert "future data" in failed["error"]

        # Unknown signals never get past request validation.
        junk = {
            "claim": "Monday effect exists",
            "spec": {**MOMENTUM_SPEC, "signal": {"name": "weekday"}},
        }
        assert client.post("/hypotheses", json=junk, headers=KEY).status_code == 422
