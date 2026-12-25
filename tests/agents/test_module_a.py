from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from backend.agents.audit import audit_hypothesis_spec
from backend.agents.module_a_graph import ModuleADeps, build_module_a_graph
from backend.agents.schemas import HypothesisSpec
from backend.data_layer.market_data import SyntheticMarketData
from backend.db.research_store import MemoryResearchStore
from tests.agents.helpers import GOOD_PROSE, MOMENTUM_SPEC, scripted_llm

MARKET = SyntheticMarketData(seed=0, n_days=1800, n_assets=40)


def _run(
    llm: Any, claim: str = "Past winners keep winning", store: MemoryResearchStore | None = None
):
    store = store or MemoryResearchStore()
    deps = ModuleADeps(llm=llm, market=MARKET, store=store, n_boot=100)
    graph = build_module_a_graph(deps, InMemorySaver())
    cfg: Any = {"configurable": {"thread_id": "t1"}}
    out = graph.invoke({"claim": claim, "run_id": "t1"}, cfg)
    return graph, cfg, out, store


def test_planted_momentum_is_supported_end_to_end() -> None:
    _, _, out, store = _run(scripted_llm([MOMENTUM_SPEC]))
    assert out["status"] == "completed"
    assert out["verdict"]["verdict"] == "supported"
    assert out["explanation"] == GOOD_PROSE
    rec = store.hypotheses[0]
    assert rec.verdict is not None
    assert rec.verdict["rules_version"]
    assert rec.data_snapshot.startswith("synthetic:SYNTHETIC_MOMENTUM")
    assert rec.llm_model == "fake/fake-model"
    assert rec.seed == 0
    assert any(t.test_name == "newey_west_mean_return" for t in rec.tests)
    assert store.ledger == [out["primary_p"]]  # every tested hypothesis enters the FDR ledger


def test_same_claim_on_pure_noise_is_rejected() -> None:
    spec = {**MOMENTUM_SPEC, "universe": "SYNTHETIC_NOISE"}
    _, _, out, _ = _run(scripted_llm([spec]))
    assert out["status"] == "completed"
    assert out["verdict"]["verdict"] == "rejected"


def test_wrong_direction_claim_is_rejected_even_when_effect_is_strong() -> None:
    spec = {**MOMENTUM_SPEC, "expected_direction": "negative"}
    _, _, out, _ = _run(scripted_llm([spec]))
    assert out["verdict"]["verdict"] == "rejected"
    failed = [r["code"] for r in out["verdict"]["reasons"] if not r["passed"]]
    assert "R3_full_sample_sign" in failed


def test_crowded_ledger_raises_the_bar() -> None:
    """The same data and spec, but after many earlier tests: the adjusted p-value rises."""
    fresh = _run(scripted_llm([{**MOMENTUM_SPEC, "universe": "SYNTHETIC_NOISE"}]))[2]
    crowded_store = MemoryResearchStore()
    crowded_store.ledger = [0.5 + 0.01 * i for i in range(40)]
    crowded = _run(
        scripted_llm([{**MOMENTUM_SPEC, "universe": "SYNTHETIC_NOISE"}]), store=crowded_store
    )[2]
    assert crowded["verdict"]["raw_p"] == fresh["verdict"]["raw_p"]
    assert crowded["verdict"]["adjusted_p"] >= fresh["verdict"]["adjusted_p"]
    assert crowded["test_results"]["multiple_testing"]["hypotheses_in_ledger_including_this"] == 41


def test_vague_claim_interrupts_and_resumes_with_the_answer() -> None:
    vague = {
        "needs_clarification": True,
        "clarification_question": "Which stocks do you mean by 'good' — past winners?",
    }
    llm = scripted_llm([vague, MOMENTUM_SPEC])
    graph, cfg, out, _ = _run(llm, claim="Good stocks go up")
    # Paused at the interrupt: nothing has been tested yet.
    assert "__interrupt__" in out
    assert out["__interrupt__"][0].value["question"].startswith("Which stocks")
    assert graph.get_state(cfg).next == ("clarify",)
    final = graph.invoke(Command(resume="Yes, stocks with high 12-month returns"), cfg)
    assert final["status"] == "completed"
    assert final["clarifications"][0]["answer"].startswith("Yes")
    # The user's answer was passed to the model on the second formalisation.
    assert "Yes, stocks with high 12-month returns" in llm.calls[1][1]


def test_audit_errors_are_fed_back_and_the_model_can_fix_them() -> None:
    bad = {**MOMENTUM_SPEC, "signal": {"name": "momentum", "params": {"lookback": 9999}}}
    llm = scripted_llm([bad, MOMENTUM_SPEC])
    _, _, out, _ = _run(llm)
    assert out["status"] == "completed"
    assert out["retry_count"] == 1
    assert "outside allowed range" in llm.calls[1][1]  # the audit error reached the prompt


def test_fails_cleanly_after_three_invalid_specs_and_tests_nothing() -> None:
    bad = {**MOMENTUM_SPEC, "end_date": "2099-01-01"}  # future data
    llm = scripted_llm([bad, bad, bad, bad])
    _, _, out, store = _run(llm)
    assert out["status"] == "failed"
    assert "future data" in out["error"]
    assert out.get("verdict") is None
    assert store.ledger == []  # nothing tested -> nothing in the FDR ledger
    assert store.hypotheses[0].status == "failed"
    assert len(llm.calls) == 3


def test_ungrounded_explanation_is_blocked_then_regenerated() -> None:
    llm = scripted_llm([MOMENTUM_SPEC], prose=["The t-statistic was 99.99, so buy.", GOOD_PROSE])
    _, _, out, _ = _run(llm)
    assert out["explanation"] == GOOD_PROSE
    assert out["explain_attempts"] == 2
    retry_prompt = llm.calls[-1][1]
    assert "99.99" in retry_prompt  # the checker's complaint was fed back


def test_persistently_ungrounded_explanation_is_dropped_but_results_are_kept() -> None:
    llm = scripted_llm([MOMENTUM_SPEC], prose=["Sharpe was 42.42."])
    _, _, out, store = _run(llm)
    assert out["status"] == "completed"
    assert out["explanation"] is None  # no prose reaches the user
    assert out["explain_attempts"] == 3
    assert out["verdict"]["verdict"] == "supported"  # the deterministic result still stands
    assert store.hypotheses[0].explanation is None


def test_graph_never_calls_llm_between_spec_and_explanation() -> None:
    llm = scripted_llm([MOMENTUM_SPEC])
    _run(llm)
    assert len(llm.calls) == 2  # exactly: formalize, explain


# ---------------------------------------------------------------- audit unit tests


@pytest.fixture(scope="module")
def data():
    return MARKET.load_universe("SYNTHETIC_NOISE")


def _spec(**kw: Any) -> HypothesisSpec:
    return HypothesisSpec.model_validate({**MOMENTUM_SPEC, "universe": "SYNTHETIC_NOISE", **kw})


def test_audit_resolves_defaults(data) -> None:
    res = audit_hypothesis_spec(_spec(), data)
    assert res.ok
    assert res.resolved is not None
    assert res.resolved.signal_params == {"lookback": 252, "skip": 21}
    assert res.resolved.end == data.data_end
    assert res.resolved.direction == 1
    assert res.resolved.rebalance_every == 21


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"signal": None}, "signal is missing"),
        ({"expected_direction": None}, "expected_direction is missing"),
        ({"signal": {"name": "earnings_surprise", "params": {}}}, "cannot be computed"),
        ({"end_date": "2099-01-01"}, "future data"),
        ({"start_date": "2015-01-05"}, "too early"),
        ({"rebalance_days": 5}, "rebalance_days must equal"),
        ({"start_date": "2020-01-01", "end_date": "2020-02-01"}, "trading sessions"),
        ({"start_date": "2021-01-01", "end_date": "2020-01-01"}, "must be before"),
    ],
)
def test_audit_rejects(data, change: dict[str, Any], message: str) -> None:
    res = audit_hypothesis_spec(_spec(**change), data)
    assert not res.ok
    assert any(message in e for e in res.errors), res.errors


def test_audit_rejects_too_many_quantiles_for_a_small_universe() -> None:
    small = SyntheticMarketData(n_days=900, n_assets=12).load_universe("SYNTHETIC_NOISE")
    res = audit_hypothesis_spec(_spec(n_quantiles=10), small)
    assert any("Use fewer quantiles" in e for e in res.errors)


def test_pydantic_rejects_unknown_signals_and_extra_fields() -> None:
    with pytest.raises(ValueError, match="signal"):
        HypothesisSpec.model_validate({**MOMENTUM_SPEC, "signal": {"name": "day_of_week"}})
    with pytest.raises(ValueError, match="Extra inputs"):
        HypothesisSpec.model_validate({**MOMENTUM_SPEC, "p_value": 0.01})
    with pytest.raises(ValueError, match="clarification_question"):
        HypothesisSpec.model_validate({"needs_clarification": True})


def test_rerunning_the_same_test_does_not_grow_the_fdr_family() -> None:
    """Asking the same question twice (even in different words) is one hypothesis, not two.
    Counting it twice would make every later claim harder to support for no reason."""
    store = MemoryResearchStore()
    first = _run(scripted_llm([MOMENTUM_SPEC]), claim="Past winners keep winning", store=store)[2]
    reworded = {**MOMENTUM_SPEC, "assumptions": ["A different wording of the same test."]}
    second = _run(scripted_llm([reworded]), claim="Momentum works, right?", store=store)[2]
    assert len(store.hypotheses) == 2  # both runs are recorded...
    assert len(store.ledger) == 1  # ...but the ledger holds one entry for the one hypothesis
    assert second["verdict"]["adjusted_p"] == first["verdict"]["adjusted_p"]
    assert second["test_results"]["multiple_testing"]["hypotheses_in_ledger_including_this"] == 1
    assert len(store.ledger_entries()) == 1

    # A genuinely different test does grow the family.
    other = {
        **MOMENTUM_SPEC,
        "signal": {"name": "volatility", "params": {}},
        "expected_direction": "negative",
    }
    third = _run(scripted_llm([other]), claim="Calm stocks win", store=store)[2]
    assert len(store.ledger) == 2
    assert third["test_results"]["multiple_testing"]["hypotheses_in_ledger_including_this"] == 2


def test_ledger_entry_is_written_when_the_test_runs_not_when_the_run_is_saved() -> None:
    """Runs execute concurrently and writing the explanation can be slow. The p-value must be
    in the ledger as soon as it exists, so another run starting meanwhile is corrected for it."""
    seen_at_explain: list[int] = []
    store = MemoryResearchStore()

    def responder(system: str, prompt: str, schema: Any) -> str:
        if schema is not None:
            import json

            return json.dumps(MOMENTUM_SPEC)
        seen_at_explain.append(len(store.ledger))  # called from the explain node
        return GOOD_PROSE

    from backend.agents.llm_provider import FakeProvider

    _run(FakeProvider(responder), store=store)
    assert seen_at_explain == [1]  # already recorded while the explanation was being written
    assert len(store.ledger) == 1  # ...and saving the run did not add a second entry
