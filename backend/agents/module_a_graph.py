"""Module A — Hypothesis Verifier (LangGraph).

    formalize ──► clarify (interrupt) ──► formalize ...
        │
        ▼
    audit_spec ──invalid (≤3 retries)──► formalize
        │ valid
        ▼
    run_tests ─► apply_verdict ─► explain ─► grounding_check ──fail (≤2 retries)──► explain
                                                   │ ok / give up (no prose)
                                                   ▼
                                                persist

LLM nodes: ``formalize`` (claim → spec) and ``explain`` (results → prose). Everything between
them is deterministic. The LLM never sees a path to the user that bypasses a deterministic
gate: specs pass ``audit_spec``; prose passes ``grounding_check``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import pandas as pd
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from backend.agents.audit import ResolvedSpec, audit_hypothesis_spec
from backend.agents.grounding import check_grounding
from backend.agents.llm_provider import LLMError, LLMProvider
from backend.agents.prompt_loader import load_prompt
from backend.agents.schemas import HypothesisSpec
from backend.data_layer.market_data import MarketDataProvider, UniverseData, UniverseUnavailable
from backend.db.research_store import HypothesisRecord, ResearchStore, TestRecord, spec_hash
from backend.engine import ENGINE_VERSION
from backend.engine.backtest import BacktestConfig
from backend.engine.multiple_testing import adjusted_p_with_ledger
from backend.engine.pipeline import evaluate_signal_hypothesis
from backend.engine.signals import SIGNAL_REGISTRY
from backend.engine.verdict_rules import StrategyEvidence, StrategyThresholds, decide_strategy

log = logging.getLogger(__name__)

MAX_FORMALIZE_RETRIES = 3
MAX_EXPLAIN_RETRIES = 2
MAX_CLARIFICATIONS = 2


class ModuleAState(TypedDict, total=False):
    run_id: str
    claim: str
    clarifications: list[dict[str, str]]
    spec: dict[str, Any] | None
    #: "user" when the caller supplied the spec directly (no LLM formalisation).
    spec_source: str
    spec_errors: list[str]
    retry_count: int
    resolved: dict[str, Any] | None
    test_results: dict[str, Any] | None
    primary_p: float | None
    evidence: dict[str, Any] | None
    verdict: dict[str, Any] | None
    explanation: str | None
    explain_attempts: int
    grounding_errors: list[str]
    status: str
    error: str | None
    hypothesis_id: int | None


@dataclass
class ModuleADeps:
    llm: LLMProvider
    market: MarketDataProvider
    store: ResearchStore
    seed: int = 0
    n_boot: int = 2000
    thresholds: StrategyThresholds | None = None


def strategy_test_key(resolved: dict[str, Any]) -> dict[str, Any]:
    """What makes two Module A runs "the same hypothesis" for the FDR ledger.

    The audited spec without the claim's wording and without the end date, so that asking the
    same question again (in other words, or after new data arrived) does not count as testing
    a new hypothesis.
    """
    keys = (
        "universe",
        "signal_name",
        "signal_params",
        "long_short",
        "n_quantiles",
        "rebalance_every",
        "direction",
        "start",
    )
    return {"module": "A", **{k: resolved.get(k) for k in keys}}


def describe_signals() -> str:
    lines = []
    for name, spec in SIGNAL_REGISTRY.items():
        params = ", ".join(
            f"{k} (default {p.default}, range {p.low}-{p.high})" for k, p in spec.params.items()
        )
        lines.append(f"- {name}: {spec.description}. Parameters: {params or 'none'}.")
    return "\n".join(lines)


def describe_universes(market: MarketDataProvider) -> str:
    notes = {
        "NIFTY 50": "the 50 largest NSE stocks, with point-in-time membership",
        "SYNTHETIC_NOISE": "simulated stocks with no predictability (for checking the engine)",
        "SYNTHETIC_MOMENTUM": "simulated stocks with a planted momentum effect",
    }
    return "\n".join(f"- {u}: {notes.get(u, '')}" for u in market.universes())


def explanation_facts(results: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """The compact subset of results handed to the explanation LLM.

    Small local models copy numbers more reliably from a short, flat document than from the
    full nested results. The grounding check still verifies against the *full* results.
    """

    def pick(d: dict[str, Any] | None, *keys: str) -> dict[str, Any]:
        return {k: d[k] for k in keys if d and k in d}

    return {
        "universe": results.get("universe"),
        "spec": results.get("spec"),
        "assumptions": results.get("assumptions"),
        "sample": pick(
            results.get("sample"),
            "start",
            "end",
            "n_days",
            "n_rebalances",
            "avg_stocks_ranked",
            "ann_net_return",
            "ann_volatility",
        ),
        "primary_test": pick(
            results.get("primary_test"), "mean", "ann_mean_return", "t_stat", "p_value", "n"
        ),
        "multiple_testing": results.get("multiple_testing"),
        "sharpe_ratio": results.get("sharpe_ratio"),
        "sharpe_ci": pick(results.get("bootstrap_sharpe_ratio"), "ci_low", "ci_high"),
        "out_of_sample": pick(results.get("out_of_sample"), "start", "end", "mean", "t_stat", "n"),
        "cost_stress_mean_daily_return": {
            k: v.get("mean") for k, v in (results.get("cost_stress") or {}).items()
        },
        "regime_mean_daily_return": {
            name: (stats or {}).get("mean")
            for group in (results.get("regimes") or {}).values()
            for name, stats in group.items()
        },
        "walk_forward_folds_with_claimed_sign": results.get("walk_forward_folds_with_claimed_sign"),
        "verdict": verdict.get("verdict"),
        "rules": [
            {"rule": r["code"], "passed": r["passed"], "detail": r["detail"]}
            for r in verdict.get("reasons", [])
        ],
    }


def build_module_a_graph(
    deps: ModuleADeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    formalize_prompt = load_prompt("formalize_hypothesis")
    explain_prompt = load_prompt("explain_hypothesis")

    def _universe(name: str | None) -> UniverseData | None:
        if not name:
            return None
        try:
            return deps.market.load_universe(name)
        except UniverseUnavailable as exc:
            log.warning("universe unavailable: %s", exc)
            return None

    # ------------------------------------------------------------ nodes
    def formalize(state: ModuleAState) -> dict[str, Any]:
        if state.get("spec_source") == "user":
            # Expert path: the caller wrote the spec. Nothing to formalise, and no LLM is
            # involved — but the spec still has to pass exactly the same audit.
            return {"spec_errors": []}
        clar = state.get("clarifications") or []
        clar_block = ""
        if clar:
            qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in clar)
            clar_block = f"\n## Clarifications from the user\n{qa}\n"
        errors = state.get("spec_errors") or []
        error_block = ""
        if errors:
            error_block = (
                "\n## Your previous specification was rejected by the audit\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\nFix these problems. Do not ask for clarification about them.\n"
            )
        prompt = formalize_prompt.render(
            universes=describe_universes(deps.market),
            signals=describe_signals(),
            claim=state["claim"],
            clarification_block=clar_block,
            error_block=error_block,
        )
        try:
            spec = deps.llm.generate_structured(
                prompt, HypothesisSpec, node="formalize", prompt_version=formalize_prompt.tag
            )
        except LLMError as exc:
            return {
                "status": "failed",
                "error": f"The language model failed to produce a spec: {exc}",
            }
        return {"spec": spec.model_dump(mode="json"), "spec_errors": []}

    def clarify(state: ModuleAState) -> dict[str, Any]:
        question = (state.get("spec") or {}).get("clarification_question") or "Please clarify."
        # interrupt() pauses the graph (state is checkpointed) until the API resumes it
        # with the user's answer.
        answer = interrupt({"question": question})
        clar = [*(state.get("clarifications") or []), {"question": question, "answer": str(answer)}]
        return {"clarifications": clar}

    def audit_spec(state: ModuleAState) -> dict[str, Any]:
        spec = HypothesisSpec.model_validate(state["spec"])
        result = audit_hypothesis_spec(spec, _universe(spec.universe))
        if not result.ok:
            return {"spec_errors": result.errors, "retry_count": state.get("retry_count", 0) + 1}
        assert result.resolved is not None
        resolved = vars(result.resolved).copy()
        resolved["start"], resolved["end"] = str(resolved["start"]), str(resolved["end"])
        return {"spec_errors": [], "resolved": resolved}

    def run_tests(state: ModuleAState) -> dict[str, Any]:
        r = state["resolved"]
        assert r is not None
        rs = ResolvedSpec(
            **{**r, "start": pd.Timestamp(r["start"]).date(), "end": pd.Timestamp(r["end"]).date()}
        )
        data = deps.market.load_universe(rs.universe)
        config = BacktestConfig(
            n_quantiles=rs.n_quantiles,
            long_short=rs.long_short,
            direction=1 if rs.direction > 0 else -1,
            rebalance_every=rs.rebalance_every,
            min_assets=rs.min_assets,
        )
        try:
            ev = evaluate_signal_hypothesis(
                data.signal_inputs(),
                rs.signal_name,
                rs.signal_params,
                config,
                universe=data.membership,
                vix=data.vix,
                start=pd.Timestamp(rs.start),
                end=pd.Timestamp(rs.end),
                n_boot=deps.n_boot,
                seed=deps.seed,
            )
        except ValueError as exc:
            return {"status": "failed", "error": f"The test could not be run: {exc}"}
        results = ev.results
        results["universe"] = data.describe()
        results["spec"] = {
            **r,
            "expected_direction": (state["spec"] or {}).get("expected_direction"),
        }
        results["assumptions"] = (state["spec"] or {}).get("assumptions", [])
        results["data_snapshot"] = data.snapshot
        return {
            "test_results": results,
            "primary_p": ev.primary_p,
            "evidence": vars(ev.evidence(adjusted_p=float("nan"))),
        }

    def apply_verdict(state: ModuleAState) -> dict[str, Any]:
        raw_p = state["primary_p"]
        assert raw_p is not None
        assert state["evidence"] is not None
        assert state["resolved"] is not None
        # Correct for every *other* hypothesis on record. An earlier run of this same test is
        # not a different hypothesis, so it is left out of the family (and replaced on save).
        own_key = spec_hash(strategy_test_key(state["resolved"]))
        others = [p for k, p in deps.store.ledger_by_key().items() if k != own_key]
        adj_p, family = adjusted_p_with_ledger(raw_p, others)
        # Enter the result in the ledger now, not when the run is saved: other runs must be
        # corrected for this test even while its explanation is still being written.
        deps.store.record_test(own_key, raw_p)
        evidence = StrategyEvidence(**{**state["evidence"], "adjusted_p": adj_p})
        th = deps.thresholds or StrategyThresholds()
        outcome = decide_strategy(evidence, th)
        verdict = {**outcome.as_dict(), "raw_p": raw_p, "adjusted_p": adj_p}
        results = dict(state["test_results"] or {})
        results["multiple_testing"] = {
            "method": "benjamini_hochberg",
            "raw_p": raw_p,
            "adjusted_p": adj_p,
            "hypotheses_in_ledger_including_this": family,
        }
        results["thresholds"] = {
            "alpha": th.alpha,
            "confidence_level": 1 - th.alpha,
            "min_daily_observations": th.min_obs,
            "min_rebalances": th.min_rebalances,
            "min_out_of_sample_days": th.min_oos_obs,
        }
        return {"verdict": verdict, "test_results": results}

    def explain(state: ModuleAState) -> dict[str, Any]:
        import json

        attempts = state.get("explain_attempts", 0) + 1
        errors = state.get("grounding_errors") or []
        error_block = ""
        if errors:
            error_block = (
                "\n## Your previous text was rejected\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\nRewrite it. Use only numbers that appear in the RESULTS JSON.\n"
            )
        assert state["test_results"] is not None
        assert state["verdict"] is not None
        facts = explanation_facts(state["test_results"], state["verdict"])
        prompt = explain_prompt.render(
            claim=state["claim"],
            verdict=str(state["verdict"]["verdict"]).upper(),
            results=json.dumps(facts, indent=1, default=str),
            error_block=error_block,
        )
        try:
            text = deps.llm.generate_text(prompt, node="explain", prompt_version=explain_prompt.tag)
        except LLMError as exc:
            log.warning("explain failed: %s", exc)
            # A model that is down will not be up a second later (the provider already
            # retried with backoff): give up on prose now instead of using the retries that
            # exist for *ungrounded* text.
            return {
                "explanation": None,
                "explain_attempts": MAX_EXPLAIN_RETRIES + 1,
                "grounding_errors": [f"LLM error: {exc}"],
            }
        return {"explanation": text.strip(), "explain_attempts": attempts}

    def grounding_check(state: ModuleAState) -> dict[str, Any]:
        text = state.get("explanation")
        if not text:
            return {"explanation": None}
        report = check_grounding(
            text, {"results": state["test_results"], "verdict": state["verdict"]}
        )
        if report.ok:
            return {"grounding_errors": []}
        log.info("grounding check failed: %s", report.errors())
        # Block the text. It is either regenerated or dropped; it is never shown.
        return {"grounding_errors": report.errors(), "explanation": None}

    def persist(state: ModuleAState) -> dict[str, Any]:
        results, verdict = state["test_results"] or {}, state["verdict"] or {}
        primary = results.get("primary_test", {})
        boot = results.get("bootstrap_mean_daily_return", {})
        tests = [
            TestRecord(
                "newey_west_mean_return",
                primary.get("t_stat"),
                primary.get("p_value"),
                boot.get("ci_low"),
                boot.get("ci_high"),
                {"lags": primary.get("lags"), "n": primary.get("n")},
            ),
            TestRecord(
                "bootstrap_sharpe",
                results.get("sharpe_ratio"),
                None,
                results.get("bootstrap_sharpe_ratio", {}).get("ci_low"),
                results.get("bootstrap_sharpe_ratio", {}).get("ci_high"),
                {"n_boot": results.get("bootstrap_sharpe_ratio", {}).get("n_boot")},
            ),
        ]
        oos = results.get("out_of_sample", {})
        tests.append(
            TestRecord(
                "out_of_sample_mean_return",
                oos.get("t_stat"),
                oos.get("p_value"),
                params={"start": oos.get("start"), "end": oos.get("end")},
            )
        )
        for mult, st in (results.get("cost_stress") or {}).items():
            tests.append(TestRecord(f"cost_stress_{mult}", st.get("t_stat"), st.get("p_value")))
        for group, regimes in (results.get("regimes") or {}).items():
            for name, st in regimes.items():
                if st:
                    tests.append(
                        TestRecord(
                            f"regime_{group}_{name}",
                            st.get("t_stat"),
                            st.get("p_value"),
                            params={"n": st.get("n")},
                        )
                    )
        hyp_id = deps.store.save_hypothesis(
            HypothesisRecord(
                module="A",
                run_id=state.get("run_id"),
                raw_claim=state["claim"],
                claim_source="user",
                spec=state.get("spec"),
                status="completed",
                results=results,
                verdict=verdict,
                explanation=state.get("explanation"),
                llm_model=f"{deps.llm.name}/{deps.llm.model}",
                tests=tests,
                data_snapshot=results.get("data_snapshot"),
                engine_version=ENGINE_VERSION,
                seed=deps.seed,
                ledger_p=state.get("primary_p"),
                test_key=strategy_test_key(state.get("resolved") or {}),
            )
        )
        return {"hypothesis_id": hyp_id, "status": "completed"}

    def fail(state: ModuleAState) -> dict[str, Any]:
        error = state.get("error")
        if not error:
            errs = state.get("spec_errors") or []
            if state.get("spec_source") == "user":
                error = "The specification is not valid: " + "; ".join(errs)
            else:
                error = (
                    "Could not turn the claim into a valid test specification after "
                    f"{MAX_FORMALIZE_RETRIES} attempts. Last problems: " + "; ".join(errs)
                )
        # Failed runs are recorded too (without a ledger entry: nothing was tested).
        hyp_id = deps.store.save_hypothesis(
            HypothesisRecord(
                module="A",
                run_id=state.get("run_id"),
                raw_claim=state["claim"],
                claim_source="user",
                spec=state.get("spec"),
                status="failed",
                results={"error": error},
                llm_model=f"{deps.llm.name}/{deps.llm.model}",
                engine_version=ENGINE_VERSION,
            )
        )
        return {"status": "failed", "error": error, "hypothesis_id": hyp_id}

    # ------------------------------------------------------------ routing
    def after_formalize(state: ModuleAState) -> Literal["clarify", "audit_spec", "fail"]:
        if state.get("status") == "failed":
            return "fail"
        spec = state.get("spec") or {}
        if spec.get("needs_clarification"):
            if len(state.get("clarifications") or []) >= MAX_CLARIFICATIONS:
                return "fail"
            return "clarify"
        return "audit_spec"

    def after_audit(state: ModuleAState) -> Literal["run_tests", "formalize", "fail"]:
        if not state.get("spec_errors"):
            return "run_tests"
        if state.get("spec_source") == "user":
            return "fail"  # nobody to send a user-written spec back to: report the errors
        return "formalize" if state.get("retry_count", 0) < MAX_FORMALIZE_RETRIES else "fail"

    def after_tests(state: ModuleAState) -> Literal["apply_verdict", "fail"]:
        return "fail" if state.get("status") == "failed" else "apply_verdict"

    def after_grounding(state: ModuleAState) -> Literal["explain", "persist"]:
        if state.get("explanation"):
            return "persist"
        if state.get("explain_attempts", 0) <= MAX_EXPLAIN_RETRIES:
            return "explain"
        return "persist"  # structured results without prose

    g: StateGraph[ModuleAState] = StateGraph(ModuleAState)
    g.add_node("formalize", formalize)
    g.add_node("clarify", clarify)
    g.add_node("audit_spec", audit_spec)
    g.add_node("run_tests", run_tests)
    g.add_node("apply_verdict", apply_verdict)
    g.add_node("explain", explain)
    g.add_node("grounding_check", grounding_check)
    g.add_node("persist", persist)
    g.add_node("fail", fail)
    g.add_edge(START, "formalize")
    g.add_conditional_edges("formalize", after_formalize)
    g.add_edge("clarify", "formalize")
    g.add_conditional_edges("audit_spec", after_audit)
    g.add_conditional_edges("run_tests", after_tests)
    g.add_edge("apply_verdict", "explain")
    g.add_edge("explain", "grounding_check")
    g.add_conditional_edges("grounding_check", after_grounding)
    g.add_edge("persist", END)
    g.add_edge("fail", END)
    return g.compile(checkpointer=checkpointer)
