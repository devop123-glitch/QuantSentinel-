"""Module B — Backtest Critic (LangGraph).

    ingest_code ─► static_scan ──unsafe──────────────────────────┐
                        │ safe                                    │
                        ▼                                         │
                   sandbox_run ──failed───────────────────────────┤
                        │ ok                                      ▼
                        ▼                                    llm_review ─► verify_llm_claims
                   canary_tests ─► overfit_analysis ─────────────▲              │
                                                                                ▼
                                                             persist ◄──── rescore

Three independent detectors look at the same code:
- static rules (AST)      → *where* a suspicious pattern is;
- canaries (execution)    → *whether* the strategy's behaviour is actually affected;
- LLM review              → additional suggestions, which stay "unverified" unless a static
                            rule or canary of the same type backs them up.
Scores come only from the deterministic harness. The LLM contributes no numbers.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import pandas as pd
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.agents.llm_provider import LLMError, LLMProvider
from backend.agents.prompt_loader import load_prompt
from backend.agents.schemas import CodeReview
from backend.critic.ast_rules import StaticFinding, analyze_source, extract_param_grid
from backend.critic.canaries import (
    Artifacts,
    CanaryResult,
    Sandbox,
    _sharpe,
    cumulative_chart,
    overfit_analysis,
    run_baseline,
    run_canaries,
)
from backend.critic.sandbox import check_code_safety, run_in_sandbox
from backend.critic.scoring import (
    TRUST_SCORE_VERSION,
    findings_from_canaries,
    findings_from_static,
    trust_score,
    verify_llm_findings,
)
from backend.data_layer.market_data import MarketDataProvider, UniverseUnavailable
from backend.db.research_store import ResearchStore, StrategyRecord
from backend.engine import ENGINE_VERSION

log = logging.getLogger(__name__)


class ModuleBState(TypedDict, total=False):
    run_id: str
    name: str
    code: str
    universe: str
    use_llm_review: bool
    code_hash: str
    safety_problems: list[str]
    static_findings: list[dict[str, Any]]
    sandbox: dict[str, Any]
    canaries: list[dict[str, Any]]
    notes: list[str]
    overfit: dict[str, Any]
    llm_findings: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    scores: dict[str, Any]
    report: dict[str, Any]
    strategy_id: int | None
    status: str
    error: str | None


@dataclass
class ModuleBDeps:
    llm: LLMProvider
    market: MarketDataProvider
    store: ResearchStore
    seed: int = 0
    timeout_s: float = 120.0
    sandbox: Sandbox = run_in_sandbox
    #: Heavy per-run objects (price panels, weights) live here, not in the graph state.
    artifacts: dict[str, Artifacts] = field(default_factory=dict)


def _static(state: ModuleBState) -> list[StaticFinding]:
    return [StaticFinding(**f) for f in state.get("static_findings") or []]


def _canaries(state: ModuleBState) -> list[CanaryResult]:
    return [CanaryResult(**c) for c in state.get("canaries") or []]


def build_module_b_graph(
    deps: ModuleBDeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    review_prompt = load_prompt("review_strategy")

    def ingest_code(state: ModuleBState) -> dict[str, Any]:
        code = state["code"]
        return {
            "code_hash": hashlib.sha256(code.encode()).hexdigest(),
            "safety_problems": check_code_safety(code),
            "notes": [],
            "status": "running",
        }

    def static_scan(state: ModuleBState) -> dict[str, Any]:
        try:
            findings = analyze_source(state["code"])
        except SyntaxError as exc:
            return {
                "static_findings": [],
                "status": "failed",
                "error": f"The code does not parse: line {exc.lineno}: {exc.msg}",
            }
        return {"static_findings": [f.as_dict() for f in findings]}

    def sandbox_run(state: ModuleBState) -> dict[str, Any]:
        try:
            data = deps.market.load_universe(state["universe"])
        except UniverseUnavailable as exc:
            return {
                "sandbox": {"ok": False, "error": str(exc)},
                "status": "failed",
                "error": str(exc),
            }
        # Evaluate from the point where membership is point-in-time (or after a warm-up year).
        warm = data.prices.index[min(260, len(data.prices) // 4)]
        eval_start = max(pd.Timestamp(data.coverage_start) if data.coverage_start else warm, warm)
        art, res, scramble = run_baseline(
            state["code"],
            data.prices,
            data.membership,
            eval_start,
            seed=deps.seed,
            timeout_s=deps.timeout_s,
            sandbox=deps.sandbox,
        )
        info = {
            "ok": res.ok and art.base_pit is not None,
            "seconds": round(res.seconds, 2),
            "error": res.error or res.op_error("base_pit"),
            "timed_out": res.timed_out,
            "memory_exceeded": res.memory_exceeded,
            "data_snapshot": data.snapshot,
            "universe": data.describe(),
            "eval_start": str(eval_start.date()),
        }
        if not info["ok"]:
            return {
                "sandbox": info,
                "notes": [
                    *state.get("notes", []),
                    f"The strategy could not be executed: {info['error']}",
                ],
            }
        deps.artifacts[state["run_id"]] = art
        return {"sandbox": info, "canaries": [scramble.as_dict()] if scramble else []}

    def canary_tests(state: ModuleBState) -> dict[str, Any]:
        art = deps.artifacts[state["run_id"]]
        results, notes = run_canaries(
            state["code"],
            art,
            param_grid=extract_param_grid(state["code"]),
            seed=deps.seed,
            timeout_s=deps.timeout_s,
            sandbox=deps.sandbox,
        )
        return {
            "canaries": [*state.get("canaries", []), *[c.as_dict() for c in results]],
            "notes": [*state.get("notes", []), *notes],
        }

    def overfit_node(state: ModuleBState) -> dict[str, Any]:
        art = deps.artifacts[state["run_id"]]
        grid_sizes = [
            f["evidence"].get("n_combinations")
            for f in state["static_findings"]
            if f["rule"] == "parameter_grid"
        ]
        return {"overfit": overfit_analysis(art, grid_sizes[0] if grid_sizes else None)}

    def llm_review(state: ModuleBState) -> dict[str, Any]:
        if not state.get("use_llm_review", True):
            return {"llm_findings": []}
        numbered = "\n".join(
            f"{i:>4}: {line}" for i, line in enumerate(state["code"].splitlines(), 1)
        )
        known = [
            f"- line {f['line_no']}: [{f['finding_type']}] {f['message']}"
            for f in state.get("static_findings") or []
        ]
        known += [
            f"- (behaviour test) [{c['finding_type']}] {c['summary']}"
            for c in state.get("canaries") or []
            if c["status"] == "fail"
        ]
        prompt = review_prompt.render(findings="\n".join(known) or "(none)", code=numbered)
        try:
            review = deps.llm.generate_structured(
                prompt, CodeReview, node="llm_review", prompt_version=review_prompt.tag
            )
        except LLMError as exc:
            log.warning("LLM review failed: %s", exc)
            return {
                "llm_findings": [],
                "notes": [*state.get("notes", []), "The LLM review was unavailable."],
            }
        n_lines = len(state["code"].splitlines())
        findings = []
        for f in review.findings:
            d = f.model_dump()
            if d["line_no"] is not None and not 1 <= d["line_no"] <= n_lines:
                d["line_no"] = None  # a line number outside the file is a hallucination
            findings.append(d)
        return {"llm_findings": findings}

    def verify_llm_claims(state: ModuleBState) -> dict[str, Any]:
        static, canaries = _static(state), _canaries(state)
        verified = verify_llm_findings(
            state.get("llm_findings") or [], static, canaries, state.get("overfit") or {}
        )
        findings = findings_from_static(static) + findings_from_canaries(canaries) + verified
        for problem in state.get("safety_problems") or []:
            findings.append(
                {
                    "finding_type": "other",
                    "rule": "sandbox_safety",
                    "severity": "info",
                    "line_no": None,
                    "message": problem,
                    "evidence": {},
                    "confirmed": True,
                    "detector": "static",
                }
            )
        return {"findings": findings}

    def rescore(state: ModuleBState) -> dict[str, Any]:
        art = deps.artifacts.get(state["run_id"])
        overfit = state.get("overfit") or {}
        original = corrected = None
        if art is not None:
            if art.original_returns is not None:
                original = _sharpe(art.original_returns)
            if art.corrected_returns is not None:
                corrected = _sharpe(art.corrected_returns)
        score, deductions = trust_score(state["findings"], overfit, original, corrected)
        return {
            "scores": {
                "original_sharpe": original,
                "corrected_sharpe": corrected,
                "deflated_sharpe": overfit.get("deflated_sharpe"),
                "pbo": overfit.get("pbo"),
                "in_sample_sharpe": overfit.get("is_sharpe"),
                "out_of_sample_sharpe": overfit.get("oos_sharpe"),
                "n_trials": overfit.get("n_trials"),
                "trust_score": score,
                "deductions": deductions,
                "trust_score_version": TRUST_SCORE_VERSION,
            }
        }

    def persist(state: ModuleBState) -> dict[str, Any]:
        art = deps.artifacts.pop(state["run_id"], None)
        sandbox = state.get("sandbox") or {}
        executed = bool(sandbox.get("ok"))
        report = {
            "name": state["name"],
            "code_hash": state["code_hash"],
            "universe": sandbox.get("universe") or {"name": state["universe"]},
            "executed": executed,
            "not_executed_reason": None
            if executed
            else (
                "; ".join(state.get("safety_problems") or [])
                or sandbox.get("error")
                or state.get("error")
            ),
            "eval_start": sandbox.get("eval_start"),
            "canaries": state.get("canaries") or [],
            "overfit": state.get("overfit") or {},
            "scores": state["scores"],
            "chart": cumulative_chart(art) if art is not None else {"dates": []},
            "notes": state.get("notes") or [],
            "engine_version": ENGINE_VERSION,
            "seed": deps.seed,
            "data_snapshot": sandbox.get("data_snapshot"),
            "sandbox_seconds": sandbox.get("seconds"),
        }
        strategy_id = deps.store.save_strategy(
            StrategyRecord(
                name=state["name"],
                code=state["code"],
                run_id=state.get("run_id"),
                report=report,
                findings=state["findings"],
                scores=state["scores"],
                llm_model=f"{deps.llm.name}/{deps.llm.model}",
            )
        )
        # The *analysis* completed even if the strategy itself could not run; the reason is
        # in the report, so the run is not marked as failed.
        return {"report": report, "strategy_id": strategy_id, "status": "completed", "error": None}

    # ------------------------------------------------------------ routing
    def after_static(state: ModuleBState) -> Literal["sandbox_run", "llm_review"]:
        blocked = state.get("status") == "failed" or bool(state.get("safety_problems"))
        return "llm_review" if blocked else "sandbox_run"

    def after_sandbox(state: ModuleBState) -> Literal["canary_tests", "llm_review"]:
        return "canary_tests" if (state.get("sandbox") or {}).get("ok") else "llm_review"

    g: StateGraph[ModuleBState] = StateGraph(ModuleBState)
    g.add_node("ingest_code", ingest_code)
    g.add_node("static_scan", static_scan)
    g.add_node("sandbox_run", sandbox_run)
    g.add_node("canary_tests", canary_tests)
    g.add_node("overfit_analysis", overfit_node)
    g.add_node("llm_review", llm_review)
    g.add_node("verify_llm_claims", verify_llm_claims)
    g.add_node("rescore", rescore)
    g.add_node("persist", persist)
    g.add_edge(START, "ingest_code")
    g.add_edge("ingest_code", "static_scan")
    g.add_conditional_edges("static_scan", after_static)
    g.add_conditional_edges("sandbox_run", after_sandbox)
    g.add_edge("canary_tests", "overfit_analysis")
    g.add_edge("overfit_analysis", "llm_review")
    g.add_edge("llm_review", "verify_llm_claims")
    g.add_edge("verify_llm_claims", "rescore")
    g.add_edge("rescore", "persist")
    g.add_edge("persist", END)
    return g.compile(checkpointer=checkpointer)
