"""Module C — Stock Lens (LangGraph).

    load_stock_context ─► generate_claims ─► formalize ─► audit_spec ──invalid──► formalize
                                                              │
                                                              ▼
       persist ◄── grounding_check ◄── explain ◄── apply_verdict ◄── run_tests
                        │ fail (≤2 retries per claim)
                        └────────────► explain

Claims come from three places — the user, the news agent (LLM reading RSS headlines) and
fixed templates — and all of them go through the same gates as Module A: an LLM-produced
spec must pass the deterministic audit, and LLM prose must pass the grounding check.
Headlines never reach the user as facts; they only *suggest what to test*.

Claims are processed as a list inside each node (in order), so the FDR ledger sees them in
a deterministic sequence.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import pandas as pd
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.agents.grounding import check_grounding
from backend.agents.llm_provider import LLMError, LLMProvider
from backend.agents.prompt_loader import load_prompt
from backend.agents.schemas import ProposedClaims, StockClaimSpec
from backend.agents.stock_audit import audit_stock_claim, template_claims
from backend.data_layer.stock_context import StockContext, StockContextProvider, StockUnavailable
from backend.db.research_store import HypothesisRecord, ResearchStore, TestRecord, spec_hash
from backend.engine import ENGINE_VERSION
from backend.engine.event_study import EventWindow
from backend.engine.multiple_testing import adjusted_p_with_ledger
from backend.engine.stock_tests import (
    ClaimEvaluation,
    evaluate_coefficient_claim,
    evaluate_event_claim,
    macro_change,
)
from backend.engine.verdict_rules import decide_coefficient, decide_event_study

log = logging.getLogger(__name__)

MAX_SPEC_ATTEMPTS = 3
MAX_EXPLAIN_ATTEMPTS = 3
MAX_CLAIMS = 12
CHART_KEYS = ("caar_path", "event_cars", "rolling_path", "events", "coefs")


class ModuleCState(TypedDict, total=False):
    run_id: str
    symbol: str
    user_claims: list[str]
    use_news: bool
    use_templates: bool
    context: dict[str, Any]
    claims: list[dict[str, Any]]
    report: dict[str, Any]
    hypothesis_ids: list[int]
    status: str
    error: str | None


@dataclass
class ModuleCDeps:
    llm: LLMProvider
    stocks: StockContextProvider
    store: ResearchStore
    seed: int = 0
    n_placebo: int = 2000


def run_stock_test(
    ctx: StockContext, test_type: str, params: dict[str, Any], *, seed: int, n_placebo: int
) -> ClaimEvaluation:
    """Dispatch one audited claim spec to the engine."""
    r, m = ctx.returns, ctx.market_returns
    if test_type == "event_study":
        ev = ctx.earnings
        flt = params["surprise_filter"]
        if flt == "positive":
            ev = ev[ev["surprise_pct"] > 0]
        elif flt == "negative":
            ev = ev[ev["surprise_pct"] < 0]
        dates = pd.DatetimeIndex(pd.to_datetime(ev["available_from"])).unique()
        window = EventWindow(ev_start=params["window_start"], ev_end=params["window_end"])
        label = "earnings announcements" + ("" if flt == "all" else f" with a {flt} EPS surprise")
        return evaluate_event_claim(
            r, m, dates, window=window, event_label=label, n_placebo=n_placebo, seed=seed
        )
    if test_type == "rolling_beta":
        return evaluate_coefficient_claim(
            r,
            pd.DataFrame({"market": m}),
            target="market",
            null_value=params["null_value"],
            test_type=test_type,
            rolling_window=params["window"],
        )
    if test_type == "factor_regression":
        factor = params["factor"]
        cols: dict[str, pd.Series] = {"market": m}
        if factor == "sector":
            assert ctx.sector_returns is not None
            cols["sector"] = ctx.sector_returns
        elif factor in {"smb", "hml", "wml"}:
            assert ctx.factors is not None
            for name in ("SMB", "HML", "WML"):
                cols[name.lower()] = ctx.factors[name]
        return evaluate_coefficient_claim(
            r,
            pd.DataFrame(cols),
            target=factor,
            null_value=params["null_value"],
            test_type=test_type,
        )
    if test_type == "macro_sensitivity":
        macro = params["macro"]
        level = ctx.vix if macro == "india_vix" else ctx.usdinr
        assert level is not None
        change = macro_change(level, r.index)
        return evaluate_coefficient_claim(
            r,
            pd.DataFrame({"market": m, macro: change}),
            target=macro,
            null_value=0.0,
            test_type=test_type,
        )
    raise ValueError(f"unknown test type {test_type}")


def claim_test_key(symbol: str, spec: dict[str, Any]) -> dict[str, Any]:
    """What makes two stock claims "the same hypothesis" for the FDR ledger: the stock, the
    test and its parameters and direction — not the wording, source or run."""
    return {
        "module": "C",
        "symbol": symbol.upper(),
        "test_type": spec.get("test_type"),
        "parameters": spec.get("parameters"),
        "expected_direction": spec.get("expected_direction"),
    }


def claim_facts(claim: dict[str, Any]) -> dict[str, Any]:
    """Compact results for the explanation prompt (no chart arrays)."""
    results = {k: v for k, v in (claim.get("results") or {}).items() if k not in CHART_KEYS}
    if isinstance(results.get("placebo"), dict):
        results["placebo"] = {k: v for k, v in results["placebo"].items() if k != "histogram"}
    verdict = claim.get("verdict") or {}
    return {
        "test": results,
        "specification": (claim.get("spec") or {}).get("parameters"),
        "expected_direction": (claim.get("spec") or {}).get("expected_direction"),
        "multiple_testing": claim.get("multiple_testing"),
        "verdict": verdict.get("verdict"),
        "rules": [
            {"rule": x["code"], "passed": x["passed"], "detail": x["detail"]}
            for x in verdict.get("reasons", [])
        ],
    }


def build_module_c_graph(
    deps: ModuleCDeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    formalize_prompt = load_prompt("formalize_stock_claim")
    news_prompt = load_prompt("news_agent")
    explain_prompt = load_prompt("explain_stock_claim")

    def _header(ctx: StockContext) -> dict[str, str]:
        return {
            "symbol": ctx.symbol,
            "name": ctx.name or ctx.symbol,
            "industry": ctx.industry or "unknown",
            "sector_index": ctx.sector_index or "none",
        }

    # ------------------------------------------------------------ nodes
    def load_stock_context(state: ModuleCState) -> dict[str, Any]:
        try:
            ctx = deps.stocks.load(state["symbol"])
        except StockUnavailable as exc:
            return {"status": "failed", "error": str(exc)}
        return {"context": ctx.summary(), "status": "running"}

    def generate_claims(state: ModuleCState) -> dict[str, Any]:
        ctx = deps.stocks.load(state["symbol"])
        claims: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(source: str, text: str, spec: dict[str, Any] | None = None) -> None:
            key = " ".join(text.lower().split())
            if not key or key in seen or len(claims) >= MAX_CLAIMS:
                return
            seen.add(key)
            claims.append(
                {
                    "idx": len(claims),
                    "source": source,
                    "text": text.strip(),
                    "spec": spec,
                    "status": "ready" if spec else "pending",
                    "spec_attempts": 0,
                    "errors": [],
                    "explain_attempts": 0,
                }
            )

        for text in state.get("user_claims") or []:
            add("user", text)
        if state.get("use_news", True) and ctx.news:
            headlines = "\n".join(
                f"- [{n['published_at']}] {n['headline']} ({n['source']})" for n in ctx.news[:20]
            )
            try:
                proposed = deps.llm.generate_structured(
                    news_prompt.render(headlines=headlines, **_header(ctx)),
                    ProposedClaims,
                    node="news_agent",
                    prompt_version=news_prompt.tag,
                )
                for text in proposed.claims[:5]:
                    add("news", text)
            except LLMError as exc:
                log.warning("news agent failed for %s: %s", ctx.symbol, exc)
        if state.get("use_templates", True):
            for text, spec in template_claims(ctx):
                add("template", text, spec)
        if not claims:
            return {
                "status": "failed",
                "claims": [],
                "error": "No claims to test: provide a claim or enable templates.",
            }
        return {"claims": claims}

    def formalize(state: ModuleCState) -> dict[str, Any]:
        ctx = deps.stocks.load(state["symbol"])
        claims = [dict(c) for c in state["claims"]]
        for c in claims:
            if c["status"] not in {"pending", "invalid"}:
                continue
            error_block = ""
            if c["errors"]:
                error_block = (
                    "\n## Your previous specification was rejected\n"
                    + "\n".join(f"- {e}" for e in c["errors"])
                    + "\nFix these.\n"
                )
            c["spec_attempts"] += 1
            try:
                spec = deps.llm.generate_structured(
                    formalize_prompt.render(
                        claim=c["text"], error_block=error_block, **_header(ctx)
                    ),
                    StockClaimSpec,
                    node="formalize_stock_claim",
                    prompt_version=formalize_prompt.tag,
                )
            except LLMError as exc:
                c["status"], c["errors"] = "error", [f"language model failed: {exc}"]
                continue
            c["spec"] = spec.model_dump(mode="json")
            if not spec.testable:
                c["status"] = "not_testable"
                c["errors"] = [spec.reason_not_testable or "cannot be tested with available tests"]
            else:
                c["status"] = "formalized"
        return {"claims": claims}

    def audit_spec(state: ModuleCState) -> dict[str, Any]:
        ctx = deps.stocks.load(state["symbol"])
        claims = [dict(c) for c in state["claims"]]
        for c in claims:
            if c["status"] not in {"formalized", "ready"}:
                continue
            spec = StockClaimSpec.model_validate(c["spec"])
            errors, params = audit_stock_claim(spec, ctx)
            if errors:
                c["errors"] = errors
                # Template specs are ours: an audit error there means missing data, not a
                # fixable LLM mistake, so it is not sent back for re-formalisation.
                retry = c["source"] != "template" and c["spec_attempts"] < MAX_SPEC_ATTEMPTS
                c["status"] = "invalid" if retry else "error"
            else:
                c["errors"] = []
                c["spec"] = {**c["spec"], "parameters": params}
                c["status"] = "audited"
        return {"claims": claims}

    def run_tests(state: ModuleCState) -> dict[str, Any]:
        ctx = deps.stocks.load(state["symbol"])
        claims = [dict(c) for c in state["claims"]]
        for c in claims:
            if c["status"] != "audited":
                continue
            spec = c["spec"]
            try:
                ev = run_stock_test(
                    ctx,
                    spec["test_type"],
                    spec["parameters"],
                    seed=deps.seed,
                    n_placebo=deps.n_placebo,
                )
            except ValueError as exc:
                c["status"], c["errors"] = "error", [f"test could not be run: {exc}"]
                continue
            ev.results["data_snapshot"] = ctx.snapshot
            ev.results["data_through"] = ctx.data_through
            c |= {
                "results": ev.results,
                "primary_p": ev.primary_p,
                "kind": ev.kind,
                "evidence": ev.evidence,
                "status": "tested",
            }
        return {"claims": claims}

    def apply_verdict(state: ModuleCState) -> dict[str, Any]:
        claims = [dict(c) for c in state["claims"]]
        # {test key: p}: one entry per distinct hypothesis ever tested.
        ledger = dict(deps.store.ledger_by_key())
        for c in claims:
            if c["status"] != "tested":
                continue
            sign = 1 if c["spec"]["expected_direction"] == "positive" else -1
            raw_p, e = c["primary_p"], c["evidence"]
            own_key = spec_hash(claim_test_key(state["symbol"], c["spec"])) or ""
            if raw_p is None:
                adj_p, family = float("nan"), len(ledger)
            else:
                # Correct for every other hypothesis; an earlier run of this same test is
                # replaced, not counted again.
                others = [p for k, p in ledger.items() if k != own_key]
                adj_p, family = adjusted_p_with_ledger(raw_p, others)
                ledger[own_key] = raw_p  # later claims in this run are corrected for this one
                # Enter it in the shared ledger immediately, so concurrent runs see it too.
                deps.store.record_test(own_key or None, raw_p)
            if c["kind"] == "event":
                outcome = decide_event_study(
                    expected_sign=sign,
                    n_events=e["n_events"],
                    adjusted_p=adj_p if adj_p == adj_p else 1.0,
                    mean_car=e["mean_car"],
                    placebo_p=e["placebo_p"] if e["placebo_p"] is not None else 1.0,
                )
            else:
                outcome = decide_coefficient(
                    expected_sign=sign,
                    estimate=e["estimate"],
                    null_value=e["null_value"],
                    adjusted_p=adj_p if adj_p == adj_p else 1.0,
                    n_obs=e["n_obs"],
                )
            c["verdict"] = {
                **outcome.as_dict(),
                "raw_p": raw_p,
                "adjusted_p": adj_p if adj_p == adj_p else None,
            }
            c["multiple_testing"] = {
                "method": "benjamini_hochberg",
                "raw_p": raw_p,
                "adjusted_p": adj_p if adj_p == adj_p else None,
                "hypotheses_in_ledger_including_this": family,
            }
        return {"claims": claims}

    def explain(state: ModuleCState) -> dict[str, Any]:
        claims = [dict(c) for c in state["claims"]]
        llm_down = False
        for c in claims:
            if c["status"] != "tested" or c.get("explanation"):
                continue
            if c["explain_attempts"] >= MAX_EXPLAIN_ATTEMPTS:
                continue
            if llm_down:
                # The model failed for an earlier claim in this pass: do not ask it again
                # for each remaining claim.
                c["explain_attempts"] = MAX_EXPLAIN_ATTEMPTS
                c["grounding_errors"] = ["LLM unavailable"]
                continue
            c["explain_attempts"] += 1
            errors = c.get("grounding_errors") or []
            error_block = ""
            if errors:
                error_block = (
                    "\n## Your previous text was rejected\n"
                    + "\n".join(f"- {x}" for x in errors)
                    + "\nRewrite it using only numbers from the RESULTS JSON.\n"
                )
            prompt = explain_prompt.render(
                claim=c["spec"].get("claim_text") or c["text"],
                verdict=str(c["verdict"]["verdict"]).upper(),
                results=json.dumps(claim_facts(c), indent=1, default=str),
                error_block=error_block,
            )
            try:
                c["draft"] = deps.llm.generate_text(
                    prompt, node="explain_stock_claim", prompt_version=explain_prompt.tag
                ).strip()
            except LLMError as exc:
                c["draft"] = None
                c["grounding_errors"] = [f"LLM error: {exc}"]
                c["explain_attempts"] = MAX_EXPLAIN_ATTEMPTS  # do not hammer a failing model
                llm_down = True
        return {"claims": claims}

    def grounding_check(state: ModuleCState) -> dict[str, Any]:
        claims = [dict(c) for c in state["claims"]]
        for c in claims:
            draft = c.pop("draft", None)
            if not draft:
                continue
            report = check_grounding(
                draft,
                {
                    "results": c["results"],
                    "verdict": c["verdict"],
                    "multiple_testing": c["multiple_testing"],
                    "spec": c["spec"],
                },
            )
            if report.ok:
                c["explanation"], c["grounding_errors"] = draft, []
            else:
                c["explanation"], c["grounding_errors"] = None, report.errors()
        return {"claims": claims}

    def persist(state: ModuleCState) -> dict[str, Any]:
        claims = [dict(c) for c in state["claims"]]
        ids: list[int] = []
        card: list[dict[str, Any]] = []
        for c in claims:
            tested = c["status"] == "tested"
            results = c.get("results") if tested else {"errors": c.get("errors")}
            tests: list[TestRecord] = []
            if tested:
                res = c["results"]
                if c["kind"] == "event":
                    tests = [
                        TestRecord(
                            "bmp_test",
                            res.get("bmp_t"),
                            res.get("bmp_p"),
                            params={"n_events": res.get("n_events")},
                        ),
                        TestRecord("patell_test", res.get("patell_z"), res.get("patell_p")),
                        TestRecord(
                            "placebo_test",
                            res.get("mean_car"),
                            (res.get("placebo") or {}).get("p_value"),
                            params={"n_draws": (res.get("placebo") or {}).get("n_draws")},
                        ),
                    ]
                else:
                    tests = [
                        TestRecord(
                            "hac_coefficient_test",
                            res.get("t_stat"),
                            res.get("p_value"),
                            params={
                                "target": res.get("target"),
                                "null_value": res.get("null_value"),
                            },
                        )
                    ]
            hyp_id = deps.store.save_hypothesis(
                HypothesisRecord(
                    module="C",
                    run_id=state.get("run_id"),
                    symbol=state["symbol"],
                    raw_claim=c["text"],
                    claim_source=c["source"],
                    spec=c.get("spec"),
                    status="completed" if tested else c["status"],
                    results=results,
                    verdict=c.get("verdict"),
                    explanation=c.get("explanation"),
                    llm_model=f"{deps.llm.name}/{deps.llm.model}",
                    tests=tests,
                    data_snapshot=(c.get("results") or {}).get("data_snapshot"),
                    engine_version=ENGINE_VERSION,
                    seed=deps.seed,
                    ledger_p=c.get("primary_p") if tested else None,
                    test_key=(
                        claim_test_key(state["symbol"], c["spec"]) if c.get("spec") else None
                    ),
                )
            )
            ids.append(hyp_id)
            card.append(
                {
                    "hypothesis_id": hyp_id,
                    "source": c["source"],
                    "claim": c["text"],
                    "test_type": (c.get("spec") or {}).get("test_type"),
                    "status": c["status"],
                    "verdict": (c.get("verdict") or {}).get("verdict"),
                    "raw_p": (c.get("verdict") or {}).get("raw_p"),
                    "adjusted_p": (c.get("verdict") or {}).get("adjusted_p"),
                    "explanation": c.get("explanation"),
                    "problems": c.get("errors") or [],
                }
            )
        ctx = state.get("context") or {}
        report = {
            "symbol": state["symbol"],
            "stock": ctx,
            "data_freshness": ctx.get("data_through"),
            "n_claims": len(card),
            "n_tested": sum(1 for x in card if x["status"] == "tested"),
            "verdict_counts": {
                v: sum(1 for x in card if x["verdict"] == v)
                for v in ("supported", "rejected", "inconclusive")
            },
            "claims": card,
        }
        return {"report": report, "hypothesis_ids": ids, "status": "completed", "claims": claims}

    def fail(state: ModuleCState) -> dict[str, Any]:
        return {"status": "failed", "error": state.get("error") or "Stock Lens run failed"}

    # ------------------------------------------------------------ routing
    def ok_or_fail(next_node: str):  # type: ignore[no-untyped-def]
        def route(state: ModuleCState) -> str:
            return "fail" if state.get("status") == "failed" else next_node

        return route

    def after_audit(state: ModuleCState) -> Literal["formalize", "run_tests"]:
        return (
            "formalize" if any(c["status"] == "invalid" for c in state["claims"]) else "run_tests"
        )

    def after_grounding(state: ModuleCState) -> Literal["explain", "persist"]:
        pending = any(
            c["status"] == "tested"
            and not c.get("explanation")
            and c["explain_attempts"] < MAX_EXPLAIN_ATTEMPTS
            for c in state["claims"]
        )
        return "explain" if pending else "persist"

    g: StateGraph[ModuleCState] = StateGraph(ModuleCState)
    for name, fn in [
        ("load_stock_context", load_stock_context),
        ("generate_claims", generate_claims),
        ("formalize", formalize),
        ("audit_spec", audit_spec),
        ("run_tests", run_tests),
        ("apply_verdict", apply_verdict),
        ("explain", explain),
        ("grounding_check", grounding_check),
        ("persist", persist),
        ("fail", fail),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "load_stock_context")
    g.add_conditional_edges(
        "load_stock_context", ok_or_fail("generate_claims"), ["generate_claims", "fail"]
    )
    g.add_conditional_edges("generate_claims", ok_or_fail("formalize"), ["formalize", "fail"])
    g.add_edge("formalize", "audit_spec")
    g.add_conditional_edges("audit_spec", after_audit)
    g.add_edge("run_tests", "apply_verdict")
    g.add_edge("apply_verdict", "explain")
    g.add_edge("explain", "grounding_check")
    g.add_conditional_edges("grounding_check", after_grounding)
    g.add_edge("persist", END)
    g.add_edge("fail", END)
    return g.compile(checkpointer=checkpointer)
