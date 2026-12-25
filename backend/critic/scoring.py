"""Findings, verification of LLM claims, and the trust score.

Trust score (0–100), version ``TRUST_SCORE_VERSION``. Start at 100 and subtract:

  Confirmed problems, once per problem type (the worst severity found for that type):
      critical  −30      high  −20      medium  −10      low  −3
  A problem type counts as *confirmed* when a static rule located it in the code or a
  canary measured it. Static and dynamic evidence for the same type is not double-counted.

  Overfitting evidence:
      PBO > 0.5  −20         PBO in (0.3, 0.5]  −10
      Deflated Sharpe < 0.5  −15      Deflated Sharpe in [0.5, 0.95)  −8

  Performance did not survive honest re-scoring (original Sharpe > 0.5 and the corrected
  Sharpe is less than half of it): −15. No corrected Sharpe could be computed: −15.

  Unverified LLM suggestions: −2 each, at most −6. They cost little on purpose: an LLM's
  unsupported opinion must not be able to sink (or save) a strategy.

The score is clamped to [0, 100]. It is a *summary of evidence about the backtest's
reliability*, not a prediction of future returns.
"""

from __future__ import annotations

from typing import Any

from backend.critic.ast_rules import SEVERITY_ORDER, StaticFinding
from backend.critic.canaries import CanaryResult

TRUST_SCORE_VERSION = "1.0.0"
SEVERITY_PENALTY = {"critical": 30, "high": 20, "medium": 10, "low": 3, "info": 0}
CANARY_SEVERITY = {
    "future_scramble": "critical",
    "noise": "critical",
    "lag": "high",
    "survivorship": "high",
}

# Which evidence can confirm an LLM-proposed finding of each type.
SUPPORTING_RULES: dict[str, set[str]] = {
    "lookahead": {"negative_shift", "centered_rolling", "backward_fill", "same_bar_execution"},
    "survivorship": {"current_universe"},
    "data_leakage": {"fit_before_split"},
    "overfitting": {"parameter_grid"},
    "missing_costs": {"missing_costs"},
    "unadjusted_prices": {"unadjusted_prices"},
}
SUPPORTING_CANARIES: dict[str, set[str]] = {
    "lookahead": {"future_scramble", "noise", "lag"},
    "data_leakage": {"future_scramble"},
    "survivorship": {"survivorship"},
}


def findings_from_static(static: list[StaticFinding]) -> list[dict[str, Any]]:
    return [
        {
            "finding_type": f.finding_type,
            "rule": f.rule,
            "severity": f.severity,
            "line_no": f.line_no,
            "message": f.message,
            "evidence": f.evidence,
            # "info" findings (e.g. a small parameter grid) are observations, not problems.
            "confirmed": f.severity != "info",
            "detector": "static",
        }
        for f in static
    ]


def findings_from_canaries(canaries: list[CanaryResult]) -> list[dict[str, Any]]:
    return [
        {
            "finding_type": c.finding_type,
            "rule": f"canary_{c.name}",
            "severity": CANARY_SEVERITY.get(c.name, "high"),
            "line_no": None,
            "message": c.summary,
            "evidence": c.metrics,
            "confirmed": True,
            "detector": "canary",
        }
        for c in canaries
        if c.status == "fail"
    ]


def verify_llm_findings(
    llm_findings: list[dict[str, Any]],
    static: list[StaticFinding],
    canaries: list[CanaryResult],
    overfit: dict[str, Any],
) -> list[dict[str, Any]]:
    """Mark each LLM finding confirmed only if deterministic evidence supports its type.

    The LLM can point at things; it cannot convict. A finding with no supporting static rule
    or failed canary is kept, but labelled "possible issue, unverified".
    """
    static_rules = {f.rule for f in static if f.severity != "info"}
    failed = {c.name for c in canaries if c.status == "fail"}
    overfit_evidence = (overfit.get("pbo") is not None and overfit["pbo"] > 0.5) or (
        overfit.get("deflated_sharpe") is not None and overfit["deflated_sharpe"] < 0.95
    )
    out = []
    for f in llm_findings:
        ftype = f.get("finding_type", "other")
        by_rules = sorted(SUPPORTING_RULES.get(ftype, set()) & static_rules)
        by_canaries = sorted(SUPPORTING_CANARIES.get(ftype, set()) & failed)
        support = [f"static:{r}" for r in by_rules] + [f"canary:{c}" for c in by_canaries]
        if ftype == "overfitting" and overfit_evidence:
            support.append("overfit_analysis")
        confirmed = bool(support)
        out.append(
            {
                "finding_type": ftype,
                "rule": "llm_review",
                "severity": "medium" if confirmed else "low",
                "line_no": f.get("line_no"),
                "message": f.get("description", ""),
                "evidence": {
                    "suggested_fix": f.get("suggested_fix", ""),
                    "supported_by": support,
                    "label": "confirmed by deterministic evidence"
                    if confirmed
                    else "possible issue, unverified",
                },
                "confirmed": confirmed,
                "detector": "llm",
            }
        )
    return out


def trust_score(
    findings: list[dict[str, Any]],
    overfit: dict[str, Any],
    original_sharpe: float | None,
    corrected_sharpe: float | None,
) -> tuple[float, list[dict[str, Any]]]:
    """Return (score, itemised deductions) following the formula in the module docstring."""
    deductions: list[dict[str, Any]] = []
    worst: dict[str, str] = {}
    for f in findings:
        if not f["confirmed"] or f["detector"] == "llm":
            continue  # LLM findings never add a full penalty, even when corroborated
        t, sev = f["finding_type"], f["severity"]
        if t not in worst or SEVERITY_ORDER[sev] < SEVERITY_ORDER[worst[t]]:
            worst[t] = sev
    for t, sev in sorted(worst.items()):
        if SEVERITY_PENALTY[sev]:
            deductions.append({"reason": f"confirmed {t} ({sev})", "points": SEVERITY_PENALTY[sev]})

    pbo, dsr = overfit.get("pbo"), overfit.get("deflated_sharpe")
    if pbo is not None:
        if pbo > 0.5:
            deductions.append(
                {"reason": "probability of backtest overfitting above 0.5", "points": 20}
            )
        elif pbo > 0.3:
            deductions.append(
                {"reason": "probability of backtest overfitting above 0.3", "points": 10}
            )
    if dsr is not None:
        if dsr < 0.5:
            deductions.append({"reason": "deflated Sharpe ratio below 0.5", "points": 15})
        elif dsr < 0.95:
            deductions.append({"reason": "deflated Sharpe ratio below 0.95", "points": 8})

    if corrected_sharpe is None:
        deductions.append(
            {"reason": "no honest (corrected) Sharpe could be computed", "points": 15}
        )
    elif (
        original_sharpe is not None
        and original_sharpe > 0.5
        and (corrected_sharpe < 0.5 * original_sharpe)
    ):
        deductions.append(
            {"reason": "less than half the Sharpe survives honest re-scoring", "points": 15}
        )

    unverified = sum(1 for f in findings if f["detector"] == "llm" and not f["confirmed"])
    if unverified:
        deductions.append(
            {
                "reason": f"{unverified} unverified LLM suggestion(s)",
                "points": min(6, 2 * unverified),
            }
        )
    score = max(0.0, min(100.0, 100.0 - sum(d["points"] for d in deductions)))
    return score, deductions
