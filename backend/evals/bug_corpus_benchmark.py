"""Bug-corpus benchmark: precision and recall of each detector, per bug type.

Detectors compared on the same files:
- **static**  — AST rules only (no execution);
- **canary**  — dynamic tests only (execution, no code inspection);
- **hybrid**  — static ∪ canary (what the Backtest Critic reports as confirmed findings);
- **llm**     — an LLM reviewing the code with no tools (the baseline), when a model is available.

A file counts as *flagged with type T* by a detector if the detector reports a confirmed
finding of that type. For finding type T:
    recall    = share of files whose injected bug has type T in which the bug was found
    precision = share of files flagged with T for which T is a correct description
Clean files and files with an unrelated bug count against precision when flagged with T.

Data leakage (a model fitted on the evaluation period) is a kind of lookahead: the weights
depend on the future. The future-scramble canary sees exactly that and reports "lookahead".
So for a data-leakage bug a "lookahead" report counts as finding it, and is not a false alarm
(`ACCEPTED` below). The reverse does not hold: calling a plain lookahead bug "data leakage"
would be wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from backend.critic.ast_rules import analyze_source, extract_param_grid
from backend.critic.canaries import overfit_analysis, run_baseline, run_canaries
from backend.critic.scoring import findings_from_canaries, findings_from_static
from backend.engine.synthetic import make_market
from backend.evals.bug_corpus import BUG_FINDING_TYPE, load_corpus

FINDING_TYPES = sorted(set(BUG_FINDING_TYPE.values()))
LlmReviewer = Callable[[str], set[str] | None]  # None: the model gave no answer
#: Reported finding types that correctly describe a bug with the given label.
ACCEPTED: dict[str, set[str]] = {"data_leakage": {"data_leakage", "lookahead"}}


def accepted(label: object) -> set[str]:
    if not isinstance(label, str):
        return set()  # clean file: nothing is a correct finding
    return ACCEPTED.get(label, {label})


def bug_found(label: object, reported: list[str]) -> bool:
    return bool(accepted(label) & set(reported))


def static_types(code: str) -> set[str]:
    return {f["finding_type"] for f in findings_from_static(analyze_source(code)) if f["confirmed"]}


def canary_types(
    code: str, prices: pd.DataFrame, *, timeout_s: float = 120.0
) -> tuple[set[str], dict[str, Any]]:
    """Finding types supported by dynamic evidence, plus diagnostics."""
    eval_start = prices.index[260]
    art, res, scramble = run_baseline(code, prices, None, eval_start, timeout_s=timeout_s)
    info: dict[str, Any] = {"executed": bool(res.ok and art.base_pit is not None)}
    if not info["executed"] or scramble is None:
        info["error"] = res.error or res.op_error("base_pit")
        return set(), info
    grid = extract_param_grid(code)
    canaries, _ = run_canaries(code, art, param_grid=grid, timeout_s=timeout_s)
    failed = [scramble, *canaries]
    types = {f["finding_type"] for f in findings_from_canaries(failed)}
    overfit = overfit_analysis(art, None)
    info |= {
        "pbo": overfit.get("pbo"),
        "deflated_sharpe": overfit.get("deflated_sharpe"),
        "n_trials": overfit.get("n_trials"),
        "failed_canaries": [c.name for c in failed if c.status == "fail"],
    }
    if (
        grid
        and overfit.get("pbo") is not None
        and (overfit["pbo"] > 0.5 or (overfit.get("deflated_sharpe") or 1.0) < 0.95)
    ):
        types.add("overfitting")
    return types, info


def run_corpus(
    *,
    llm_reviewer: LlmReviewer | None = None,
    limit: int | None = None,
    timeout_s: float = 120.0,
) -> pd.DataFrame:
    """One row per corpus file with the finding types each detector reported."""
    prices = make_market(n_days=1300, n_assets=25, seed=3).prices
    rows = []
    for name, (code, label) in list(load_corpus().items())[:limit]:
        s_types = static_types(code)
        c_types, info = canary_types(code, prices, timeout_s=timeout_s)
        row: dict[str, Any] = {
            "file": name,
            "base": label["base"],
            "bug_type": label["bug_type"] or "clean",
            "label": label["finding_type"],
            "static": sorted(s_types),
            "canary": sorted(c_types),
            "hybrid": sorted(s_types | c_types),
            **info,
        }
        if llm_reviewer is not None:
            reviewed = llm_reviewer(code)
            # None = the model did not answer (kept apart from "found nothing").
            row["llm"] = None if reviewed is None else sorted(reviewed)
        rows.append(row)
    return pd.DataFrame(rows)


def score_detector(results: pd.DataFrame, detector: str) -> pd.DataFrame:
    """Precision / recall / F1 per finding type for one detector column."""
    results = _answered(results, detector)
    out = []
    for ftype in FINDING_TYPES:
        flagged = results[detector].apply(lambda types, t=ftype: t in types)
        positive = results["label"] == ftype
        # Was the bug found (by any accepted description)? Is a flag of this type correct?
        found = results.apply(lambda r, d=detector: bug_found(r["label"], r[d]), axis=1)
        correct_flag = results["label"].apply(lambda lab, t=ftype: t in accepted(lab))
        tp = int((positive & found).sum())
        fn = int((positive & ~found).sum())
        fp = int((flagged & ~correct_flag).sum())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision and recall
            else (0.0 if precision is not None and recall is not None else None)
        )
        out.append(
            {
                "detector": detector,
                "finding_type": ftype,
                "n_bugs": int(positive.sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return pd.DataFrame(out)


def _answered(results: pd.DataFrame, detector: str) -> pd.DataFrame:
    """Rows where this detector produced an answer (only the LLM can fail to)."""
    return results[results[detector].apply(lambda v: isinstance(v, list))]


def score_all(results: pd.DataFrame) -> pd.DataFrame:
    detectors = [d for d in ("static", "canary", "hybrid", "llm") if d in results.columns]
    return pd.concat([score_detector(results, d) for d in detectors], ignore_index=True)


def summarize(results: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers: bug-level recall and clean-file false-alarm rate per detector."""
    all_buggy = results[results["bug_type"] != "clean"]
    all_clean = results[results["bug_type"] == "clean"]
    out: dict[str, Any] = {
        "n_files": len(results),
        "n_buggy": len(all_buggy),
        "n_clean": len(all_clean),
        "n_executed": int(results["executed"].sum()),
    }
    for det in ("static", "canary", "hybrid", "llm"):
        if det not in results.columns:
            continue
        buggy, clean = _answered(all_buggy, det), _answered(all_clean, det)
        if det == "llm":
            out["llm_n_reviewed"] = len(buggy) + len(clean)
            if not len(buggy):
                continue
        found = buggy.apply(lambda r, d=det: bug_found(r["label"], r[d]), axis=1)
        out[f"{det}_recall"] = float(found.mean()) if len(buggy) else None
        out[f"{det}_clean_false_alarm_rate"] = (
            float(clean[det].apply(bool).mean()) if len(clean) else None
        )
        # Per injected bug kind (finer than finding type): which kinds does this detector miss?
        out[f"{det}_recall_by_bug"] = {
            bug: float(found[buggy["bug_type"] == bug].mean())
            for bug in sorted(buggy["bug_type"].unique())
        }
    return out
