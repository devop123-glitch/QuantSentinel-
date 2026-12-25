"""Reproduce every headline evaluation number: `make eval` / `python -m backend.evals.run_all`.

Outputs (in `results/`):
    hypothesis_results.csv        one row per benchmark claim
    bug_corpus_results.csv        one row per corpus strategy, finding types per detector
    bug_corpus_scores.csv         precision / recall / F1 per finding type and detector
    event_study_checks.json       detection and false-positive rates over many seeds
    llm_*.csv                     LLM baselines (only when a model is reachable)
    summary.json, SUMMARY.md      headline numbers
    *.png                         charts for the README

Deterministic parts (engine, static rules, canaries) always run. LLM baselines run only if
the configured provider answers; otherwise they are recorded as "not run".
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from backend.agents.llm_provider import LLMCallRecord, MemoryCallLogger, get_provider
from backend.core.config import REPO_ROOT, get_settings
from backend.core.logging import configure_logging
from backend.data_layer.market_data import (
    CompositeMarketData,
    DbMarketData,
    MarketDataProvider,
    SyntheticMarketData,
)
from backend.engine import ENGINE_VERSION
from backend.engine.event_study import EventWindow, event_study
from backend.engine.synthetic import make_event_returns
from backend.engine.verdict_rules import RULES_VERSION
from backend.evals import baselines, bug_corpus_benchmark, hypothesis_benchmark, plots
from backend.evals.bug_corpus import write_corpus

log = logging.getLogger("h0.eval")
RESULTS_DIR = REPO_ROOT / "results"
#: The `node` names under which the three LLM baselines call the model.
BASELINE_NODES = ("baseline_judge", "eval_formalize", "baseline_code_review")


def models_that_answered(records: list[LLMCallRecord]) -> dict[str, int]:
    """Answered baseline calls per model, most used first (an answer from the cache counts).

    The provider is a chain (model 1 -> model 2 -> local model), so the model that answers
    the first probe is not necessarily the one that answers item 50. The report must name
    the model each number came from, so we count from the call log instead of assuming.
    """
    counts: dict[str, int] = {}
    for r in records:
        if r.ok and r.node in BASELINE_NODES:
            key = f"{r.provider}/{r.model}"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def event_study_checks(n_seeds: int = 200) -> dict[str, Any]:
    """Planted abnormal returns must be detected; none planted must not be (beyond 5%)."""
    window = EventWindow(ev_start=0, ev_end=1)
    out: dict[str, Any] = {"n_seeds": n_seeds, "alpha": 0.05, "n_events_per_run": 20}
    for label, effect in [("no_effect", 0.0), ("planted_1pct", 0.01), ("planted_2pct", 0.02)]:
        hits = sum(
            event_study(*make_event_returns(seed=s, abnormal_return=effect), window).bmp_p < 0.05
            for s in range(n_seeds)
        )
        out[f"{label}_detection_rate"] = hits / n_seeds
    return out


def _market() -> MarketDataProvider:
    from backend.core.db import get_sessionmaker

    return CompositeMarketData(DbMarketData(get_sessionmaker()), SyntheticMarketData())


def _fmt(x: Any, pct: bool = True) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.3f}"


def write_summary_md(summary: dict[str, Any], path: Path) -> None:
    h, b, e, llm = (
        summary["hypotheses"],
        summary["bug_corpus"],
        summary["event_study"],
        summary["llm"],
    )
    lines = [
        "# H₀ evaluation results",
        "",
        f"Engine {summary['engine_version']}, verdict rules {summary['rules_version']}. "
        f"Reproduce with `make eval`.",
        "",
        "## Hypothesis benchmark",
        "",
        f"{h['n_claims']} claims: {h['n_planted']} planted (true), {h['n_false']} false, "
        f"{h['n_documented']} documented anomalies on NIFTY 50 (truth unknown).",
        "",
        "| Metric | H₀ (with FDR ledger) | H₀ without FDR |",
        "|---|---|---|",
        f"| True acceptance rate (planted effects) | {_fmt(h['true_acceptance_rate'])} | "
        f"{_fmt(h['true_acceptance_rate_no_fdr'])} |",
        f"| False acceptance rate (false claims) | {_fmt(h['false_acceptance_rate'])} | "
        f"{_fmt(h['false_acceptance_rate_no_fdr'])} |",
        f"| Documented anomalies replicated on NIFTY 50 | "
        f"{_fmt(h['documented_replication_rate'])} | "
        f"{_fmt(h.get('documented_replication_rate_no_fdr'))} |",
        f"| Inconclusive (all claims) | {_fmt(h['inconclusive_rate'])} | — |",
        "",
        f"Calibration: among the {h['n_null_true']} claims where there is truly nothing to "
        f"find (placebo signals, pure noise), {_fmt(h['null_true_raw_p_below_0.05'])} have a "
        "raw p-value below 0.05; a calibrated test gives about 5%.",
        "",
        "## Bug corpus",
        "",
        f"{b['n_files']} strategies: {b['n_clean']} clean, {b['n_buggy']} with exactly one "
        f"injected bug; {b['n_executed']} executed in the sandbox.",
        "",
        "| Detector | Bugs found (recall) | Clean files flagged |",
        "|---|---|---|",
    ]
    names = {
        "static": "Static rules",
        "canary": "Canary tests",
        "hybrid": "Hybrid (static + canary)",
        "llm": "LLM-only review",
    }
    for det, label in names.items():
        if f"{det}_recall" in b:
            if det == "llm":
                label += f" ({b['llm_n_reviewed']} of {b['n_files']} files answered)"
            lines.append(
                f"| {label} | {_fmt(b[f'{det}_recall'])} | "
                f"{_fmt(b[f'{det}_clean_false_alarm_rate'])} |"
            )
    lines += [
        "",
        "## Event-study checks",
        "",
        f"{e['n_seeds']} simulated stocks per row, {e['n_events_per_run']} events each, "
        "BMP test at 5%.",
        "",
        "| Planted abnormal return | Detected |",
        "|---|---|",
        f"| none | {_fmt(e['no_effect_detection_rate'])} (false-positive rate) |",
        f"| 1% | {_fmt(e['planted_1pct_detection_rate'])} |",
        f"| 2% | {_fmt(e['planted_2pct_detection_rate'])} |",
        "",
        "## LLM baselines",
        "",
    ]
    if llm.get("ran"):
        models = llm.get("models") or {llm["model"]: None}
        answered_by = ", ".join(
            f"`{name}`" + (f" ({n} calls)" if n is not None else "") for name, n in models.items()
        )
        lines += [
            f"Answered by: {answered_by}. Items the model did not answer (for example when a "
            "free-tier quota ran out) are left out of the rates; the counts are shown.",
            "",
            "| Metric | Value | Answered |",
            "|---|---|---|",
            "| LLM-only judge: planted claims called supported | "
            f"{_fmt(llm['judge_rates']['planted'])} | {llm['judge_answered']['planted']} |",
            "| LLM-only judge: false claims called supported | "
            f"{_fmt(llm['judge_rates']['false'])} | {llm['judge_answered']['false']} |",
            "| LLM-only judge: documented anomalies called supported | "
            f"{_fmt(llm['judge_rates']['documented'])} | {llm['judge_answered']['documented']} |",
            "| Formalisation accuracy (signal and direction) | "
            f"{_fmt(llm['formalization_accuracy'])} | "
            f"{llm['formalization_answered']} of {llm['n_claims']} |",
        ]
    else:
        lines.append(f"Not run: {llm.get('reason')}")
    lines += ["", f"Generated in {summary['seconds']:.0f} s.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run the H0 evaluation suite")
    parser.add_argument("--skip-llm", action="store_true", help="skip LLM baselines")
    parser.add_argument("--skip-corpus", action="store_true", help="skip the bug corpus")
    parser.add_argument("--quick", action="store_true", help="fewer seeds / files (smoke run)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    configure_logging(get_settings().log_level)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary: dict[str, Any] = {"engine_version": ENGINE_VERSION, "rules_version": RULES_VERSION}

    # ---- LLM availability
    llm_calls = MemoryCallLogger()  # in memory: which model answered each baseline call
    llm = get_provider(call_logger=llm_calls)
    llm_info: dict[str, Any] = {"ran": False, "reason": "skipped with --skip-llm"}
    if not args.skip_llm:
        ready, reason = baselines.llm_ready(llm)
        llm_info = {
            "ran": ready,
            "reason": None if ready else f"no LLM reachable ({reason})",
            "model": f"{get_settings().llm_provider}/{llm.model}",
        }
    log.info("LLM baselines: %s", "will run" if llm_info["ran"] else llm_info["reason"])

    # ---- 1. hypothesis benchmark
    hypothesis_benchmark.write_benchmark()
    rows = hypothesis_benchmark.load_benchmark()
    log.info("hypothesis benchmark: %d claims", len(rows))
    hyp = hypothesis_benchmark.run_benchmark(_market(), n_boot=100 if args.quick else 300)
    if llm_info["ran"]:
        judged = baselines.judge_claims(llm, rows)
        judged.to_csv(out / "llm_judge.csv", index=False)
        hyp = hyp.merge(judged, on="id", how="left")
        ok = hyp[hyp["llm_verdict"].isin(["supported", "rejected", "inconclusive"])]
        llm_info["judge_rates"] = {
            cat: float((ok.loc[ok.category == cat, "llm_verdict"] == "supported").mean())
            if (ok.category == cat).any()
            else None
            for cat in ("planted", "false", "documented")
        }
        llm_info["judge_answered"] = {
            cat: f"{int((ok.category == cat).sum())} of {int((hyp.category == cat).sum())}"
            for cat in ("planted", "false", "documented")
        }
        form = baselines.formalization_accuracy(llm, rows)
        form.to_csv(out / "llm_formalization.csv", index=False)
        answered = form[form["correct"].notna()]
        llm_info["n_claims"] = len(form)
        llm_info["formalization_answered"] = len(answered)
        llm_info["formalization_accuracy"] = (
            float(answered["correct"].astype(bool).mean()) if len(answered) else None
        )
    hyp.to_csv(out / "hypothesis_results.csv", index=False)
    summary["hypotheses"] = hypothesis_benchmark.summarize(hyp)
    plots.acceptance_rates(
        summary["hypotheses"], out / "acceptance_rates.png", llm_info.get("judge_rates")
    )
    plots.false_claim_pvalues(hyp, out / "false_claim_pvalues.png")

    # ---- 2. bug corpus
    if args.skip_corpus:
        summary["bug_corpus"] = {"n_files": 0, "n_buggy": 0, "n_clean": 0, "n_executed": 0}
    else:
        write_corpus()
        reviewer = baselines.make_code_reviewer(llm) if llm_info["ran"] else None
        corpus = bug_corpus_benchmark.run_corpus(
            llm_reviewer=reviewer, limit=8 if args.quick else None
        )
        corpus.to_csv(out / "bug_corpus_results.csv", index=False)
        bug_corpus_benchmark.score_all(corpus).to_csv(out / "bug_corpus_scores.csv", index=False)
        summary["bug_corpus"] = bug_corpus_benchmark.summarize(corpus)
        plots.bug_recall(summary["bug_corpus"], out / "bug_recall_by_type.png")

    # ---- 3. event-study checks
    summary["event_study"] = event_study_checks(40 if args.quick else 200)
    (out / "event_study_checks.json").write_text(json.dumps(summary["event_study"], indent=1))

    if llm_info["ran"]:
        llm_info["models"] = models_that_answered(llm_calls.records)
    summary["llm"] = llm_info
    summary["seconds"] = time.perf_counter() - started
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    write_summary_md(summary, out / "SUMMARY.md")
    _maybe_upload_to_langsmith(rows, hyp)
    log.info("evaluation finished in %.0f s; results in %s", summary["seconds"], out)
    print((out / "SUMMARY.md").read_text(encoding="utf-8"))
    return summary


def _maybe_upload_to_langsmith(rows: list[dict[str, Any]], results: pd.DataFrame) -> None:
    """Optional: mirror the benchmark as a LangSmith dataset when tracing is enabled.

    The evaluation never depends on LangSmith; any failure here is logged and ignored.
    """
    import os

    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true" or not os.environ.get(
        "LANGSMITH_API_KEY"
    ):
        return
    try:
        from langsmith import Client

        client = Client()
        name = "h0-hypothesis-benchmark"
        if not client.has_dataset(dataset_name=name):
            dataset = client.create_dataset(name, description="H0 hypothesis benchmark claims")
            verdicts = results.set_index("id")["verdict"].to_dict()
            client.create_examples(
                dataset_id=dataset.id,
                inputs=[{"claim": r["claim"]} for r in rows],
                outputs=[
                    {"ground_truth": r["ground_truth"], "engine_verdict": verdicts.get(r["id"])}
                    for r in rows
                ],
            )
            log.info("uploaded benchmark to LangSmith dataset %s", name)
    except Exception as exc:
        log.warning("LangSmith upload skipped: %s", exc)


if __name__ == "__main__":
    main()
