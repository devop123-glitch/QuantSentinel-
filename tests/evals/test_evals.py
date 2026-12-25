from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from backend.critic.ast_rules import analyze_source
from backend.critic.sandbox import check_code_safety
from backend.critic.scoring import findings_from_static
from backend.engine.synthetic import make_market
from backend.evals import bug_corpus_benchmark, hypothesis_benchmark
from backend.evals.bug_corpus import BUG_FINDING_TYPE, build_corpus
from backend.evals.run_all import event_study_checks

# ---------------------------------------------------------------- hypothesis benchmark


def test_benchmark_composition_is_as_documented() -> None:
    rows = hypothesis_benchmark.build_benchmark()
    assert Counter(r["category"] for r in rows) == {"planted": 20, "false": 50, "documented": 20}
    assert len({r["id"] for r in rows}) == 90
    assert rows == hypothesis_benchmark.build_benchmark()  # deterministic
    sub = Counter(hypothesis_benchmark.subgroup(r) for r in rows)
    assert sub == {
        "planted": 20,
        "random_ticker": 22,
        "random_monthly": 13,
        "wrong_direction": 5,
        "pure_noise": 5,
        "single_year": 5,
        "documented": 20,
    }
    # Ground truth is only claimed where it is known by construction.
    assert {r["ground_truth"] for r in rows if r["category"] == "documented"} == {"unknown"}


def test_placebo_signals_have_no_information_by_construction() -> None:
    prices = make_market(n_days=300, n_assets=10, seed=0).prices
    ticker = hypothesis_benchmark.placebo_signal("random_ticker", prices, 3)
    assert (ticker.nunique() == 1).all()  # one fixed score per stock
    assert ticker.iloc[0].nunique() > 5  # ...which differs across stocks
    pd.testing.assert_frame_equal(
        ticker, hypothesis_benchmark.placebo_signal("random_ticker", prices, 3)
    )
    assert not ticker.equals(hypothesis_benchmark.placebo_signal("random_ticker", prices, 4))

    monthly = hypothesis_benchmark.placebo_signal("random_monthly", prices, 1)
    by_month = monthly.groupby(monthly.index.to_period("M")).nunique()
    assert (by_month == 1).all().all()  # constant within a month
    assert monthly.iloc[:, 0].nunique() > 5  # redrawn across months
    with pytest.raises(ValueError, match="unknown placebo"):
        hypothesis_benchmark.placebo_signal("astrology", prices, 0)


def test_summary_metrics_on_a_hand_made_table() -> None:
    df = pd.DataFrame(
        [
            {
                "category": "planted",
                "subgroup": "planted",
                "verdict": "supported",
                "verdict_no_fdr": "supported",
                "raw_p": 0.001,
            },
            {
                "category": "planted",
                "subgroup": "planted",
                "verdict": "rejected",
                "verdict_no_fdr": "supported",
                "raw_p": 0.03,
            },
            {
                "category": "false",
                "subgroup": "random_ticker",
                "verdict": "rejected",
                "verdict_no_fdr": "supported",
                "raw_p": 0.04,
            },
            {
                "category": "false",
                "subgroup": "random_ticker",
                "verdict": "rejected",
                "verdict_no_fdr": "rejected",
                "raw_p": 0.60,
            },
            {
                "category": "false",
                "subgroup": "wrong_direction",
                "verdict": "rejected",
                "verdict_no_fdr": "rejected",
                "raw_p": 0.0001,
            },
            {
                "category": "false",
                "subgroup": "single_year",
                "verdict": "inconclusive",
                "verdict_no_fdr": "inconclusive",
                "raw_p": 0.5,
            },
            {
                "category": "documented",
                "subgroup": "documented",
                "verdict": "rejected",
                "verdict_no_fdr": "rejected",
                "raw_p": 0.4,
            },
            {
                "category": "documented",
                "subgroup": "documented",
                "verdict": "error",
                "verdict_no_fdr": "error",
                "raw_p": None,
            },
        ]
    )
    s = hypothesis_benchmark.summarize(df)
    assert s["n_claims"] == 8
    assert s["n_errors"] == 1
    assert s["true_acceptance_rate"] == 0.5
    assert s["true_acceptance_rate_no_fdr"] == 1.0
    assert s["false_acceptance_rate"] == 0.0
    assert s["false_acceptance_rate_no_fdr"] == 0.25
    assert s["inconclusive_rate"] == pytest.approx(1 / 7)
    assert s["documented_replication_rate"] == 0.0
    # Calibration uses only null-true claims: the wrong-direction claim (p = 0.0001) has a
    # real effect and must not count as a "false alarm" of the test.
    assert s["n_null_true"] == 2
    assert s["null_true_raw_p_below_0.05"] == 0.5


# ---------------------------------------------------------------- bug corpus


@pytest.fixture(scope="module")
def corpus() -> dict[str, tuple[str, dict[str, object]]]:
    return build_corpus()


def test_corpus_shape(corpus: dict[str, tuple[str, dict[str, object]]]) -> None:
    labels = [label for _, label in corpus.values()]
    assert sum(1 for x in labels if x["clean"]) == 10
    assert 48 <= sum(1 for x in labels if not x["clean"]) <= 60
    assert {x["bug_type"] for x in labels if not x["clean"]} == set(BUG_FINDING_TYPE)


def test_every_buggy_file_differs_from_its_clean_base_by_one_small_edit(
    corpus: dict[str, tuple[str, dict[str, object]]],
) -> None:
    for name, (source, label) in corpus.items():
        if label["clean"]:
            continue
        clean = corpus[f"{label['base']}__clean.py"][0]
        changed = set(source.splitlines()) ^ set(clean.splitlines())
        assert 1 <= len(changed) <= 8, (name, changed)
        assert isinstance(label["line"], int)


def test_clean_strategies_are_clean_and_everything_is_sandbox_safe(
    corpus: dict[str, tuple[str, dict[str, object]]],
) -> None:
    for name, (source, label) in corpus.items():
        assert check_code_safety(source) == [], name
        if label["clean"]:
            assert [
                f for f in findings_from_static(analyze_source(source)) if f["confirmed"]
            ] == [], name


def test_static_rules_find_exactly_the_injected_bug_type(
    corpus: dict[str, tuple[str, dict[str, object]]],
) -> None:
    for name, (source, label) in corpus.items():
        if label["clean"]:
            continue
        types = {
            f["finding_type"]
            for f in findings_from_static(analyze_source(source))
            if f["confirmed"]
        }
        if label["bug_type"] == "full_sample_stat":
            # By design: no static rule exists for this bug; only the canaries can find it.
            assert types == set(), name
        else:
            assert types == {label["finding_type"]}, (name, types)


def test_precision_recall_arithmetic() -> None:
    results = pd.DataFrame(
        [
            {
                "label": "lookahead",
                "bug_type": "negative_shift",
                "static": ["lookahead"],
                "executed": True,
            },
            {"label": "lookahead", "bug_type": "full_sample_stat", "static": [], "executed": True},
            {
                "label": "survivorship",
                "bug_type": "current_universe",
                "static": ["survivorship", "lookahead"],
                "executed": True,
            },
            {"label": None, "bug_type": "clean", "static": [], "executed": True},
            {"label": None, "bug_type": "clean", "static": ["lookahead"], "executed": True},
        ]
    )
    scores = bug_corpus_benchmark.score_detector(results, "static").set_index("finding_type")
    look = scores.loc["lookahead"]
    assert (look.tp, look.fp, look.fn) == (1, 2, 1)
    assert look.precision == pytest.approx(1 / 3)
    assert look.recall == 0.5
    assert scores.loc["survivorship", "recall"] == 1.0
    assert pd.isna(scores.loc["overfitting", "recall"])  # no such bug in this table: undefined
    s = bug_corpus_benchmark.summarize(results)
    assert s["static_recall"] == pytest.approx(2 / 3)
    assert s["static_clean_false_alarm_rate"] == 0.5
    assert s["static_recall_by_bug"]["full_sample_stat"] == 0.0


def test_event_study_checks_detect_planted_and_stay_quiet_otherwise() -> None:
    out = event_study_checks(n_seeds=30)
    assert out["no_effect_detection_rate"] <= 0.2
    assert out["planted_2pct_detection_rate"] >= 0.85
    assert out["planted_1pct_detection_rate"] > out["no_effect_detection_rate"]


def test_lookahead_report_counts_as_finding_a_leakage_bug_but_not_the_reverse() -> None:
    results = pd.DataFrame(
        [
            # Leakage bug; the canary can only say "lookahead": found, and not a false alarm.
            {
                "label": "data_leakage",
                "bug_type": "fit_before_split",
                "canary": ["lookahead"],
                "executed": True,
            },
            # Plain lookahead bug wrongly called "data leakage": that IS a false alarm.
            {
                "label": "lookahead",
                "bug_type": "negative_shift",
                "canary": ["data_leakage"],
                "executed": True,
            },
            {"label": None, "bug_type": "clean", "canary": [], "executed": True},
        ]
    )
    scores = bug_corpus_benchmark.score_detector(results, "canary").set_index("finding_type")
    assert scores.loc["data_leakage", "recall"] == 1.0  # found via the "lookahead" report
    assert scores.loc["lookahead", "fp"] == 0  # flagging the leakage file is correct
    assert scores.loc["data_leakage", "fp"] == 1  # mislabelling the lookahead file is not
    assert scores.loc["lookahead", "recall"] == 0.0
    assert bug_corpus_benchmark.summarize(results)["canary_recall"] == 0.5


def test_unanswered_llm_items_are_excluded_not_scored_as_misses() -> None:
    """A model that ran out of quota must not look like a model that found nothing."""
    results = pd.DataFrame(
        [
            {"label": "lookahead", "bug_type": "negative_shift", "llm": ["lookahead"]},
            {"label": "lookahead", "bug_type": "full_sample_stat", "llm": None},  # no answer
            {"label": "survivorship", "bug_type": "current_universe", "llm": None},  # no answer
            {"label": None, "bug_type": "clean", "llm": []},
            {"label": None, "bug_type": "clean", "llm": None},  # no answer
        ]
    ).assign(executed=True)
    s = bug_corpus_benchmark.summarize(results)
    assert s["llm_n_reviewed"] == 2
    assert s["llm_recall"] == 1.0  # 1 of the 1 buggy file it actually reviewed
    assert s["llm_clean_false_alarm_rate"] == 0.0
    assert set(s["llm_recall_by_bug"]) == {"negative_shift"}  # nothing claimed for the rest
    scores = bug_corpus_benchmark.score_detector(results, "llm").set_index("finding_type")
    assert (scores.loc["lookahead", "tp"], scores.loc["lookahead", "fn"]) == (1, 0)

    none_answered = results.assign(llm=None)
    s = bug_corpus_benchmark.summarize(none_answered)
    assert s["llm_n_reviewed"] == 0
    assert "llm_recall" not in s  # no number at all rather than a made-up 0%


def test_baselines_keep_unanswered_apart_from_wrong() -> None:
    from backend.agents.llm_provider import FakeProvider, LLMError
    from backend.evals import baselines

    def out_of_quota(system: str, prompt: str, schema: object) -> str:
        raise LLMError("quota exhausted")

    llm = FakeProvider(out_of_quota)
    rows = hypothesis_benchmark.load_benchmark()[:3]
    form = baselines.formalization_accuracy(llm, rows)
    assert form["correct"].isna().all()  # unanswered, not "incorrect"
    judged = baselines.judge_claims(llm, rows)
    assert (judged["llm_verdict"] == "error").all()
    assert baselines.make_code_reviewer(llm)("x = 1\n") is None


def test_report_names_the_models_that_actually_answered(tmp_path: Path) -> None:
    """With a provider chain, the model answering the probe may not answer the items."""
    from backend.agents.llm_provider import LLMCallRecord
    from backend.evals.run_all import models_that_answered, write_summary_md

    def rec(node: str, model: str, *, ok: bool = True, cached: bool = False) -> LLMCallRecord:
        return LLMCallRecord(None, node, "gemini", model, "v1", {}, "", 0, cached, ok)

    records = [
        rec("eval_probe", "main"),  # the probe is not a baseline answer
        rec("baseline_judge", "main", ok=False),  # quota used up: not an answer
        rec("baseline_judge", "lite"),
        rec("eval_formalize", "lite", cached=True),  # served from the cache: still an answer
        rec("baseline_code_review", "main"),
    ]
    models = models_that_answered(records)
    assert list(models.items()) == [("gemini/lite", 2), ("gemini/main", 1)]

    summary = {
        "engine_version": "0",
        "rules_version": "0",
        "hypotheses": {
            "n_claims": 3,
            "n_planted": 1,
            "n_false": 1,
            "n_documented": 1,
            "true_acceptance_rate": 1.0,
            "true_acceptance_rate_no_fdr": 1.0,
            "false_acceptance_rate": 0.0,
            "false_acceptance_rate_no_fdr": 0.0,
            "documented_replication_rate": 0.0,
            "inconclusive_rate": 0.0,
            "n_null_true": 1,
            "null_true_raw_p_below_0.05": 0.0,
        },
        "bug_corpus": {"n_files": 0, "n_clean": 0, "n_buggy": 0, "n_executed": 0},
        "event_study": {
            "n_seeds": 1,
            "n_events_per_run": 1,
            "no_effect_detection_rate": 0.0,
            "planted_1pct_detection_rate": 1.0,
            "planted_2pct_detection_rate": 1.0,
        },
        "llm": {
            "ran": True,
            "model": "gemini/main",
            "models": models,
            "judge_rates": {"planted": 1.0, "false": 0.5, "documented": None},
            "judge_answered": {"planted": "1 of 1", "false": "1 of 1", "documented": "0 of 1"},
            "formalization_accuracy": 1.0,
            "formalization_answered": 1,
            "n_claims": 3,
        },
        "seconds": 1.0,
    }
    path = tmp_path / "SUMMARY.md"
    write_summary_md(summary, path)
    text = path.read_text(encoding="utf-8")
    assert "`gemini/lite` (2 calls), `gemini/main` (1 calls)" in text
    assert "| LLM-only judge: documented anomalies called supported | n/a | 0 of 1 |" in text
