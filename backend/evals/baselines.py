"""LLM-only baselines: what you get if you just ask the model, with no engine.

- `judge_claims`: the model is given each benchmark claim and asked for a verdict from its own
  knowledge. Compared with H₀'s acceptance rates on the same claims.
- `formalization_accuracy`: does the formalise step map a claim to the right signal and
  direction? (This measures the LLM part of Module A, separately from the statistics.)
- `make_code_reviewer`: the model reviews strategy code with no static rules or canaries.

All of these need a working LLM. `llm_ready` checks that first; when no model is reachable the
evaluation records "not run" instead of inventing numbers. The same rule applies item by item:
a claim or file the model did not answer (quota used up, outage) is recorded as unanswered and
left out of every rate. It is never scored as a wrong answer. Answers are cached on disk, so a
run stopped by a daily quota continues from where it stopped the next time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from backend.agents.llm_provider import LLMError, LLMProvider
from backend.agents.module_a_graph import describe_signals
from backend.agents.prompt_loader import load_prompt
from backend.agents.schemas import CodeReview, HypothesisSpec

log = logging.getLogger(__name__)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    verdict: Literal["supported", "rejected", "inconclusive"]
    confidence: float = Field(ge=0, le=1)
    reason: str = ""


def llm_ready(llm: LLMProvider) -> tuple[bool, str]:
    """One tiny call to find out whether the configured model answers at all."""
    try:
        text = llm.generate_text(
            "Reply with the single word: ready", node="eval_probe", prompt_version="probe.v1"
        )
    except LLMError as exc:
        return False, str(exc)[:300]
    return bool(text.strip()), "ok"


def judge_claims(llm: LLMProvider, rows: list[dict[str, Any]]) -> pd.DataFrame:
    prompt = load_prompt("baseline_judge")
    out = []
    for row in rows:
        try:
            v = llm.generate_structured(
                prompt.render(claim=row["claim"]),
                JudgeVerdict,
                node="baseline_judge",
                prompt_version=prompt.tag,
            )
            out.append(
                {
                    "id": row["id"],
                    "llm_verdict": v.verdict,
                    "llm_confidence": v.confidence,
                    "llm_reason": v.reason,
                }
            )
        except LLMError as exc:
            log.warning("judge failed for %s: %s", row["id"], exc)
            out.append(
                {
                    "id": row["id"],
                    "llm_verdict": "error",
                    "llm_confidence": None,
                    "llm_reason": str(exc)[:200],
                }
            )
    return pd.DataFrame(out)


def formalization_accuracy(llm: LLMProvider, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Compare the LLM's spec with the gold spec of each claim.

    Whitelist claims: correct if signal and direction match. Placebo claims (lottery draws,
    arbitrary characteristics) are not expressible with whitelisted signals, so the correct
    behaviour is to ask for clarification rather than force them onto a real signal.
    """
    prompt = load_prompt("formalize_hypothesis")
    universes = (
        "- NIFTY 50: the 50 largest NSE stocks, with point-in-time membership\n"
        "- SYNTHETIC_NOISE: simulated stocks with no predictability\n"
        "- SYNTHETIC_MOMENTUM: simulated stocks with a planted momentum effect"
    )
    out = []
    for row in rows:
        gold = row["spec"]
        rec: dict[str, Any] = {
            "id": row["id"],
            "category": row["category"],
            "gold_signal": gold["signal"],
            "gold_direction": gold["direction"],
        }
        try:
            spec = llm.generate_structured(
                prompt.render(
                    universes=universes,
                    signals=describe_signals(),
                    claim=row["claim"],
                    clarification_block="",
                    error_block="",
                ),
                HypothesisSpec,
                node="eval_formalize",
                prompt_version=prompt.tag,
            )
        except LLMError as exc:
            # Unanswered, not wrong: None keeps it out of the accuracy.
            out.append({**rec, "correct": None, "outcome": f"error: {str(exc)[:120]}"})
            continue
        if gold["kind"] != "whitelist":
            rec["correct"] = bool(spec.needs_clarification)
            rec["outcome"] = (
                "asked for clarification"
                if spec.needs_clarification
                else (f"forced onto {spec.signal.name if spec.signal else None}")
            )
        else:
            got_signal = spec.signal.name if spec.signal else None
            rec["correct"] = (
                not spec.needs_clarification
                and got_signal == gold["signal"]
                and spec.expected_direction == gold["direction"]
            )
            rec["outcome"] = (
                "asked for clarification"
                if spec.needs_clarification
                else f"{got_signal}/{spec.expected_direction}"
            )
        out.append(rec)
    return pd.DataFrame(out)


def make_code_reviewer(llm: LLMProvider) -> Callable[[str], set[str] | None]:
    """Return a function mapping strategy source to the set of finding types the LLM reports.

    The function returns None when the model gave no answer, which is different from an empty
    set ("reviewed and found nothing").
    """
    prompt = load_prompt("baseline_code_review")

    def review(code: str) -> set[str] | None:
        numbered = "\n".join(f"{i:>4}: {line}" for i, line in enumerate(code.splitlines(), 1))
        try:
            out = llm.generate_structured(
                prompt.render(code=numbered),
                CodeReview,
                node="baseline_code_review",
                prompt_version=prompt.tag,
            )
        except LLMError as exc:
            log.warning("LLM code review failed: %s", exc)
            return None
        return {f.finding_type for f in out.findings if f.finding_type != "other"}

    return review
