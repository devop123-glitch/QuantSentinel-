"""Deterministic verdict rules (versioned; the version is stored with every verdict).

Strategy hypotheses (Module A) are **Supported** only if ALL hold:
  R1  sample is large enough (else Inconclusive)
  R2  FDR-adjusted p-value < alpha
  R3  full-sample mean net return has the claimed sign
  R4  out-of-sample mean has the claimed sign
  R5  mean net return at 2× costs still has the claimed sign
  R6  at least one regime half (high/low VIX or bull/bear) shows the claimed sign
Otherwise **Rejected**: the evidence does not support the claim as stated.

Stock claims (Module C):
  event study   — Supported iff enough events, adjusted BMP p < alpha, mean CAR has the
                  claimed sign, and placebo p < alpha.
  coefficient   — Supported iff enough observations, adjusted p < alpha for H0: b = b0, and
                  the estimate lies on the claimed side of b0.

"Rejected" means "not supported by this test on this data", not "proven false"; the
explanation layer is instructed to say so.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum

RULES_VERSION = "1.0.0"


class Verdict(StrEnum):
    SUPPORTED = "supported"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Reason:
    code: str
    passed: bool
    detail: str


@dataclass
class VerdictOutcome:
    verdict: Verdict
    reasons: list[Reason] = field(default_factory=list)
    rules_version: str = RULES_VERSION

    def as_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "rules_version": self.rules_version,
            "reasons": [asdict(r) for r in self.reasons],
        }


def _sign_ok(value: float | None, expected_sign: int) -> bool:
    return value is not None and value == value and value * expected_sign > 0


@dataclass(frozen=True)
class StrategyEvidence:
    expected_sign: int  # +1 or -1: sign of the claimed effect in the long-short return
    n_obs: int
    n_rebalances: int
    oos_n: int
    adjusted_p: float
    full_mean: float
    oos_mean: float | None
    net_2x_mean: float
    regime_means: dict[str, float | None]


@dataclass(frozen=True)
class StrategyThresholds:
    alpha: float = 0.05
    min_obs: int = 504  # ~2 years of daily returns
    min_rebalances: int = 12
    min_oos_obs: int = 126  # ~6 months


def decide_strategy(ev: StrategyEvidence, th: StrategyThresholds | None = None) -> VerdictOutcome:
    th = th or StrategyThresholds()
    reasons: list[Reason] = []
    enough = (
        ev.n_obs >= th.min_obs
        and ev.n_rebalances >= th.min_rebalances
        and ev.oos_n >= th.min_oos_obs
    )
    reasons.append(
        Reason(
            "R1_sample_size",
            enough,
            f"{ev.n_obs} daily returns, {ev.n_rebalances} rebalances, {ev.oos_n} OOS days "
            f"(need {th.min_obs}, {th.min_rebalances}, {th.min_oos_obs})",
        )
    )
    if not enough:
        return VerdictOutcome(Verdict.INCONCLUSIVE, reasons)

    checks = [
        Reason(
            "R2_significance",
            ev.adjusted_p < th.alpha,
            f"FDR-adjusted p = {ev.adjusted_p:.4g} vs alpha {th.alpha}",
        ),
        Reason(
            "R3_full_sample_sign",
            _sign_ok(ev.full_mean, ev.expected_sign),
            "full-sample mean net return has the claimed sign",
        ),
        Reason(
            "R4_out_of_sample_sign",
            _sign_ok(ev.oos_mean, ev.expected_sign),
            "out-of-sample mean has the claimed sign",
        ),
        Reason(
            "R5_survives_2x_costs",
            _sign_ok(ev.net_2x_mean, ev.expected_sign),
            "mean return at 2x transaction costs has the claimed sign",
        ),
        Reason(
            "R6_regime_robustness",
            any(_sign_ok(v, ev.expected_sign) for v in ev.regime_means.values()),
            "at least one regime half shows the claimed sign",
        ),
    ]
    reasons += checks
    verdict = Verdict.SUPPORTED if all(c.passed for c in checks) else Verdict.REJECTED
    return VerdictOutcome(verdict, reasons)


def decide_event_study(
    *,
    expected_sign: int,
    n_events: int,
    adjusted_p: float,
    mean_car: float,
    placebo_p: float,
    alpha: float = 0.05,
    min_events: int = 8,
) -> VerdictOutcome:
    reasons = [
        Reason(
            "E1_event_count",
            n_events >= min_events,
            f"{n_events} usable events (need {min_events})",
        )
    ]
    if n_events < min_events:
        return VerdictOutcome(Verdict.INCONCLUSIVE, reasons)
    checks = [
        Reason("E2_significance", adjusted_p < alpha, f"FDR-adjusted BMP p = {adjusted_p:.4g}"),
        Reason("E3_sign", _sign_ok(mean_car, expected_sign), "mean CAR has the claimed sign"),
        Reason(
            "E4_placebo",
            placebo_p < alpha,
            f"placebo p = {placebo_p:.4g}: reaction is unusual versus random dates",
        ),
    ]
    reasons += checks
    return VerdictOutcome(
        Verdict.SUPPORTED if all(c.passed for c in checks) else Verdict.REJECTED, reasons
    )


def decide_coefficient(
    *,
    expected_sign: int,
    estimate: float,
    null_value: float,
    adjusted_p: float,
    n_obs: int,
    alpha: float = 0.05,
    min_obs: int = 250,
) -> VerdictOutcome:
    reasons = [Reason("C1_sample_size", n_obs >= min_obs, f"{n_obs} observations (need {min_obs})")]
    if n_obs < min_obs:
        return VerdictOutcome(Verdict.INCONCLUSIVE, reasons)
    checks = [
        Reason(
            "C2_significance",
            adjusted_p < alpha,
            f"FDR-adjusted p = {adjusted_p:.4g} for H0: coefficient = {null_value:g}",
        ),
        Reason(
            "C3_direction",
            _sign_ok(estimate - null_value, expected_sign),
            f"estimate is on the claimed side of {null_value:g}",
        ),
    ]
    reasons += checks
    return VerdictOutcome(
        Verdict.SUPPORTED if all(c.passed for c in checks) else Verdict.REJECTED, reasons
    )
