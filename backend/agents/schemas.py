"""Structured specs the LLM must produce. Nothing an LLM writes is executed or shown to a user
until it has been parsed into one of these models *and* passed the deterministic audit.

The specs contain no statistics — only *what to test*. All numbers come from the engine.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SignalName = Literal[
    "momentum",
    "short_term_reversal",
    "volatility",
    "size_proxy",
    "earnings_surprise",
    "distance_from_52w_high",
    "beta",
]
UniverseName = Literal["NIFTY 50", "SYNTHETIC_NOISE", "SYNTHETIC_MOMENTUM"]
Direction = Literal["positive", "negative"]


class SignalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: SignalName
    params: dict[str, int] = Field(default_factory=dict)


class HypothesisSpec(BaseModel):
    """A cross-sectional claim: "stocks ranked high on <signal> out/under-perform"."""

    model_config = ConfigDict(extra="forbid")

    needs_clarification: bool = Field(
        default=False, description="True if the claim is too vague to map to a test"
    )
    clarification_question: str | None = Field(
        default=None, description="One specific question for the user when clarification is needed"
    )
    universe: UniverseName | None = None
    signal: SignalSpec | None = None
    portfolio: Literal["long_short", "long_only"] = "long_short"
    n_quantiles: int = Field(default=5, ge=2, le=10)
    holding_period_days: int = Field(default=21, ge=1, le=126, description="trading sessions")
    rebalance_days: int | None = Field(default=None, ge=1, le=126)
    expected_direction: Direction | None = Field(
        default=None,
        description="positive = stocks with HIGH signal values are claimed to outperform",
    )
    start_date: date | None = None
    end_date: date | None = None
    assumptions: list[str] = Field(
        default_factory=list, description="Choices made where the claim was not explicit"
    )

    @model_validator(mode="after")
    def _defaults(self) -> HypothesisSpec:
        if self.rebalance_days is None:
            self.rebalance_days = self.holding_period_days
        if self.needs_clarification and not self.clarification_question:
            raise ValueError("clarification_question is required when needs_clarification is true")
        return self


class StockClaimSpec(BaseModel):
    """A claim about one stock, mapped to one of four test types (Module C)."""

    model_config = ConfigDict(extra="forbid")

    testable: bool = Field(
        default=True, description="False if no available test type can evaluate the claim"
    )
    reason_not_testable: str | None = None
    symbol: str
    test_type: Literal["event_study", "factor_regression", "macro_sensitivity", "rolling_beta"]
    # event_study: {"event": "earnings", "window_start": -1, "window_end": 5,
    #               "surprise_filter": "positive"|"negative"|"all"}
    # factor_regression: {"factor": "market"|"sector"|"smb"|"hml"|"wml", "null_value": 0 or 1}
    # macro_sensitivity: {"macro": "india_vix"|"usdinr"}
    # rolling_beta: {"window": 252, "null_value": 1}
    parameters: dict[str, Any] = Field(default_factory=dict)
    expected_direction: Direction
    claim_text: str = Field(description="The claim restated in one precise sentence")


class ProposedClaims(BaseModel):
    """Output of the news agent: at most five testable claims suggested by recent headlines."""

    model_config = ConfigDict(extra="forbid")
    claims: list[str] = Field(default_factory=list, max_length=5)


class ReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    finding_type: Literal[
        "lookahead",
        "survivorship",
        "data_leakage",
        "overfitting",
        "missing_costs",
        "unadjusted_prices",
        "other",
    ]
    line_no: int | None = None
    description: str
    suggested_fix: str


class CodeReview(BaseModel):
    """Output of the LLM code reviewer (Module B). Findings are *claims* until verified."""

    model_config = ConfigDict(extra="forbid")
    findings: list[ReviewFinding] = Field(default_factory=list, max_length=10)
