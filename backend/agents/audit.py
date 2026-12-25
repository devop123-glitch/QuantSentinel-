"""Deterministic audit of an LLM-produced HypothesisSpec.

Pydantic guarantees the *shape* of a spec; this audit guarantees it is *runnable and honest*
against the actual data: whitelisted signal with in-bounds parameters, data that exists,
dates that do not reach into the future or into the survivorship-biased past, and enough
stocks per portfolio. Errors are fed back to the LLM (up to three times); if it cannot
produce a valid spec, the run fails cleanly instead of testing something else than asked.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from backend.agents.schemas import HypothesisSpec
from backend.data_layer.market_data import UniverseData
from backend.engine.signals import SIGNAL_REGISTRY, SignalError, validate_signal_params

MIN_TEST_SESSIONS = 126  # below this there is nothing meaningful to test


@dataclass
class ResolvedSpec:
    """The spec with every default filled in — exactly what the engine will run."""

    universe: str
    signal_name: str
    signal_params: dict[str, int]
    long_short: bool
    n_quantiles: int
    rebalance_every: int
    direction: int
    start: dt.date
    end: dt.date
    min_assets: int


@dataclass
class AuditResult:
    errors: list[str] = field(default_factory=list)
    resolved: ResolvedSpec | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def audit_hypothesis_spec(spec: HypothesisSpec, data: UniverseData | None) -> AuditResult:
    errors: list[str] = []
    if spec.universe is None:
        errors.append("universe is missing")
    if spec.signal is None:
        errors.append("signal is missing")
    if spec.expected_direction is None:
        errors.append("expected_direction is missing (positive or negative)")
    if data is None and spec.universe is not None:
        errors.append(f"universe '{spec.universe}' has no data available")
    if errors or data is None or spec.signal is None or spec.universe is None:
        return AuditResult(errors)

    # --- signal: whitelist, parameter bounds, required inputs present
    params: dict[str, int] = {}
    try:
        params = validate_signal_params(spec.signal.name, dict(spec.signal.params))
    except SignalError as exc:
        errors.append(str(exc))
    if spec.signal.name not in data.available_signals():
        errors.append(
            f"signal '{spec.signal.name}' cannot be computed for {data.name}: required data is "
            f"not available. Computable signals: {data.available_signals()}"
        )

    # --- rebalancing
    if spec.rebalance_days != spec.holding_period_days:
        errors.append(
            "rebalance_days must equal holding_period_days (overlapping holding periods are "
            "not supported); leave rebalance_days null"
        )

    # --- dates
    warmup = SIGNAL_REGISTRY[spec.signal.name].warmup(params) if params else 0
    first_usable = data.prices.index[min(warmup, len(data.prices) - 1)].date()
    earliest = max(first_usable, data.coverage_start or first_usable)
    if spec.signal.name == "earnings_surprise" and data.surprise is not None:
        valid = data.surprise.dropna(how="all")
        if not valid.empty:
            earliest = max(earliest, valid.index[0].date())
    start = spec.start_date or earliest
    end = spec.end_date or data.data_end
    if spec.end_date and spec.end_date > data.data_end:
        errors.append(
            f"end_date {spec.end_date} is after the last available data date {data.data_end} "
            "(future data cannot be tested)"
        )
    if spec.start_date and spec.start_date < earliest:
        reason = (
            f"point-in-time index membership is only known from {data.coverage_start}; an "
            "earlier start would introduce survivorship bias"
            if data.coverage_start and data.coverage_start >= first_usable
            else f"the signal needs {warmup} sessions of history first"
        )
        errors.append(f"start_date {spec.start_date} is too early: {reason}. Earliest: {earliest}")
    if start >= end:
        errors.append(f"start_date {start} must be before end_date {end}")
    else:
        n_sessions = int(
            ((data.prices.index.date >= start) & (data.prices.index.date <= end)).sum()
        )
        if n_sessions < MIN_TEST_SESSIONS:
            errors.append(
                f"only {n_sessions} trading sessions between {start} and {end}; "
                f"need at least {MIN_TEST_SESSIONS}"
            )

    # --- portfolio breadth: at least two stocks per quantile
    if data.membership is not None:
        breadth = int(data.membership.sum(axis=1).median())
    else:
        breadth = int(data.prices.shape[1])
    min_assets = max(2 * spec.n_quantiles, 10)
    if breadth < min_assets:
        errors.append(
            f"{data.name} has about {breadth} stocks; n_quantiles={spec.n_quantiles} needs at "
            f"least {min_assets}. Use fewer quantiles."
        )

    if errors:
        return AuditResult(errors)
    return AuditResult(
        resolved=ResolvedSpec(
            universe=spec.universe,
            signal_name=spec.signal.name,
            signal_params=params,
            long_short=spec.portfolio == "long_short",
            n_quantiles=spec.n_quantiles,
            rebalance_every=spec.holding_period_days,
            direction=1 if spec.expected_direction == "positive" else -1,
            start=start,
            end=end,
            min_assets=min_assets,
        )
    )
