"""Research tables (spec section 6): hypotheses, test runs, verdicts, the FDR ledger,
strategies and their findings/scores, the LLM audit log, and run tracking."""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base
from backend.db.types import JSONType


class Run(Base):
    """One execution of a module graph; polled by the UI for live progress."""

    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # uuid4, also the thread id
    module: Mapped[str] = mapped_column(String(8))  # A | B | C
    status: Mapped[str] = mapped_column(String(32), index=True)
    current_node: Mapped[str | None] = mapped_column(String(64))
    events: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list)
    input: Mapped[dict[str, Any]] = mapped_column(JSONType)
    question: Mapped[str | None] = mapped_column(Text)  # pending clarification question
    result_id: Mapped[int | None] = mapped_column(Integer)  # hypothesis / strategy id
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Hypothesis(Base):
    __tablename__ = "hypotheses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str | None] = mapped_column(String(36), index=True)
    module: Mapped[str] = mapped_column(String(8))
    symbol: Mapped[str | None] = mapped_column(String(32), index=True)  # Module C claims
    raw_claim: Mapped[str] = mapped_column(Text)
    claim_source: Mapped[str | None] = mapped_column(String(16))  # user | news | template
    spec_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    spec_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32))
    results_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    explanation: Mapped[str | None] = mapped_column(Text)
    llm_model: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class TestRun(Base):
    __tablename__ = "test_runs"
    __test__ = False  # not a pytest class
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    hypothesis_id: Mapped[int] = mapped_column(ForeignKey("hypotheses.id", ondelete="CASCADE"))
    test_name: Mapped[str] = mapped_column(String(64))
    statistic: Mapped[float | None] = mapped_column(Float)
    p_value: Mapped[float | None] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)
    params_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    data_snapshot: Mapped[str | None] = mapped_column(String(256))
    engine_version: Mapped[str] = mapped_column(String(16))
    seed: Mapped[int | None] = mapped_column(Integer)

    __table_args__ = (Index("ix_test_runs_hypothesis", "hypothesis_id"),)


class VerdictRow(Base):
    __tablename__ = "verdicts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    hypothesis_id: Mapped[int] = mapped_column(
        ForeignKey("hypotheses.id", ondelete="CASCADE"), unique=True
    )
    verdict: Mapped[str] = mapped_column(String(16), index=True)
    raw_p: Mapped[float | None] = mapped_column(Float)
    adjusted_p: Mapped[float | None] = mapped_column(Float)
    rules_version: Mapped[str] = mapped_column(String(16))
    reasons_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONType)


class FdrLedgerEntry(Base):
    """One entry per distinct hypothesis ever tested: the denominator of the FDR.

    ``spec_hash`` identifies *what was tested* (see `HypothesisRecord.test_key`). The entry is
    written the moment a test produces its p-value — before any explanation is generated — so
    concurrent runs correct for each other, and it is updated (not duplicated) when the same
    hypothesis is tested again.
    """

    __tablename__ = "fdr_ledger"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    spec_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    hypothesis_id: Mapped[int | None] = mapped_column(
        ForeignKey("hypotheses.id", ondelete="SET NULL")
    )
    p_value: Mapped[float] = mapped_column(Float)
    tested_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Strategy(Base):
    __tablename__ = "strategies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str | None] = mapped_column(String(36), index=True)
    name: Mapped[str] = mapped_column(String(256))
    code: Mapped[str] = mapped_column(Text)
    code_hash: Mapped[str] = mapped_column(String(64), index=True)
    report_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    llm_model: Mapped[str | None] = mapped_column(String(128))
    uploaded_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Finding(Base):
    __tablename__ = "findings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    strategy_id: Mapped[int] = mapped_column(ForeignKey("strategies.id", ondelete="CASCADE"))
    finding_type: Mapped[str] = mapped_column(String(48))
    severity: Mapped[str] = mapped_column(String(16))
    line_no: Mapped[int | None] = mapped_column(Integer)
    evidence_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    confirmed: Mapped[bool] = mapped_column(Boolean)
    detector: Mapped[str] = mapped_column(String(16))  # static | canary | llm

    __table_args__ = (Index("ix_findings_strategy", "strategy_id"),)


class StrategyScore(Base):
    __tablename__ = "strategy_scores"
    strategy_id: Mapped[int] = mapped_column(
        ForeignKey("strategies.id", ondelete="CASCADE"), primary_key=True
    )
    original_sharpe: Mapped[float | None] = mapped_column(Float)
    corrected_sharpe: Mapped[float | None] = mapped_column(Float)
    deflated_sharpe: Mapped[float | None] = mapped_column(Float)
    pbo: Mapped[float | None] = mapped_column(Float)
    trust_score: Mapped[float] = mapped_column(Float)


class LLMCall(Base):
    """Audit log of every LLM call: what we asked, what came back, with which prompt."""

    __tablename__ = "llm_calls"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str | None] = mapped_column(String(36), index=True)
    node: Mapped[str] = mapped_column(String(64))
    provider: Mapped[str | None] = mapped_column(String(16))
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64))
    input_json: Mapped[dict[str, Any]] = mapped_column(JSONType)
    output_json: Mapped[dict[str, Any]] = mapped_column(JSONType)
    latency_ms: Mapped[int] = mapped_column(Integer)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class WatchlistCheck(Base):
    """A re-test of a previously supported claim on newer data (watchlist job)."""

    __tablename__ = "watchlist_checks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    hypothesis_id: Mapped[int] = mapped_column(
        ForeignKey("hypotheses.id", ondelete="CASCADE"), index=True
    )
    checked_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    verdict_now: Mapped[str] = mapped_column(String(16))
    weakened: Mapped[bool] = mapped_column(Boolean, index=True)
    detail_json: Mapped[dict[str, Any]] = mapped_column(JSONType)
