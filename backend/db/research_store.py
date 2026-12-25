"""Persistence for research results, the FDR ledger, run tracking and the LLM audit log.

Graphs depend on the small protocols here; `Db*` classes write to Postgres and `Memory*`
classes back unit tests and offline evaluation.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.agents.llm_provider import LLMCallRecord
from backend.db.research import (
    FdrLedgerEntry,
    Finding,
    Hypothesis,
    LLMCall,
    Run,
    Strategy,
    StrategyScore,
    TestRun,
    VerdictRow,
    WatchlistCheck,
)


def spec_hash(spec: dict[str, Any] | None) -> str | None:
    """Stable hash of a spec: identical specs (re-runs, duplicates) share a hash."""
    if spec is None:
        return None
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class TestRecord:
    __test__ = False
    test_name: str
    statistic: float | None = None
    p_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class HypothesisRecord:
    module: str
    raw_claim: str
    status: str
    run_id: str | None = None
    symbol: str | None = None
    claim_source: str | None = None
    spec: dict[str, Any] | None = None
    results: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None  # verdict, raw_p, adjusted_p, rules_version, reasons
    explanation: str | None = None
    llm_model: str | None = None
    tests: list[TestRecord] = field(default_factory=list)
    data_snapshot: str | None = None
    engine_version: str = ""
    seed: int | None = None
    #: p-value entered in the FDR ledger (None for runs that never reached a test).
    ledger_p: float | None = None
    #: What exactly was tested, without wording or run details (see `spec_hash`). Two runs
    #: with the same test key are the *same hypothesis*: the ledger keeps one entry for them.
    test_key: dict[str, Any] | None = None

    @property
    def key_hash(self) -> str | None:
        return spec_hash(self.test_key if self.test_key is not None else self.spec)


@dataclass
class StrategyRecord:
    name: str
    code: str
    run_id: str | None = None
    report: dict[str, Any] | None = None
    findings: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, Any] | None = None
    llm_model: str | None = None


class ResearchStore(Protocol):
    def ledger_p_values(self) -> list[float]: ...
    def ledger_by_key(self) -> dict[str, float]:
        """The FDR ledger as {test key hash: p-value}: one entry per distinct hypothesis."""
        ...

    def record_test(self, key_hash: str | None, p_value: float) -> None:
        """Enter a p-value in the ledger as soon as the test has produced it."""
        ...

    def save_hypothesis(self, record: HypothesisRecord) -> int: ...
    def save_strategy(self, record: StrategyRecord) -> int: ...
    def get_hypothesis(self, hypothesis_id: int) -> dict[str, Any] | None: ...
    def list_hypotheses(
        self, module: str | None = None, symbol: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]: ...
    def ledger_entries(self) -> list[dict[str, Any]]: ...
    def get_strategy(self, strategy_id: int) -> dict[str, Any] | None: ...
    def list_strategies(self, limit: int = 100) -> list[dict[str, Any]]: ...
    def save_watch_check(
        self, hypothesis_id: int, verdict_now: str, weakened: bool, detail: dict[str, Any]
    ) -> None: ...
    def latest_watch_checks(self) -> list[dict[str, Any]]: ...


# ---------------------------------------------------------------- in-memory (tests, evals)


class MemoryResearchStore:
    def __init__(self) -> None:
        self.ledger: list[float] = []
        self.hypotheses: list[HypothesisRecord] = []
        self.strategies: list[StrategyRecord] = []
        self.watch_checks: list[dict[str, Any]] = []
        #: Test-key hash of each ledger entry (parallel to `ledger`; None = unknown).
        self._ledger_keys: list[str | None] = []
        self._lock = threading.Lock()

    def ledger_p_values(self) -> list[float]:
        return list(self.ledger)

    def ledger_by_key(self) -> dict[str, float]:
        keys = [*self._ledger_keys, *[None] * (len(self.ledger) - len(self._ledger_keys))]
        return {
            k or f"anon:{i}": p for i, (k, p) in enumerate(zip(keys, self.ledger, strict=False))
        }

    def _upsert_ledger(self, key: str | None, p_value: float) -> None:
        # Entries added to `ledger` directly (tests do this) have no key yet.
        self._ledger_keys += [None] * (len(self.ledger) - len(self._ledger_keys))
        if key is not None and key in self._ledger_keys:
            # The same hypothesis tested again: update its entry, do not add one.
            self.ledger[self._ledger_keys.index(key)] = p_value
        else:
            self.ledger.append(p_value)
            self._ledger_keys.append(key)

    def record_test(self, key_hash: str | None, p_value: float) -> None:
        with self._lock:
            self._upsert_ledger(key_hash, p_value)

    def save_hypothesis(self, record: HypothesisRecord) -> int:
        with self._lock:
            self.hypotheses.append(record)
            if record.ledger_p is not None:
                self._upsert_ledger(record.key_hash, record.ledger_p)
            return len(self.hypotheses)

    def save_strategy(self, record: StrategyRecord) -> int:
        with self._lock:
            self.strategies.append(record)
            return len(self.strategies)

    def _hyp_dict(self, i: int, r: HypothesisRecord, *, full: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": i,
            "run_id": r.run_id,
            "module": r.module,
            "symbol": r.symbol,
            "raw_claim": r.raw_claim,
            "claim_source": r.claim_source,
            "status": r.status,
            "verdict": r.verdict,
            "llm_model": r.llm_model,
            "created_at": None,
        }
        if full:
            out |= {
                "spec": r.spec,
                "results": r.results,
                "explanation": r.explanation,
                "tests": [vars(t) for t in r.tests],
            }
        return out

    def get_hypothesis(self, hypothesis_id: int) -> dict[str, Any] | None:
        if not 1 <= hypothesis_id <= len(self.hypotheses):
            return None
        return self._hyp_dict(hypothesis_id, self.hypotheses[hypothesis_id - 1], full=True)

    def list_hypotheses(
        self, module: str | None = None, symbol: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        rows = [
            self._hyp_dict(i, r, full=False)
            for i, r in enumerate(self.hypotheses, 1)
            if (module is None or r.module == module) and (symbol is None or r.symbol == symbol)
        ]
        return rows[::-1][:limit]

    def ledger_entries(self) -> list[dict[str, Any]]:
        # One entry per distinct hypothesis: a later run of the same test replaces the earlier.
        latest: dict[str, dict[str, Any]] = {}
        for i, r in enumerate(self.hypotheses, 1):
            if r.ledger_p is not None:
                latest[r.key_hash or f"id:{i}"] = {
                    "hypothesis_id": i,
                    "p_value": r.ledger_p,
                    "tested_at": None,
                    "raw_claim": r.raw_claim,
                    "module": r.module,
                }
        return sorted(latest.values(), key=lambda e: e["hypothesis_id"])

    def _strategy_dict(self, i: int, r: StrategyRecord, *, full: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": i,
            "run_id": r.run_id,
            "name": r.name,
            "scores": r.scores,
            "llm_model": r.llm_model,
            "uploaded_at": None,
        }
        if full:
            out |= {"code": r.code, "report": r.report, "findings": r.findings}
        return out

    def get_strategy(self, strategy_id: int) -> dict[str, Any] | None:
        if not 1 <= strategy_id <= len(self.strategies):
            return None
        return self._strategy_dict(strategy_id, self.strategies[strategy_id - 1], full=True)

    def list_strategies(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = [self._strategy_dict(i, r, full=False) for i, r in enumerate(self.strategies, 1)]
        return rows[::-1][:limit]

    def save_watch_check(
        self, hypothesis_id: int, verdict_now: str, weakened: bool, detail: dict[str, Any]
    ) -> None:
        with self._lock:
            self.watch_checks.append(
                {
                    "hypothesis_id": hypothesis_id,
                    "verdict_now": verdict_now,
                    "weakened": weakened,
                    "checked_at": _now(),
                    **detail,
                }
            )

    def latest_watch_checks(self) -> list[dict[str, Any]]:
        latest: dict[int, dict[str, Any]] = {}
        for check in self.watch_checks:  # later entries overwrite earlier ones
            latest[check["hypothesis_id"]] = check
        return sorted(latest.values(), key=lambda c: (not c["weakened"], c["hypothesis_id"]))


# ---------------------------------------------------------------- Postgres


class DbResearchStore:
    def __init__(self, session_factory: sessionmaker[Session]):
        self._sf = session_factory

    def ledger_p_values(self) -> list[float]:
        with self._sf() as s:
            return [float(p) for p in s.execute(select(FdrLedgerEntry.p_value)).scalars()]

    def ledger_by_key(self) -> dict[str, float]:
        with self._sf() as s:
            rows = s.execute(
                select(FdrLedgerEntry.id, FdrLedgerEntry.p_value, FdrLedgerEntry.spec_hash)
            ).all()
            return {(h or f"id:{i}"): float(p) for i, p, h in rows}

    @staticmethod
    def _upsert_ledger(
        s: Session, key: str | None, p_value: float, hypothesis_id: int | None
    ) -> None:
        entry = None
        if key is not None:
            entry = s.execute(
                select(FdrLedgerEntry).where(FdrLedgerEntry.spec_hash == key).limit(1)
            ).scalar_one_or_none()
        if entry is None:
            s.add(FdrLedgerEntry(spec_hash=key, p_value=p_value, hypothesis_id=hypothesis_id))
            return
        # Same hypothesis, tested again: the entry carries the newest result. The family
        # being corrected for does not grow.
        entry.p_value = p_value
        entry.tested_at = dt.datetime.now(dt.UTC)
        if hypothesis_id is not None:
            entry.hypothesis_id = hypothesis_id

    def record_test(self, key_hash: str | None, p_value: float) -> None:
        with self._sf() as s, s.begin():
            self._upsert_ledger(s, key_hash, p_value, None)

    def save_hypothesis(self, record: HypothesisRecord) -> int:
        with self._sf() as s, s.begin():
            key = record.key_hash
            hyp = Hypothesis(
                run_id=record.run_id,
                module=record.module,
                symbol=record.symbol,
                raw_claim=record.raw_claim,
                claim_source=record.claim_source,
                spec_json=record.spec,
                spec_hash=key,
                status=record.status,
                results_json=record.results,
                explanation=record.explanation,
                llm_model=record.llm_model,
            )
            s.add(hyp)
            s.flush()
            for t in record.tests:
                s.add(
                    TestRun(
                        hypothesis_id=hyp.id,
                        test_name=t.test_name,
                        statistic=t.statistic,
                        p_value=t.p_value,
                        ci_low=t.ci_low,
                        ci_high=t.ci_high,
                        params_json=t.params,
                        data_snapshot=record.data_snapshot,
                        engine_version=record.engine_version,
                        seed=record.seed,
                    )
                )
            if record.verdict:
                s.add(
                    VerdictRow(
                        hypothesis_id=hyp.id,
                        verdict=record.verdict["verdict"],
                        raw_p=record.verdict.get("raw_p"),
                        adjusted_p=record.verdict.get("adjusted_p"),
                        rules_version=record.verdict["rules_version"],
                        reasons_json=record.verdict.get("reasons"),
                    )
                )
            if record.ledger_p is not None:
                # Usually the entry already exists (written by record_test when the test
                # ran); this links it to the stored hypothesis.
                self._upsert_ledger(s, key, record.ledger_p, hyp.id)
            return int(hyp.id)

    def save_strategy(self, record: StrategyRecord) -> int:
        with self._sf() as s, s.begin():
            row = Strategy(
                run_id=record.run_id,
                name=record.name,
                code=record.code,
                code_hash=hashlib.sha256(record.code.encode()).hexdigest(),
                report_json=record.report,
                llm_model=record.llm_model,
            )
            s.add(row)
            s.flush()
            for f in record.findings:
                s.add(
                    Finding(
                        strategy_id=row.id,
                        finding_type=f["finding_type"],
                        severity=f["severity"],
                        line_no=f.get("line_no"),
                        # The spec's findings table has no rule/message columns, so they
                        # travel inside the evidence JSON and are unpacked on read.
                        evidence_json={
                            "rule": f.get("rule"),
                            "message": f.get("message"),
                            "evidence": f.get("evidence"),
                        },
                        confirmed=bool(f.get("confirmed")),
                        detector=f["detector"],
                    )
                )
            if record.scores:
                s.add(
                    StrategyScore(
                        strategy_id=row.id,
                        original_sharpe=record.scores.get("original_sharpe"),
                        corrected_sharpe=record.scores.get("corrected_sharpe"),
                        deflated_sharpe=record.scores.get("deflated_sharpe"),
                        pbo=record.scores.get("pbo"),
                        trust_score=record.scores["trust_score"],
                    )
                )
            return int(row.id)

    @staticmethod
    def _verdict_dict(v: VerdictRow | None) -> dict[str, Any] | None:
        if v is None:
            return None
        return {
            "verdict": v.verdict,
            "raw_p": v.raw_p,
            "adjusted_p": v.adjusted_p,
            "rules_version": v.rules_version,
            "reasons": v.reasons_json,
        }

    def get_hypothesis(self, hypothesis_id: int) -> dict[str, Any] | None:
        with self._sf() as s:
            h = s.get(Hypothesis, hypothesis_id)
            if h is None:
                return None
            v = s.execute(
                select(VerdictRow).where(VerdictRow.hypothesis_id == h.id)
            ).scalar_one_or_none()
            tests = s.execute(select(TestRun).where(TestRun.hypothesis_id == h.id)).scalars().all()
            return {
                "id": h.id,
                "run_id": h.run_id,
                "module": h.module,
                "symbol": h.symbol,
                "raw_claim": h.raw_claim,
                "claim_source": h.claim_source,
                "status": h.status,
                "spec": h.spec_json,
                "spec_hash": h.spec_hash,
                "results": h.results_json,
                "verdict": self._verdict_dict(v),
                "explanation": h.explanation,
                "llm_model": h.llm_model,
                "created_at": h.created_at.isoformat() if h.created_at else None,
                "tests": [
                    {
                        "test_name": t.test_name,
                        "statistic": t.statistic,
                        "p_value": t.p_value,
                        "ci_low": t.ci_low,
                        "ci_high": t.ci_high,
                        "params": t.params_json,
                        "data_snapshot": t.data_snapshot,
                        "engine_version": t.engine_version,
                        "seed": t.seed,
                    }
                    for t in tests
                ],
            }

    def list_hypotheses(
        self, module: str | None = None, symbol: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self._sf() as s:
            q = select(Hypothesis, VerdictRow).outerjoin(
                VerdictRow, VerdictRow.hypothesis_id == Hypothesis.id
            )
            if module:
                q = q.where(Hypothesis.module == module)
            if symbol:
                q = q.where(Hypothesis.symbol == symbol)
            rows = s.execute(q.order_by(Hypothesis.id.desc()).limit(limit)).all()
            return [
                {
                    "id": h.id,
                    "run_id": h.run_id,
                    "module": h.module,
                    "symbol": h.symbol,
                    "raw_claim": h.raw_claim,
                    "claim_source": h.claim_source,
                    "status": h.status,
                    "verdict": self._verdict_dict(v),
                    "llm_model": h.llm_model,
                    "created_at": h.created_at.isoformat() if h.created_at else None,
                }
                for h, v in rows
            ]

    def ledger_entries(self) -> list[dict[str, Any]]:
        with self._sf() as s:
            rows = s.execute(
                select(FdrLedgerEntry, Hypothesis)
                .outerjoin(Hypothesis, Hypothesis.id == FdrLedgerEntry.hypothesis_id)
                .order_by(FdrLedgerEntry.id)
            ).all()
            return [
                {
                    "hypothesis_id": e.hypothesis_id,
                    "p_value": e.p_value,
                    "tested_at": e.tested_at.isoformat() if e.tested_at else None,
                    "raw_claim": h.raw_claim if h else None,
                    "module": h.module if h else None,
                }
                for e, h in rows
            ]

    def get_strategy(self, strategy_id: int) -> dict[str, Any] | None:
        with self._sf() as s:
            row = s.get(Strategy, strategy_id)
            if row is None:
                return None
            findings = (
                s.execute(select(Finding).where(Finding.strategy_id == row.id).order_by(Finding.id))
                .scalars()
                .all()
            )
            score = s.get(StrategyScore, row.id)
            scores = None
            if score is not None:
                scores = {
                    "original_sharpe": score.original_sharpe,
                    "corrected_sharpe": score.corrected_sharpe,
                    "deflated_sharpe": score.deflated_sharpe,
                    "pbo": score.pbo,
                    "trust_score": score.trust_score,
                }
            return {
                "id": row.id,
                "run_id": row.run_id,
                "name": row.name,
                "code": row.code,
                "code_hash": row.code_hash,
                "report": row.report_json,
                "llm_model": row.llm_model,
                "uploaded_at": row.uploaded_at.isoformat() if row.uploaded_at else None,
                "findings": [
                    {
                        "finding_type": f.finding_type,
                        "severity": f.severity,
                        "line_no": f.line_no,
                        "rule": (f.evidence_json or {}).get("rule"),
                        "message": (f.evidence_json or {}).get("message"),
                        "evidence": (f.evidence_json or {}).get("evidence"),
                        "confirmed": f.confirmed,
                        "detector": f.detector,
                    }
                    for f in findings
                ],
                # Deductions and the other score details live in the stored report.
                "scores": (row.report_json or {}).get("scores") or scores,
            }

    def list_strategies(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._sf() as s:
            rows = s.execute(
                select(Strategy, StrategyScore)
                .outerjoin(StrategyScore, StrategyScore.strategy_id == Strategy.id)
                .order_by(Strategy.id.desc())
                .limit(limit)
            ).all()
            out = []
            for st, sc in rows:
                scores = None
                if sc is not None:
                    scores = {
                        "trust_score": sc.trust_score,
                        "original_sharpe": sc.original_sharpe,
                        "corrected_sharpe": sc.corrected_sharpe,
                    }
                out.append(
                    {
                        "id": st.id,
                        "run_id": st.run_id,
                        "name": st.name,
                        "llm_model": st.llm_model,
                        "uploaded_at": st.uploaded_at.isoformat() if st.uploaded_at else None,
                        "scores": scores,
                    }
                )
            return out

    def save_watch_check(
        self, hypothesis_id: int, verdict_now: str, weakened: bool, detail: dict[str, Any]
    ) -> None:
        with self._sf() as s, s.begin():
            s.add(
                WatchlistCheck(
                    hypothesis_id=hypothesis_id,
                    verdict_now=verdict_now,
                    weakened=weakened,
                    detail_json=detail,
                )
            )

    def latest_watch_checks(self) -> list[dict[str, Any]]:
        """The most recent check of every watched hypothesis, weakened ones first."""
        with self._sf() as s:
            rows = s.execute(select(WatchlistCheck).order_by(WatchlistCheck.id)).scalars().all()
            latest: dict[int, WatchlistCheck] = {r.hypothesis_id: r for r in rows}
            out = [
                {
                    "hypothesis_id": r.hypothesis_id,
                    "verdict_now": r.verdict_now,
                    "weakened": r.weakened,
                    "checked_at": r.checked_at.isoformat() if r.checked_at else None,
                    **(r.detail_json or {}),
                }
                for r in latest.values()
            ]
            return sorted(out, key=lambda c: (not c["weakened"], c["hypothesis_id"]))


class DbCallLogger:
    """Writes the LLM audit log. Uses its own short transaction per call."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self._sf = session_factory

    def log(self, record: LLMCallRecord) -> None:
        with self._sf() as s, s.begin():
            s.add(
                LLMCall(
                    run_id=record.run_id,
                    node=record.node,
                    provider=record.provider,
                    model=record.model,
                    prompt_version=record.prompt_version,
                    input_json=record.input,
                    output_json={"text": record.output, "ok": record.ok},
                    latency_ms=record.latency_ms,
                    cached=record.cached,
                )
            )


# ---------------------------------------------------------------- run tracking


@dataclass
class RunState:
    id: str
    module: str
    status: str
    input: dict[str, Any]
    current_node: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    question: str | None = None
    result_id: int | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class RunStore(Protocol):
    def create(self, run: RunState) -> None: ...
    def update(self, run_id: str, **fields: Any) -> None: ...
    def add_event(self, run_id: str, node: str, detail: str = "") -> None: ...
    def get(self, run_id: str) -> RunState | None: ...
    def list(self, limit: int = 100) -> list[RunState]: ...


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


class MemoryRunStore:
    def __init__(self) -> None:
        self.runs: dict[str, RunState] = {}
        self._lock = threading.Lock()

    def create(self, run: RunState) -> None:
        run.created_at = run.updated_at = _now()
        with self._lock:
            self.runs[run.id] = run

    def update(self, run_id: str, **fields: Any) -> None:
        with self._lock:
            run = self.runs[run_id]
            for k, v in fields.items():
                setattr(run, k, v)
            run.updated_at = _now()

    def add_event(self, run_id: str, node: str, detail: str = "") -> None:
        with self._lock:
            run = self.runs[run_id]
            run.events.append({"node": node, "detail": detail, "at": _now()})
            run.current_node = node
            run.updated_at = _now()

    def get(self, run_id: str) -> RunState | None:
        return self.runs.get(run_id)

    def list(self, limit: int = 100) -> list[RunState]:
        return sorted(self.runs.values(), key=lambda r: r.created_at or "", reverse=True)[:limit]


class DbRunStore:
    def __init__(self, session_factory: sessionmaker[Session]):
        self._sf = session_factory

    def create(self, run: RunState) -> None:
        with self._sf() as s, s.begin():
            s.add(Run(id=run.id, module=run.module, status=run.status, input=run.input, events=[]))

    def update(self, run_id: str, **fields: Any) -> None:
        with self._sf() as s, s.begin():
            row = s.get(Run, run_id)
            if row is None:
                return
            for k, v in fields.items():
                setattr(row, k, v)

    def add_event(self, run_id: str, node: str, detail: str = "") -> None:
        with self._sf() as s, s.begin():
            row = s.get(Run, run_id)
            if row is None:
                return
            # Reassign (not mutate) so SQLAlchemy detects the JSON change.
            row.events = [*(row.events or []), {"node": node, "detail": detail, "at": _now()}]
            row.current_node = node

    @staticmethod
    def _to_state(row: Run) -> RunState:
        return RunState(
            id=row.id,
            module=row.module,
            status=row.status,
            input=row.input,
            current_node=row.current_node,
            events=list(row.events or []),
            question=row.question,
            result_id=row.result_id,
            result=row.result,
            error=row.error,
            created_at=row.created_at.isoformat() if row.created_at else None,
            updated_at=row.updated_at.isoformat() if row.updated_at else None,
        )

    def get(self, run_id: str) -> RunState | None:
        with self._sf() as s:
            row = s.get(Run, run_id)
            return self._to_state(row) if row else None

    def list(self, limit: int = 100) -> list[RunState]:
        with self._sf() as s:
            rows = s.execute(select(Run).order_by(Run.created_at.desc()).limit(limit)).scalars()
            return [self._to_state(r) for r in rows]
