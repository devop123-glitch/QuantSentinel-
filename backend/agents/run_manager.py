"""Executes module graphs in the background and tracks their progress.

A run id doubles as the LangGraph ``thread_id``, so the checkpointer can resume a run that
is waiting for a clarification — even after an API restart when the Postgres checkpointer is
in use. Progress is recorded node by node in the run store, which the UI polls.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from concurrent.futures import Executor
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from backend.agents.llm_provider import current_run_id
from backend.db.research_store import RunState, RunStore

log = logging.getLogger(__name__)

Graph = CompiledStateGraph[Any, Any, Any, Any]
Summarize = Callable[[dict[str, Any]], dict[str, Any]]


class RunNotResumable(RuntimeError):
    pass


class RunManager:
    def __init__(self, runs: RunStore, executor: Executor | None = None):
        self.runs = runs
        self.executor = executor  # None = run inline (tests, CLI)
        self._graphs: dict[str, tuple[Graph, Summarize]] = {}

    def register(self, module: str, graph: Graph, summarize: Summarize) -> None:
        """``summarize`` reduces the final graph state to the small dict stored on the run."""
        self._graphs[module] = (graph, summarize)

    def modules(self) -> list[str]:
        return sorted(self._graphs)

    def start(self, module: str, initial_state: dict[str, Any]) -> str:
        run_id = str(uuid.uuid4())
        self.runs.create(RunState(id=run_id, module=module, status="running", input=initial_state))
        self._submit(run_id, module, {**initial_state, "run_id": run_id})
        return run_id

    def resume(self, run_id: str, answer: str) -> None:
        run = self.runs.get(run_id)
        if run is None:
            raise KeyError(run_id)
        if run.status != "awaiting_clarification":
            raise RunNotResumable(f"run is '{run.status}', not awaiting clarification")
        self.runs.update(run_id, status="running", question=None)
        self._submit(run_id, run.module, Command(resume=answer))

    # ------------------------------------------------------------ internals
    def _submit(self, run_id: str, module: str, payload: Any) -> None:
        if self.executor is None:
            self._execute(run_id, module, payload)
        else:
            self.executor.submit(self._execute, run_id, module, payload)

    def _execute(self, run_id: str, module: str, payload: Any) -> None:
        graph, summarize = self._graphs[module]
        config: Any = {"configurable": {"thread_id": run_id}}
        token = current_run_id.set(run_id)  # lets the LLM audit log attribute calls to this run
        try:
            for chunk in graph.stream(payload, config, stream_mode="updates"):
                for node in chunk:
                    if node != "__interrupt__":
                        self.runs.add_event(run_id, node)
            snapshot = graph.get_state(config)
            if snapshot.next:  # paused at an interrupt
                question = "Please clarify your claim."
                for task in snapshot.tasks:
                    for intr in task.interrupts:
                        value = intr.value
                        question = (
                            value.get("question", question)
                            if isinstance(value, dict)
                            else str(value)
                        )
                self.runs.update(run_id, status="awaiting_clarification", question=question)
                return
            values = dict(snapshot.values)
            status = "failed" if values.get("status") == "failed" else "completed"
            self.runs.update(
                run_id,
                status=status,
                result=summarize(values),
                result_id=values.get("hypothesis_id") or values.get("strategy_id"),
                error=values.get("error"),
            )
        except Exception as exc:
            log.exception("run %s crashed", run_id)
            self.runs.update(run_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            current_run_id.reset(token)
