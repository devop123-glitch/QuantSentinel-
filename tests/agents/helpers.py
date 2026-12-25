"""Shared test doubles for agent graphs."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from backend.agents.llm_provider import FakeProvider

MOMENTUM_SPEC: dict[str, Any] = {
    "universe": "SYNTHETIC_MOMENTUM",
    "signal": {"name": "momentum", "params": {}},
    "portfolio": "long_short",
    "n_quantiles": 5,
    "holding_period_days": 21,
    "expected_direction": "positive",
    "assumptions": ["Used 12-1 momentum because no formation period was given."],
}

GOOD_PROSE = (
    "The claim was tested on the chosen universe by ranking stocks on the signal and comparing "
    "the top and bottom groups.\n\nThe verdict follows from the fixed rules listed in the "
    "results.\n\nThis says nothing about future returns."
)


def scripted_llm(
    specs: list[dict[str, Any]] | Callable[[str], dict[str, Any]],
    prose: list[str] | None = None,
) -> FakeProvider:
    """A fake LLM: structured calls return the next spec, text calls the next prose."""
    spec_iter = iter(specs) if isinstance(specs, list) else None
    prose_list = list(prose) if prose is not None else None
    state = {"prose_i": 0}

    def responder(system: str, prompt: str, schema: dict[str, Any] | None) -> str:
        if schema is not None:
            if spec_iter is not None:
                return json.dumps(next(spec_iter))
            assert callable(specs)
            return json.dumps(specs(prompt))
        if prose_list is None:
            return GOOD_PROSE
        i = min(state["prose_i"], len(prose_list) - 1)
        state["prose_i"] += 1
        return prose_list[i]

    return FakeProvider(responder)
