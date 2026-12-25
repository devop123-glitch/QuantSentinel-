"""Number-grounding check: every number in LLM prose must exist in the engine's results.

This is the enforcement point for spec rule 2 ("the LLM never produces a number that reaches
the user"). The explanation LLM is *asked* to quote only numbers from the results JSON; this
module *verifies* it deterministically, and the graph blocks any text that fails.

How a number in the text is matched
- All numeric leaves of the results (and numbers inside result strings/keys such as "2x")
  form the allowed set.
- A token written with d decimals is grounded if some allowed value v satisfies
  round(v, d) == token, also trying |v| (prose says "a loss of 3%" for -0.03) and, for
  tokens written with a % sign, v × 100 (results store fractions).
- ISO dates are matched as whole strings against dates in the results.
- Markdown list numbering ("1. ", "2) ") is not a statistic and is ignored.

A second check rejects investment advice (spec rule 3).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
# A number not glued to a preceding letter/digit/dot/underscore (so "R2_x" and "fold_3" are
# identifiers, not statistics). Optional sign, thousands separators, decimals, exponent, %.
_NUMBER = re.compile(r"(?<![\w.])([-+−]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?([eE][-+]?\d+)?(\s?%)?")
_ADVICE = re.compile(
    r"\b(you should|we recommend|i recommend|i suggest|consider (buying|selling)|"
    r"(good|great|right) time to (buy|sell)|(buy|sell|hold|short|accumulate) "
    r"(this|the|these|more) (stock|share|shares|stocks)|"
    r"a (strong |clear |good )?(buy|sell|hold))\b",
    re.IGNORECASE,
)


@dataclass
class GroundingReport:
    ok: bool
    n_numbers: int
    ungrounded: list[str] = field(default_factory=list)
    advice_phrases: list[str] = field(default_factory=list)

    def errors(self) -> list[str]:
        out = [f"number '{u}' does not appear in the results" for u in self.ungrounded]
        out += [f"investment advice is not allowed: '{a}'" for a in self.advice_phrases]
        return out


def collect_allowed(results: Any) -> tuple[list[float], set[str]]:
    """All numbers and ISO dates reachable in a results object."""
    numbers: list[float] = []
    dates: set[str] = set()

    def from_text(s: str) -> None:
        dates.update(_DATE.findall(s))
        for m in _NUMBER.finditer(_DATE.sub(" ", s)):
            numbers.append(_to_float(m))

    def walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, int | float):
            if math.isfinite(obj):
                numbers.append(float(obj))
        elif isinstance(obj, str):
            from_text(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                from_text(str(k))
                walk(v)
        elif isinstance(obj, list | tuple):
            for v in obj:
                walk(v)

    walk(results)
    return numbers, dates


def _to_float(m: re.Match[str]) -> float:
    sign = -1.0 if m.group(1) in ("-", "−") else 1.0
    body = m.group(2).replace(",", "") + (m.group(3) or "") + (m.group(4) or "")
    return sign * float(body)


def _decimals(m: re.Match[str]) -> int:
    return len(m.group(3)) - 1 if m.group(3) else 0


def _matches(token: float, decimals: int, is_percent: bool, allowed: list[float]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-12
    for v in allowed:
        candidates = [v, abs(v)]
        if is_percent:
            candidates += [v * 100, abs(v) * 100]
        if any(abs(c - abs(token)) <= tol for c in candidates) and decimals > 0:
            return True
        # Integers must match more tightly than "anything that rounds to it", otherwise
        # "3" would be grounded by 2.6. Allow exact integers and honest rounding of values
        # shown with a % sign (e.g. 0.1234 -> "12%").
        if decimals == 0:
            exact = any(abs(c - abs(token)) < 1e-9 for c in candidates)
            rounded_pct = is_percent and any(abs(c - abs(token)) <= 0.5 for c in candidates[2:])
            if exact or rounded_pct:
                return True
    return False


def check_grounding(text: str, results: Any) -> GroundingReport:
    """Verify every number and date in ``text`` against ``results``."""
    allowed, allowed_dates = collect_allowed(results)
    ungrounded = [d for d in _DATE.findall(text) if d not in allowed_dates]
    stripped = _LIST_MARKER.sub(" ", _DATE.sub(" ", text))
    n = 0
    for m in _NUMBER.finditer(stripped):
        n += 1
        token = _to_float(m)
        if not _matches(token, _decimals(m), bool(m.group(5)), allowed):
            ungrounded.append(m.group(0).strip())
    advice = [m.group(0) for m in _ADVICE.finditer(text)]
    return GroundingReport(
        ok=not ungrounded and not advice,
        n_numbers=n + len(_DATE.findall(text)),
        ungrounded=ungrounded,
        advice_phrases=advice,
    )
