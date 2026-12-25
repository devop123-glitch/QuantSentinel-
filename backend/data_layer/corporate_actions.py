"""Parse NSE corporate-action subjects into structured, adjustable events.

NSE publishes actions as free text, e.g.
    "Bonus 1:1"
    "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"
    "Final Dividend - Rs 19 Per Share And Special Dividend - Rs 31 Per Share"

Ratio convention used everywhere in H₀: ``ratio_num / ratio_den = shares after / shares before``.
- Bonus a:b (a new shares for every b held): after = a + b, before = b.  "Bonus 1:1" -> 2/1.
- Split from face value X to Y: after/before = X / Y.  "Rs 10 to Rs 2" -> 5/1.
- Consolidation from X to Y (Y > X): after/before = X / Y < 1.
The price adjustment factor for pre-ex-date prices is then ``ratio_den / ratio_num``.

Actions we cannot adjust for mechanically (rights issues, demergers, schemes) are returned with
``action_type="unhandled"`` so ingestion can *log* them instead of silently ignoring them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ActionType = Literal["split", "bonus", "consolidation", "dividend", "unhandled"]


@dataclass(frozen=True)
class ParsedAction:
    action_type: ActionType
    ratio_num: float | None = None
    ratio_den: float | None = None
    dividend_amount: float | None = None
    description: str = ""


_NUM = r"(\d+(?:\.\d+)?)"
_BONUS = re.compile(rf"\bbonus\b[^0-9]*{_NUM}\s*:\s*{_NUM}", re.IGNORECASE)
# NSE also abbreviates: JSW Steel's 2017 split is published as "Fv Splt Frm Rs 10 To Re 1".
_FV_CHANGE = re.compile(
    rf"(spli?t|sub-?division|consolidation).*?fro?m\s+(?:rs|re|inr)\.?\s*{_NUM}.*?"
    rf"to\s+(?:rs|re|inr)\.?\s*{_NUM}",
    re.IGNORECASE,
)
# "Dividend - Rs 14.50 Per Share", "Interim Dividend - Rs. - 9.00 Per Share", "Re 1"
_DIVIDEND = re.compile(
    rf"dividend[^0-9]*?(?:rs|re|inr)\.?\s*-?\s*{_NUM}\s*(?:/-)?\s*per\s*share", re.IGNORECASE
)
_UNHANDLED = re.compile(r"rights|demerger|scheme of arrangement|capital reduction", re.I)


def parse_subject(subject: str) -> list[ParsedAction]:
    """Parse one NSE subject string. Returns [] for non-price events (AGM, interest, etc.)."""
    text = " ".join(subject.split())
    actions: list[ParsedAction] = []

    if m := _BONUS.search(text):
        new, held = float(m.group(1)), float(m.group(2))
        if new > 0 and held > 0:
            actions.append(ParsedAction("bonus", new + held, held, description=text))

    if m := _FV_CHANGE.search(text):
        kind, old_fv, new_fv = m.group(1).lower(), float(m.group(2)), float(m.group(3))
        if old_fv > 0 and new_fv > 0 and old_fv != new_fv:
            action_type: ActionType = "consolidation" if "consolidation" in kind else "split"
            actions.append(ParsedAction(action_type, old_fv, new_fv, description=text))

    # A subject can carry several dividends ("Final ... And Special ..."); they add up.
    dividends = [float(x) for x in _DIVIDEND.findall(text)]
    if dividends:
        actions.append(ParsedAction("dividend", dividend_amount=sum(dividends), description=text))

    if not actions and _UNHANDLED.search(text):
        actions.append(ParsedAction("unhandled", description=text))
    return actions
