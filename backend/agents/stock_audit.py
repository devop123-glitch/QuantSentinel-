"""Deterministic audit of a StockClaimSpec, and the standard claim templates (Module C)."""

from __future__ import annotations

from typing import Any

from backend.agents.schemas import StockClaimSpec
from backend.data_layer.stock_context import StockContext

FACTORS = {"market", "sector", "smb", "hml", "wml"}
MACROS = {"india_vix", "usdinr"}
SURPRISE_FILTERS = {"positive", "negative", "all"}


def _number(value: Any, name: str, lo: float, hi: float, errors: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        errors.append(f"{name} must be a number, got {value!r}")
        return None
    if not lo <= value <= hi:
        errors.append(f"{name}={value} outside allowed range [{lo}, {hi}]")
        return None
    return float(value)


def audit_stock_claim(spec: StockClaimSpec, ctx: StockContext) -> tuple[list[str], dict[str, Any]]:
    """Return (errors, normalised parameters). Parameters are valid only if errors is empty."""
    errors: list[str] = []
    p = dict(spec.parameters)
    out: dict[str, Any] = {}
    if spec.symbol.upper() != ctx.symbol.upper():
        errors.append(f"symbol must be {ctx.symbol}, got {spec.symbol}")

    if spec.test_type == "event_study":
        if p.get("event", "earnings") != "earnings":
            errors.append("only event='earnings' is supported")
        flt = p.get("surprise_filter", "all")
        if flt not in SURPRISE_FILTERS:
            errors.append(f"surprise_filter must be one of {sorted(SURPRISE_FILTERS)}")
        ws = _number(p.get("window_start", 0), "window_start", -5, 0, errors)
        we = _number(p.get("window_end", 2), "window_end", 0, 20, errors)
        if ctx.earnings.empty:
            errors.append(f"no earnings announcements are available for {ctx.symbol}")
        if not errors and ws is not None and we is not None:
            out = {
                "event": "earnings",
                "surprise_filter": flt,
                "window_start": int(ws),
                "window_end": int(we),
            }

    elif spec.test_type == "factor_regression":
        factor = p.get("factor")
        if factor not in FACTORS:
            errors.append(f"factor must be one of {sorted(FACTORS)}, got {factor!r}")
        elif factor == "sector" and ctx.sector_returns is None:
            errors.append(f"no sector index is available for {ctx.symbol}")
        elif factor in {"smb", "hml", "wml"} and ctx.factors is None:
            errors.append("Indian factor returns (SMB/HML/WML) are not available")
        null = _number(p.get("null_value", 0), "null_value", -5, 5, errors)
        if not errors and null is not None:
            out = {"factor": factor, "null_value": null}

    elif spec.test_type == "macro_sensitivity":
        macro = p.get("macro")
        if macro not in MACROS:
            errors.append(f"macro must be one of {sorted(MACROS)}, got {macro!r}")
        elif macro == "india_vix" and ctx.vix is None:
            errors.append("India VIX history is not available")
        elif macro == "usdinr" and ctx.usdinr is None:
            errors.append("USD/INR history is not available")
        if not errors:
            out = {"macro": macro}

    elif spec.test_type == "rolling_beta":
        window = _number(p.get("window", 252), "window", 60, 504, errors)
        null = _number(p.get("null_value", 1), "null_value", -5, 5, errors)
        if not errors and window is not None and null is not None:
            out = {"window": int(window), "null_value": null}

    unknown = set(p) - {
        "event",
        "surprise_filter",
        "window_start",
        "window_end",
        "factor",
        "null_value",
        "macro",
        "window",
    }
    if unknown:
        errors.append(f"unknown parameters: {sorted(unknown)}")
    return errors, out


def template_claims(ctx: StockContext) -> list[tuple[str, dict[str, Any]]]:
    """Standard claims tested for every stock (no LLM involved): (text, spec dict)."""
    sym = ctx.symbol
    out: list[tuple[str, dict[str, Any]]] = []

    def add(text: str, test_type: str, params: dict[str, Any], direction: str) -> None:
        out.append(
            (
                text,
                {
                    "symbol": sym,
                    "test_type": test_type,
                    "parameters": params,
                    "expected_direction": direction,
                    "claim_text": text,
                },
            )
        )

    if not ctx.earnings.empty:
        add(
            f"{sym} shows positive abnormal returns after earnings that beat expectations.",
            "event_study",
            {
                "event": "earnings",
                "surprise_filter": "positive",
                "window_start": 0,
                "window_end": 2,
            },
            "positive",
        )
        add(
            f"{sym} shows negative abnormal returns after earnings that miss expectations.",
            "event_study",
            {
                "event": "earnings",
                "surprise_filter": "negative",
                "window_start": 0,
                "window_end": 2,
            },
            "negative",
        )
    add(
        f"{sym} is a high-beta stock: its beta to the NIFTY 50 is above 1.",
        "rolling_beta",
        {"window": 252, "null_value": 1},
        "positive",
    )
    if ctx.sector_returns is not None:
        add(
            f"{sym} moves with its sector index ({ctx.sector_index}) "
            "beyond what the market explains.",
            "factor_regression",
            {"factor": "sector", "null_value": 0},
            "positive",
        )
    if ctx.vix is not None:
        add(
            f"{sym} falls when India VIX rises, beyond what the market's own move explains.",
            "macro_sensitivity",
            {"macro": "india_vix"},
            "negative",
        )
    if ctx.usdinr is not None:
        add(
            f"{sym} rises when the rupee weakens against the dollar (USD/INR rises).",
            "macro_sensitivity",
            {"macro": "usdinr"},
            "positive",
        )
    return out
