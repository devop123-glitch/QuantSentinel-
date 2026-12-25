"""Multiple-testing correction across every hypothesis H₀ has ever tested.

The danger: a user (or an LLM) can try 40 variations of a claim; at alpha = 0.05 about two will
look "significant" by luck. Every test's p-value is therefore appended to a global FDR ledger,
and verdicts use the Benjamini–Hochberg adjusted p-value computed over the *whole ledger*.

BH controls the false discovery rate (expected share of false positives among discoveries)
rather than the family-wise error rate (Bonferroni), which would be far too strict for a
research tool that tests hundreds of hypotheses.

Note: because the ledger grows, a hypothesis's adjusted p-value can rise over time. We store
the adjusted p at test time (for reproducibility) and the History page shows the current one.
Online FDR procedures (e.g. LORD) avoid this drift and are listed as future work.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """BH step-up adjusted p-values, same order as the input. NaNs are passed through."""
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    if np.any((p[ok] < 0) | (p[ok] > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    # Enforce monotonicity from the largest p downwards, cap at 1.
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    adj = np.empty(m)
    adj[order] = adj_sorted
    out[ok] = adj
    return out


def adjusted_p_with_ledger(p_new: float, ledger: Sequence[float]) -> tuple[float, int]:
    """BH-adjusted p-value of ``p_new`` when tested together with every p-value already in
    the ledger. Returns (adjusted_p, family_size)."""
    allp = np.append(np.asarray(ledger, dtype=float), p_new)
    adj = benjamini_hochberg(allp)
    return float(adj[-1]), int(np.sum(~np.isnan(allp)))
