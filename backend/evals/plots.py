"""Evaluation charts (PNG, for the README). Every chart is written next to a CSV with the same
numbers, which is its accessible table view.

Style: one consistent system — categorical colours in a fixed order (validated for
colour-blind separation), thin bars with a gap, solid hairline grid, no dual axes, text in
ink colours (never the series colour), a legend whenever there are two or more series.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: never opens a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# Categorical slots 1-4, fixed order (blue, orange, aqua, yellow).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def _style(ax: Any, title: str, subtitle: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)
    ax.set_title(
        title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=28 if subtitle else 10
    )
    if subtitle:
        # Offsets in points (not axes fractions) so the spacing is the same on tall charts.
        ax.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 9),
            textcoords="offset points",
            color=INK_SECONDARY,
            fontsize=9,
        )


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def acceptance_rates(
    summary: dict[str, Any], path: Path, llm_rates: dict[str, float | None] | None = None
) -> Path:
    """Grouped bars: share of claims accepted, by claim group and by method."""
    groups = [
        ("Planted effects\n(true by construction)", "true_acceptance_rate"),
        ("False claims\n(false by construction)", "false_acceptance_rate"),
        ("Documented anomalies\n(NIFTY 50, truth unknown)", "documented_replication_rate"),
    ]
    series: list[tuple[str, list[float | None]]] = [
        ("H₀ engine (with FDR ledger)", [summary.get(k) for _, k in groups]),
        (
            "H₀ engine, no FDR correction",
            [
                summary.get("true_acceptance_rate_no_fdr"),
                summary.get("false_acceptance_rate_no_fdr"),
                summary.get("documented_replication_rate_no_fdr"),
            ],
        ),
    ]
    if llm_rates:
        series.append(
            (
                "LLM-only judge (no engine)",
                [llm_rates.get("planted"), llm_rates.get("false"), llm_rates.get("documented")],
            )
        )
    fig, ax = plt.subplots(figsize=(8.2, 4.2), facecolor=SURFACE)
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (label, values) in enumerate(series):
        vals = [0.0 if v is None else v * 100 for v in values]
        pos = x + (i - (len(series) - 1) / 2) * width
        bars = ax.bar(pos, vals, width=width * 0.9, color=SERIES[i], label=label, linewidth=0)
        for bar, raw in zip(bars, values, strict=True):
            text = "n/a" if raw is None else f"{raw * 100:.0f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                text,
                ha="center",
                va="bottom",
                color=INK_SECONDARY,
                fontsize=9,
            )
    ax.set_xticks(x, [g for g, _ in groups])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    # Below the plot: inside it, the legend covers the value label of whichever bar is tall.
    ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=INK_SECONDARY,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=len(series),
    )
    _style(
        ax,
        "Share of claims accepted as 'supported'",
        "High is good for planted effects, low is good for false claims",
    )
    return _save(fig, path)


def false_claim_pvalues(results: pd.DataFrame, path: Path) -> Path:
    """Histogram of raw p-values of claims where the null is exactly true (placebo signals and
    pure noise). Under the null they should be uniform."""
    null_true = results["subgroup"].isin(["random_ticker", "random_monthly", "pure_noise"])
    p = results.loc[null_true & results.raw_p.notna(), "raw_p"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), facecolor=SURFACE)
    bins = np.linspace(0, 1, 11)
    counts, _ = np.histogram(p, bins=bins)
    ax.bar(bins[:-1] + 0.05, counts, width=0.092, color=SERIES[0], linewidth=0, label="Null claims")
    expected = len(p) / 10
    ax.axhline(
        expected,
        color=MUTED,
        linewidth=1.2,
        label=f"Expected if p-values are uniform ({expected:.1f} per bin)",
    )
    ax.set_ylim(0, max(counts.max(), expected) * 1.35)  # headroom so the legend clears the bars
    ax.set_xticks(bins, [f"{b:.1f}" for b in bins])
    ax.set_xlabel("raw p-value", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("number of claims", color=INK_SECONDARY, fontsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    _style(
        ax,
        f"Raw p-values of the {len(p)} claims with nothing to find",
        "Placebo signals and pure noise: a calibrated test spreads these evenly from 0 to 1",
    )
    return _save(fig, path)


def bug_recall(summary: dict[str, Any], path: Path) -> Path:
    """Horizontal grouped bars: recall per injected bug kind, per detector."""
    detectors = [
        (d, label)
        for d, label in [
            ("static", "Static rules"),
            ("canary", "Canary tests"),
            ("hybrid", "Hybrid (static + canary)"),
            ("llm", "LLM-only review"),
        ]
        if f"{d}_recall_by_bug" in summary
    ]
    bugs = sorted(summary["hybrid_recall_by_bug"])
    fig, ax = plt.subplots(figsize=(8.2, 0.62 * len(bugs) + 1.6), facecolor=SURFACE)
    height = 0.8 / len(detectors)
    y = np.arange(len(bugs))
    for i, (det, label) in enumerate(detectors):
        # A bug kind the detector never answered for (LLM out of quota) draws no bar.
        vals = [summary[f"{det}_recall_by_bug"].get(b, float("nan")) * 100 for b in bugs]
        pos = y + (i - (len(detectors) - 1) / 2) * height
        ax.barh(pos, vals, height=height * 0.88, color=SERIES[i], label=label, linewidth=0)
    ax.set_yticks(y, [b.replace("_", " ") for b in bugs])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=INK_SECONDARY,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=len(detectors),
    )
    _style(
        ax,
        "Bugs detected, by injected bug type and detector",
        f"Share of the {summary['n_buggy']} single-bug strategies in which the bug was found",
    )
    return _save(fig, path)
