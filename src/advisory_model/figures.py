"""Static report figures (PNG). Colours: fixed categorical order from a validated
colour-blind-safe palette; reference lines in neutral grey."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def pr_curves(y, curves: dict[str, np.ndarray], base_rate: float, path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for color, (name, s) in zip(SERIES, curves.items(), strict=False):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, linewidth=2, label=name, drawstyle="steps-post")
    ax.axhline(base_rate, color=INK2, linestyle="--", linewidth=1)
    ax.text(0.45, base_rate + 0.03, f"base rate {base_rate:.2f}", ha="left", color=INK2, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(ax, "Precision-recall on the held-out test set", "Recall", "Precision")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration(y, proba, path: Path, n_bins: int = 8):
    frac, mean_pred = calibration_curve(y, proba, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.6), dpi=150)
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1)
    ax.plot(mean_pred, frac, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Calibration (test set)", "Mean predicted probability", "Observed positive rate")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def importance(names, means, stds, path: Path):
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(names) + 1.2), dpi=150)
    ax.barh(
        np.array(names)[order],
        np.array(means)[order],
        xerr=np.array(stds)[order],
        color=SERIES[0],
        height=0.6,
        error_kw={"ecolor": INK2, "linewidth": 1},
    )
    ax.axvline(0, color=INK2, linewidth=0.8)
    _style(ax, "Permutation importance (drop in test PR-AUC)", "Mean drop in average precision", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def base_rate_by_year(years, rates, path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    ax.bar(years, rates, color=SERIES[0], width=0.7)
    _style(
        ax, "Positive rate by snapshot year (Tier A)", "Year", "Share of package-quarters positive"
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
