"""Static figures (PNG) for the analysis. Written to reports/figures/ (gitignored).

Style: thin marks, recessive grid, one axis per chart, a fixed colour per entity
(control is always blue, treatment always orange) and direct labels where useful.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # headless for scripts/CI; notebooks keep the inline backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shopstats.config import FIGURES_DIR  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
VARIANT_COLOR = {"control": BLUE, "treatment": ORANGE}
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)


def _save(fig: plt.Figure, name: str, out: Path = FIGURES_DIR) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    return p


def order_value_distribution(values: pd.Series) -> plt.Figure:
    """Raw (right-skewed) vs log scale (roughly symmetric)."""
    v = values.dropna()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(v.clip(upper=v.quantile(0.99)), bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    ax[0].axvline(v.mean(), color=ORANGE, lw=2)
    ax[0].axvline(v.median(), color=TEXT, lw=2, ls="--")
    ax[0].set_title("Order value (capped at p99)")
    ax[0].text(v.mean(), ax[0].get_ylim()[1] * 0.9, " mean", color=TEXT)
    ax[0].text(v.median(), ax[0].get_ylim()[1] * 0.8, " median", color=TEXT)
    ax[1].hist(np.log(v), bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    ax[1].set_title("log(order value)")
    return fig


def clt_panel(population: np.ndarray, ns: tuple[int, ...] = (1, 5, 30, 200), seed: int = 0) -> plt.Figure:
    """Sampling distribution of the mean for growing n."""
    from shopstats.descriptive import sampling_distribution_of_mean

    fig, axes = plt.subplots(1, len(ns), figsize=(11, 2.8))
    for ax, n in zip(axes, ns, strict=True):
        m = sampling_distribution_of_mean(population, n, 4_000, seed)
        ax.hist(np.clip(m, None, np.quantile(m, 0.995)), bins=50, color=BLUE,
                edgecolor="white", linewidth=0.4)
        ax.set_title(f"mean of n={n}")
        ax.set_yticks([])
    return fig


def power_curve(baseline: float, n_values: np.ndarray, lifts: tuple[float, ...]) -> plt.Figure:
    from shopstats.experiment import power_two_proportions

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for color, lift in zip(SERIES, lifts, strict=False):
        pw = [power_two_proportions(baseline, baseline + lift, int(n)) for n in n_values]
        ax.plot(n_values, pw, color=color, lw=2)
        ax.text(n_values[-1], pw[-1], f" +{lift:.1%}", color=TEXT, va="center")
    ax.axhline(0.8, color=MUTED, ls="--", lw=1)
    ax.set_xlabel("users per group")
    ax.set_ylabel("power")
    ax.set_title(f"Power vs sample size (baseline {baseline:.0%})")
    return fig


def conversion_with_ci(table: pd.DataFrame) -> plt.Figure:
    """table: index=variant, columns rate, low, high."""
    fig, ax = plt.subplots(figsize=(5, 2.6))
    for i, (v, r) in enumerate(table.iterrows()):
        c = VARIANT_COLOR.get(str(v), BLUE)
        ax.errorbar(r["rate"], i, xerr=[[r["rate"] - r["low"]], [r["high"] - r["rate"]]],
                    fmt="o", color=c, ms=8, capsize=4, lw=2)
        ax.text(r["high"], i, f"  {r['rate']:.2%}", va="center", color=TEXT)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xlabel("conversion (95% Wilson CI)")
    ax.set_ylim(-0.6, len(table) - 0.4)
    return fig


def retention_heatmap(matrix: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(matrix.to_numpy(float), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_xlabel("weeks since signup")
    ax.grid(False)
    for (i, j), val in np.ndenumerate(matrix.to_numpy(float)):
        if not np.isnan(val):
            ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if val > 0.5 else TEXT)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("Weekly retention by signup cohort")
    return fig


def roc_and_confusion(y: np.ndarray, proba: np.ndarray, threshold: float) -> plt.Figure:
    from sklearn.metrics import confusion_matrix, roc_curve

    fpr, tpr, _ = roc_curve(y, proba)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    ax[0].plot(fpr, tpr, color=BLUE, lw=2)
    ax[0].plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax[0].set_xlabel("false positive rate")
    ax[0].set_ylabel("true positive rate")
    ax[0].set_title("ROC curve")
    cm = confusion_matrix(y, (proba >= threshold).astype(int))
    ax[1].imshow(cm, cmap="Blues")
    ax[1].grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, f"{v:,}", ha="center", va="center",
                   color="white" if v > cm.max() / 2 else TEXT)
    ax[1].set_xticks([0, 1], ["pred 0", "pred 1"])
    ax[1].set_yticks([0, 1], ["true 0", "true 1"])
    ax[1].set_title(f"Confusion matrix @ {threshold:.2f}")
    return fig


def k_selection(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(table.index, table["inertia"], "o-", color=BLUE, lw=2)
    ax[0].set_title("Elbow: inertia")
    ax[1].plot(table.index, table["silhouette"], "o-", color=ORANGE, lw=2)
    ax[1].set_title("Silhouette score")
    for a in ax:
        a.set_xlabel("k")
    return fig


def save_all_figures(ctx: dict) -> list[Path]:
    """Render every figure from the pipeline context dict."""
    paths = [
        _save(order_value_distribution(ctx["orders"]["order_value"]), "01_order_value.png"),
        _save(clt_panel(ctx["orders"]["order_value"].dropna().to_numpy()), "02_clt.png"),
        _save(power_curve(ctx["baseline"], np.linspace(1_000, 30_000, 30).astype(int),
                          (0.01, 0.015, 0.02)), "04_power_curve.png"),
        _save(conversion_with_ci(ctx["conv_ci"]), "04_conversion_ci.png"),
        _save(retention_heatmap(ctx["retention"]), "07_retention.png"),
        _save(k_selection(ctx["k_table"]), "06_k_selection.png"),
    ]
    if "roc" in ctx:
        y, p, t = ctx["roc"]
        paths.append(_save(roc_and_confusion(y, p, t), "06_roc_confusion.png"))
    return paths
