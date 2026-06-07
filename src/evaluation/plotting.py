"""
Visualization utilities for regression evaluation.

All functions save figures to disk and print the save path.

Functions
---------
plot_learning_curves      : train / val / test MSE & MAE over epochs
plot_class_scatter        : predicted vs true scatter (hexbin) per class
plot_distribution_compare : KDE overlay (true vs predicted) per class
plot_mae_summary          : grouped bar chart of per-class MAE
plot_error_boxplot        : (pred − true) box plots per class
plot_joint_summary        : single-page overview combining key panels
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.stats import gaussian_kde, pearsonr
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))
import config

# ── Style ─────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":         "DejaVu Sans",
    "font.size":           10,
    "axes.titlesize":      11,
    "axes.labelsize":      10,
    "axes.grid":           True,
    "grid.alpha":          0.3,
    "grid.linestyle":      "--",
    "figure.dpi":          130,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "legend.framealpha":   0.8,
})

# Per-class palette (tab10)
_PAL = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
CLASS_NAMES = config.CLASS_NAMES
N_CLASSES   = config.N_CLASSES

_TRAIN_C = "#2c3e50"
_VAL_C   = "#e74c3c"
_TEST_C  = "#27ae60"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── 1. Learning Curves ────────────────────────────────────────────────────────

def plot_learning_curves(
    history:  dict,
    save_path: Path,
    test_mse: "float | None" = None,
    test_mae: "float | None" = None,
) -> None:
    """
    2-panel figure: MSE loss and MAE over training epochs.

    Parameters
    ----------
    history   : dict with keys train_mse, val_mse, train_mae, val_mae
                (and optionally test_mse, test_mae as per-epoch lists)
    test_mse  : final scalar test MSE (drawn as dashed horizontal line)
    test_mae  : final scalar test MAE (drawn as dashed horizontal line)
    """
    epochs = range(1, len(history["train_mse"]) + 1)
    has_ep_test = bool(history.get("test_mse") and history["test_mse"][0] is not None)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Learning Curves", fontsize=13, fontweight="bold", y=1.01)

    for ax, metric, ylabel, title in zip(
        axes,
        ("mse", "mae"),
        ("MSE",  "MAE"),
        ("Loss (MSE) over Epochs", "MAE over Epochs"),
    ):
        ax.plot(epochs, history[f"train_{metric}"],
                color=_TRAIN_C, lw=1.5, label="Train")
        ax.plot(epochs, history[f"val_{metric}"],
                color=_VAL_C,   lw=1.5, label="Validation")

        # Per-epoch test curve (if available)
        if has_ep_test and history.get(f"test_{metric}"):
            te_vals = [v for v in history[f"test_{metric}"] if v is not None]
            if te_vals:
                ax.plot(range(1, len(te_vals) + 1), te_vals,
                        color=_TEST_C, lw=1.2, ls=":", label="Test (each epoch)")

        # Final test scalar as horizontal line
        final_val = test_mse if metric == "mse" else test_mae
        if final_val is not None:
            ax.axhline(final_val, color=_TEST_C, lw=1.5, ls="--",
                       label=f"Test final ({final_val:.5f})")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)

    fig.tight_layout()
    _save(fig, save_path)


# ── 2. Per-Class Scatter ──────────────────────────────────────────────────────

def plot_class_scatter(
    y_true:    np.ndarray,   # (N, 5)
    y_pred:    np.ndarray,   # (N, 5)
    label:     str = "mean",
    save_path: Path = None,
) -> None:
    """
    5-panel hexbin scatter: predicted vs true per class.
    Annotates each panel with MAE, RMSE, and Pearson r.
    """
    fig, axes = plt.subplots(1, N_CLASSES, figsize=(4 * N_CLASSES, 4))
    fig.suptitle(f"Predicted vs True  [{label} probability]",
                 fontsize=13, fontweight="bold", y=1.02)

    for i, (ax, cname, col) in enumerate(zip(axes, CLASS_NAMES, _PAL)):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        # Hexbin density
        hb = ax.hexbin(yt, yp, gridsize=40, cmap="YlOrRd",
                       mincnt=1, linewidths=0.1)
        plt.colorbar(hb, ax=ax, pad=0.02, fraction=0.046, label="count")

        # Perfect-prediction diagonal
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1.2, label="y=x")

        # Metrics
        mae  = float(np.abs(yt - yp).mean())
        rmse = float(np.sqrt(((yt - yp) ** 2).mean()))
        r, _ = pearsonr(yt, yp)
        ax.set_title(
            f"{cname}\nMAE={mae:.4f}  RMSE={rmse:.4f}\nr={r:.3f}",
            fontsize=9.5,
        )
        ax.set_xlabel(f"True {label}_prob")
        ax.set_ylabel(f"Pred {label}_prob")
        ax.set_aspect("equal", "box")

    fig.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ── 3. Distribution Comparison ────────────────────────────────────────────────

def plot_distribution_compare(
    y_true:    np.ndarray,   # (N, 5)
    y_pred:    np.ndarray,   # (N, 5)
    label:     str  = "mean",
    bins:      int  = 60,
    save_path: Path = None,
) -> None:
    """
    5-panel histogram + KDE overlay: true vs predicted distribution per class.
    """
    fig, axes = plt.subplots(1, N_CLASSES, figsize=(4 * N_CLASSES, 4))
    fig.suptitle(f"Distribution Comparison  [{label} probability]",
                 fontsize=13, fontweight="bold", y=1.02)

    for i, (ax, cname, col) in enumerate(zip(axes, CLASS_NAMES, _PAL)):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        lo = min(yt.min(), yp.min()) - 0.02
        hi = max(yt.max(), yp.max()) + 0.02
        lo, hi = max(lo, 0), min(hi, 1)
        xs = np.linspace(lo, hi, 300)

        # Histograms (translucent)
        ax.hist(yt, bins=bins, range=(lo, hi), density=True,
                color=_TRAIN_C, alpha=0.25, label="True")
        ax.hist(yp, bins=bins, range=(lo, hi), density=True,
                color=col,      alpha=0.25, label="Pred")

        # KDE curves
        try:
            ax.plot(xs, gaussian_kde(yt)(xs), color=_TRAIN_C, lw=2, label="True KDE")
            ax.plot(xs, gaussian_kde(yp)(xs), color=col,      lw=2, ls="--",
                    label="Pred KDE")
        except Exception:
            pass

        ax.set_title(cname, fontsize=10)
        ax.set_xlabel(f"{label}_prob")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ── 4. MAE Summary Bar ────────────────────────────────────────────────────────

def plot_mae_summary(
    y_mean_true: np.ndarray,   # (N, 5)
    y_mean_pred: np.ndarray,
    y_std_true:  np.ndarray,
    y_std_pred:  np.ndarray,
    subset_label: str  = "Test",
    save_path:    Path = None,
) -> None:
    """
    Grouped bar chart: per-class MAE for mean_prob and std_prob predictions.
    """
    mean_mae = np.abs(y_mean_true - y_mean_pred).mean(axis=0)   # (5,)
    std_mae  = np.abs(y_std_true  - y_std_pred ).mean(axis=0)   # (5,)

    x   = np.arange(N_CLASSES)
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(x - w / 2, mean_mae, w,
                   color=_PAL, edgecolor="white", label="MAE (mean_prob)")
    bars2 = ax.bar(x + w / 2, std_mae,  w,
                   color=_PAL, edgecolor="white", alpha=0.55,
                   hatch="//", label="MAE (std_prob)")

    # Value labels on top
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001,
                f"{h:.4f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title(f"Per-Class MAE  [{subset_label} set]",
                 fontsize=12, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ── 5. Error Box Plot ─────────────────────────────────────────────────────────

def plot_error_boxplot(
    y_mean_true: np.ndarray,
    y_mean_pred: np.ndarray,
    y_std_true:  np.ndarray,
    y_std_pred:  np.ndarray,
    subset_label: str  = "Test",
    save_path:    Path = None,
) -> None:
    """
    Box plots of (pred − true) for mean_prob and std_prob, per class.
    Shows bias (median offset from 0) and spread.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Prediction Errors  (pred − true)  [{subset_label} set]",
                 fontsize=12, fontweight="bold")

    for ax, y_t, y_p, label in zip(
        axes,
        [y_mean_true, y_std_true],
        [y_mean_pred, y_std_pred],
        ["mean_prob", "std_prob"],
    ):
        err = y_p - y_t   # (N, 5)
        data = [err[:, i] for i in range(N_CLASSES)]

        bp = ax.boxplot(
            data,
            patch_artist=True,
            labels=CLASS_NAMES,
            medianprops=dict(color="black", lw=2),
            flierprops=dict(marker=".", markersize=2, alpha=0.3),
            whiskerprops=dict(lw=1.2),
        )
        for patch, col in zip(bp["boxes"], _PAL):
            patch.set_facecolor(col)
            patch.set_alpha(0.6)

        ax.axhline(0, color="#333", lw=1, ls="--", alpha=0.7, label="zero bias")
        ax.set_title(f"Errors for  {label}", fontsize=11)
        ax.set_ylabel("pred − true")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ── 6. Joint Overview (one-page summary) ─────────────────────────────────────

def plot_joint_summary(
    y_mean_true:  np.ndarray,
    y_mean_pred:  np.ndarray,
    y_std_true:   np.ndarray,
    y_std_pred:   np.ndarray,
    history:      dict,
    test_mse:     float,
    test_mae:     float,
    subset_label: str  = "Test",
    save_path:    Path = None,
) -> None:
    """
    One-page 3-row overview:
      Row 1: learning curves (MSE + MAE)
      Row 2: per-class mean scatter (5 panels)
      Row 3: MAE bar + error box (side by side)
    """
    fig = plt.figure(figsize=(22, 16))
    gs  = gridspec.GridSpec(3, 5, figure=fig,
                             height_ratios=[1.2, 1.2, 1.0],
                             hspace=0.55, wspace=0.35)

    # ── Row 1: learning curves ────────────────────────────────────────────
    ax_mse = fig.add_subplot(gs[0, :2])
    ax_mae = fig.add_subplot(gs[0, 2:4])
    epochs  = range(1, len(history["train_mse"]) + 1)

    for ax, metric, ylabel in [
        (ax_mse, "mse", "MSE"),
        (ax_mae, "mae", "MAE"),
    ]:
        ax.plot(epochs, history[f"train_{metric}"],
                color=_TRAIN_C, lw=1.5, label="Train")
        ax.plot(epochs, history[f"val_{metric}"],
                color=_VAL_C,   lw=1.5, label="Val")

        has_te = history.get(f"test_{metric}") and history[f"test_{metric}"][0] is not None
        if has_te:
            te_vals = [v for v in history[f"test_{metric}"] if v is not None]
            ax.plot(range(1, len(te_vals) + 1), te_vals,
                    color=_TEST_C, lw=1.2, ls=":", label="Test")

        final = test_mse if metric == "mse" else test_mae
        ax.axhline(final, color=_TEST_C, lw=1.5, ls="--",
                   label=f"Test={final:.5f}")
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} Curve"); ax.legend(fontsize=8)

    # stat panel
    ax_stat = fig.add_subplot(gs[0, 4])
    ax_stat.axis("off")
    mean_mae = float(np.abs(y_mean_true - y_mean_pred).mean())
    std_mae  = float(np.abs(y_std_true  - y_std_pred ).mean())
    mean_rmse = float(np.sqrt(((y_mean_true - y_mean_pred)**2).mean()))
    lines = [
        f"── {subset_label} Metrics ──",
        f"Mean MAE   : {mean_mae:.5f}",
        f"Std  MAE   : {std_mae:.5f}",
        f"Mean RMSE  : {mean_rmse:.5f}",
        f"Joint MSE  : {test_mse:.5f}",
    ]
    ax_stat.text(0.05, 0.95, "\n".join(lines),
                 va="top", ha="left", transform=ax_stat.transAxes,
                 fontsize=9.5, family="monospace",
                 bbox=dict(boxstyle="round,pad=0.5", fc="#f0f0f0", ec="#ccc"))

    # ── Row 2: per-class scatter (mean) ──────────────────────────────────
    for i in range(N_CLASSES):
        ax = fig.add_subplot(gs[1, i])
        yt = y_mean_true[:, i]; yp = y_mean_pred[:, i]
        hb = ax.hexbin(yt, yp, gridsize=30, cmap="YlOrRd", mincnt=1, linewidths=0.1)
        plt.colorbar(hb, ax=ax, pad=0.02, fraction=0.046)
        lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1)
        mae = float(np.abs(yt - yp).mean())
        r,_ = pearsonr(yt, yp)
        ax.set_title(f"{CLASS_NAMES[i]}\nMAE={mae:.4f}  r={r:.3f}", fontsize=9)
        ax.set_xlabel("True")
        ax.set_ylabel("Pred")

    # ── Row 3: MAE bar + error box ────────────────────────────────────────
    ax_bar = fig.add_subplot(gs[2, :2])
    mean_mae_cls = np.abs(y_mean_true - y_mean_pred).mean(axis=0)
    std_mae_cls  = np.abs(y_std_true  - y_std_pred ).mean(axis=0)
    x  = np.arange(N_CLASSES); w = 0.35
    b1 = ax_bar.bar(x - w/2, mean_mae_cls, w, color=_PAL, edgecolor="w", label="mean MAE")
    b2 = ax_bar.bar(x + w/2, std_mae_cls,  w, color=_PAL, edgecolor="w",
                    alpha=0.5, hatch="//", label="std MAE")
    ax_bar.set_xticks(x); ax_bar.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax_bar.set_ylabel("MAE"); ax_bar.set_title("Per-Class MAE"); ax_bar.legend(fontsize=8)

    ax_box = fig.add_subplot(gs[2, 2:])
    err   = y_mean_pred - y_mean_true
    data  = [err[:, i] for i in range(N_CLASSES)]
    bp    = ax_box.boxplot(data, patch_artist=True, labels=CLASS_NAMES,
                           medianprops=dict(color="black", lw=2),
                           flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch, col in zip(bp["boxes"], _PAL):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    ax_box.axhline(0, color="#333", lw=1, ls="--", alpha=0.7)
    ax_box.set_title("Error Distribution (mean_prob)"); ax_box.set_ylabel("pred − true")
    ax_box.tick_params(axis="x", rotation=20)

    fig.suptitle("Regression Evaluation Summary", fontsize=15, fontweight="bold", y=1.01)

    if save_path:
        _save(fig, save_path)
    return fig
