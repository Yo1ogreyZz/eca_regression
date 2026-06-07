"""
Phase 5 – Full Test-Set Evaluation with Charts.

Loads the trained FT-Transformer and evaluates it on the held-out test set.
Produces six figures comparing predictions against ground truth.

Outputs (outputs/figures/)
--------------------------
  learning_curves.png          – train / val / test curves with final test marker
  mean_scatter_test.png        – predicted vs true mean_prob per class
  std_scatter_test.png         – predicted vs true std_prob  per class
  mean_distribution_test.png   – KDE comparison of mean_prob distributions
  std_distribution_test.png    – KDE comparison of std_prob  distributions
  mae_summary_test.png         – grouped bar: per-class MAE (mean & std)
  error_boxplot_test.png       – (pred−true) box plots per class
  joint_summary_test.png       – one-page overview of all key results

Outputs (outputs/results/)
--------------------------
  test_results.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import config

from src.data.loader   import load_rule_level, get_soft_labels, get_std_labels
from src.data.splitter import load_split
from src.evaluation.metrics import (
    regression_report, divergence_report, std_report, joint_vector_report,
)
from src.evaluation.plotting import (
    plot_learning_curves,
    plot_class_scatter,
    plot_distribution_compare,
    plot_mae_summary,
    plot_error_boxplot,
    plot_joint_summary,
)
from src.models.transformer_reg import (
    load_transformer, predict_transformer, _HAS_TORCH,
)
from src.utils.io_utils import save_results


# ── Metric helpers ────────────────────────────────────────────────────────────

def _evaluate_subset(
    y_mean_true: np.ndarray,
    y_std_true:  np.ndarray,
    y_mean_pred: np.ndarray,
    y_std_pred:  np.ndarray,
    label:       str = "",
) -> dict:
    return {
        "subset":     label,
        "n_samples":  int(len(y_mean_true)),
        "mean_reg":   regression_report(y_mean_true, y_mean_pred),
        "divergence": divergence_report(y_mean_true, y_mean_pred),
        "std_reg":    std_report(y_std_true, y_std_pred),
        "joint":      joint_vector_report(y_mean_true, y_std_true,
                                          y_mean_pred, y_std_pred),
    }


def _print_subset(label: str, res: dict) -> None:
    j  = res["joint"]["joint_rmse"]
    mr = res["mean_reg"]
    sr = res["std_reg"]
    dr = res["divergence"]
    print(
        f"  {label:<8}  joint-RMSE={j:.5f}  "
        f"MAE(mean)={mr['mae_mean']:.5f}  "
        f"MAE(std)={sr['mae_mean']:.5f}  "
        f"JS={dr['mean_js_divergence']:.5f}  "
        f"(n={res['n_samples']:,})"
    )


def _print_per_class(y_true: np.ndarray, y_pred: np.ndarray, metric: str = "mean_prob"):
    mae = np.abs(y_true - y_pred).mean(axis=0)
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0))
    print(f"\n  Per-class [{metric}]:")
    print(f"  {'Class':<15} {'MAE':>8}  {'RMSE':>8}")
    print(f"  {'-'*35}")
    for i, c in enumerate(config.CLASS_NAMES):
        print(f"  {c:<15} {mae[i]:>8.5f}  {rmse[i]:>8.5f}")
    print(f"  {'Mean':<15} {mae.mean():>8.5f}  {rmse.mean():>8.5f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not _HAS_TORCH:
        print("PyTorch not available — skipping.")
        return

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading data …")
    X      = np.load(config.FEATURES_NPY)
    df     = load_rule_level()
    y_mean = get_soft_labels(df)
    y_std  = get_std_labels(df)
    split  = load_split()
    te     = split["test"]

    y_mean_te  = y_mean[te]
    y_std_te   = y_std[te]
    df_test    = df.iloc[te].reset_index(drop=True)
    mixed_mask = df_test["mixed_rule_guarded"].values.astype(bool)
    pure_mask  = ~mixed_mask

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading model …")
    model, scaler, history = load_transformer()

    # ── Predict ───────────────────────────────────────────────────────────────
    print("Running inference on test set …")
    out       = predict_transformer(model, X[te], scaler)   # (N_te, 10)
    y_mean_pred = out[:, :5]
    y_std_pred  = out[:, 5:]

    # ── Metric computation ────────────────────────────────────────────────────
    full_res  = _evaluate_subset(y_mean_te, y_std_te, y_mean_pred, y_std_pred, "full")
    print("\n── Test-set results ─────────────────────────────────────────────────")
    _print_subset("full",  full_res)

    mx_res = pu_res = {}
    if mixed_mask.sum() > 0:
        mx_res = _evaluate_subset(
            y_mean_te[mixed_mask], y_std_te[mixed_mask],
            y_mean_pred[mixed_mask], y_std_pred[mixed_mask], "mixed",
        )
        _print_subset("mixed", mx_res)
    if pure_mask.sum() > 0:
        pu_res = _evaluate_subset(
            y_mean_te[pure_mask], y_std_te[pure_mask],
            y_mean_pred[pure_mask], y_std_pred[pure_mask], "pure",
        )
        _print_subset("pure",  pu_res)

    _print_per_class(y_mean_te, y_mean_pred, "mean_prob")
    _print_per_class(y_std_te,  y_std_pred,  "std_prob")

    # ── Joint scalars for chart functions ─────────────────────────────────────
    y_joint_te   = np.concatenate([y_mean_te, y_std_te], axis=1).astype(np.float32)
    y_joint_pred = np.concatenate([y_mean_pred, y_std_pred], axis=1).astype(np.float32)
    test_mse     = float(((y_joint_pred - y_joint_te) ** 2).mean())
    test_mae     = float(np.abs(y_joint_pred - y_joint_te).mean())

    # ── Generate figures ──────────────────────────────────────────────────────
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    F = config.FIGURES_DIR
    print("\nGenerating figures …")

    # 1. Learning curves (updated with final test markers)
    if history:
        plot_learning_curves(
            history,
            save_path = F / "learning_curves.png",
            test_mse  = test_mse,
            test_mae  = test_mae,
        )

    # 2. Scatter: mean_prob
    plot_class_scatter(
        y_mean_te, y_mean_pred,
        label     = "mean",
        save_path = F / "mean_scatter_test.png",
    )

    # 3. Scatter: std_prob
    plot_class_scatter(
        y_std_te, y_std_pred,
        label     = "std",
        save_path = F / "std_scatter_test.png",
    )

    # 4. Distribution comparison: mean_prob
    plot_distribution_compare(
        y_mean_te, y_mean_pred,
        label     = "mean",
        save_path = F / "mean_distribution_test.png",
    )

    # 5. Distribution comparison: std_prob
    plot_distribution_compare(
        y_std_te, y_std_pred,
        label     = "std",
        save_path = F / "std_distribution_test.png",
    )

    # 6. MAE summary bar
    plot_mae_summary(
        y_mean_te, y_mean_pred, y_std_te, y_std_pred,
        subset_label = "Test",
        save_path    = F / "mae_summary_test.png",
    )

    # 7. Error box plot
    plot_error_boxplot(
        y_mean_te, y_mean_pred, y_std_te, y_std_pred,
        subset_label = "Test",
        save_path    = F / "error_boxplot_test.png",
    )

    # 8. Joint summary page
    if history:
        plot_joint_summary(
            y_mean_te, y_mean_pred, y_std_te, y_std_pred,
            history      = history,
            test_mse     = test_mse,
            test_mae     = test_mae,
            subset_label = "Test",
            save_path    = F / "joint_summary_test.png",
        )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    save_results(
        {
            "test_mse":   test_mse,
            "test_mae":   test_mae,
            "full":       full_res,
            "mixed":      mx_res,
            "pure":       pu_res,
        },
        "test_results",
    )
    print("\nPhase 5 complete.")
    print(f"  Figures  → {config.FIGURES_DIR}")
    print(f"  Results  → {config.RESULTS_DIR / 'test_results.json'}")


if __name__ == "__main__":
    main()
