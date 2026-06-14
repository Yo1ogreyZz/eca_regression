"""
Phase 3 – FT-Transformer Regression Training.

Trains a single Feature-Tokenizer Transformer to predict
[mean_prob × 5, std_prob × 5] from the 70-dim static features.

Outputs
-------
  outputs/models/transformer_reg.pt
  outputs/figures/learning_curves.png
  outputs/results/train_results.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import config

from src.data.loader   import load_rule_level, get_soft_labels, get_std_labels
from src.data.splitter import load_split
from src.models.transformer_reg import (
    train_transformer, save_transformer, predict_transformer, _HAS_TORCH,
)
from src.evaluation.plotting  import plot_learning_curves
from src.evaluation.metrics   import regression_report, std_report, divergence_report
from src.utils.io_utils       import save_results


def main():
    if not _HAS_TORCH:
        print("PyTorch not found.  Run: pip install torch")
        return

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading data …")
    X      = np.load(config.FEATURES_NPY)
    df     = load_rule_level()
    y_mean = get_soft_labels(df)
    y_std  = get_std_labels(df)
    split  = load_split()
    tr, va, te = split["train"], split["val"], split["test"]
    mixed_mask = df["mixed_rule_guarded"].values.astype(bool)

    print(f"  Samples  : {len(X):,}  "
          f"(train {len(tr):,} / val {len(va):,} / test {len(te):,})")
    print(f"  Features : {X.shape[1]}")
    print(f"  Targets  : 10  (mean_prob×5 + std_prob×5)")

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n── Training FT-Transformer ──────────────────────────────────────────")
    model, scaler, history, best_val_mse = train_transformer(
        X, y_mean, y_std,
        train_idx   = tr,
        val_idx     = va,
        test_idx    = te,          # monitored each epoch for the test curve
        mixed_mask  = mixed_mask,
        # model hyper-params
        d_model      = 128,
        n_heads      = 8,
        n_layers     = 4,
        d_ff         = 256,
        dropout      = 0.2,        # 0.1→0.2: 更强正则，抑制 train-val 差距
        # training hyper-params
        n_epochs     = 600,        # 上限扩大，给 warm restart 后充分时间
        batch_size   = 2048,
        lr           = 3e-4,
        weight_decay = 5e-4,       # 1e-4→5e-4: L2 正则加强
        patience     = 60,         # 40→60: 允许 warm restart 后有足够窗口
        lambda_prob  = 0.02,
        early_stop_on = "mae",     # Val MAE 早停：epoch 70 时 MAE 仍在下降
        cosine_T0    = 50,         # 100→50: 第一次 restart 在 epoch 50，保证被利用
    )

    # ── Save model ────────────────────────────────────────────────────────────
    print("\nSaving model …")
    save_transformer(model, scaler, history, best_val_mse)

    # ── Learning curves ───────────────────────────────────────────────────────
    print("Generating learning-curve plot …")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    out_te     = predict_transformer(model, X[te], scaler)
    y_joint_te = np.clip(
        np.concatenate([y_mean[te], y_std[te]], axis=1), 0, 1
    ).astype(np.float32)
    test_mse_final = float(((out_te - y_joint_te) ** 2).mean())
    test_mae_final = float(np.abs(out_te - y_joint_te).mean())

    plot_learning_curves(
        history,
        save_path = config.FIGURES_DIR / "learning_curves.png",
        test_mse  = test_mse_final,
        test_mae  = test_mae_final,
    )

    # ── Validation summary ────────────────────────────────────────────────────
    print("\n── Validation set summary ───────────────────────────────────────────")
    out_va     = predict_transformer(model, X[va], scaler)
    y_mp_va    = out_va[:, :5]
    y_sp_va    = out_va[:, 5:]

    mr = regression_report(y_mean[va], y_mp_va)
    sr = std_report(y_std[va],  y_sp_va)
    dr = divergence_report(y_mean[va], y_mp_va)

    print(f"  MAE (mean) : {mr['mae_mean']:.5f}")
    print(f"  RMSE(mean) : {mr['rmse_mean']:.5f}")
    print(f"  MAE (std)  : {sr['mae_mean']:.5f}")
    print(f"  JS div     : {dr['mean_js_divergence']:.5f}")
    print("\n  Per-class MAE (mean_prob):")
    for c, v in mr["mae"].items():
        print(f"    {c:<15} {v:.5f}")

    # ── Save JSON results ─────────────────────────────────────────────────────
    save_results(
        {
            "best_val_mse":       float(best_val_mse),
            "val_mae_mean":       mr["mae_mean"],
            "val_rmse_mean":      mr["rmse_mean"],
            "val_mae_std":        sr["mae_mean"],
            "val_js_div":         dr["mean_js_divergence"],
            "val_per_class_mae":  mr["mae"],
            "n_epochs_trained":   len(history["train_mse"]),
            "test_mse_final":     test_mse_final,
            "test_mae_final":     test_mae_final,
        },
        "train_results",
    )
    print("\nPhase 3 complete.")


if __name__ == "__main__":
    main()
