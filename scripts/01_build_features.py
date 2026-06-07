"""
Phase 1 – Static Feature Engineering.

For each of the 100,000 rule_ids, compute the 70-dimensional static feature
vector and save to disk.  Also creates the stratified train/val/test split.

Outputs
-------
  outputs/features/static_features_100k.npy   – (100000, 70) float32
  outputs/features/rule_ids_100k.npy           – (100000,) int64
  outputs/features/feature_names.txt
  outputs/features/split_indices.npz           – train/val/test index arrays
  outputs/results/feature_stats.json
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
from tqdm import tqdm
import time

import config
from src.data.loader import load_rule_level, get_hard_labels
from src.features.feature_extractor import (
    extract_features_batch, FEATURE_NAMES,
)
from src.data.splitter import make_split, save_split
from src.utils.io_utils import save_results


BATCH_SIZE = 5000   # process rule_ids in batches to control memory


def main():
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading rule-level data …")
    df = load_rule_level()
    rule_ids = df["rule_id"].values.astype(np.int64)
    y        = get_hard_labels(df)
    N        = len(rule_ids)
    print(f"  {N:,} rules loaded.")

    # ── Feature extraction ────────────────────────────────────────────────
    print(f"Extracting features (batch_size={BATCH_SIZE}) …")
    X = np.empty((N, config.N_FEATURES), dtype=np.float32)
    t0 = time.time()
    for start in tqdm(range(0, N, BATCH_SIZE), unit="batch"):
        end = min(start + BATCH_SIZE, N)
        X[start:end] = extract_features_batch(rule_ids[start:end])
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s  ({N / elapsed:.0f} rules/s)")

    # ── Basic sanity checks ───────────────────────────────────────────────
    assert not np.isnan(X).any(), "NaN values detected in features!"
    assert not np.isinf(X).any(), "Inf values detected in features!"
    print("  Sanity checks passed.")

    # ── Save arrays ───────────────────────────────────────────────────────
    np.save(config.FEATURES_NPY,  X)
    np.save(config.RULE_IDS_NPY, rule_ids)
    feat_path = config.FEATURES_DIR / "feature_names.txt"
    feat_path.write_text("\n".join(FEATURE_NAMES))
    print(f"  Features saved: {config.FEATURES_NPY}")

    # ── Save as CSV for inspection ────────────────────────────────────────
    df_feat = pd.DataFrame(X, columns=FEATURE_NAMES)
    df_feat.insert(0, "rule_id", rule_ids)
    df_feat.to_csv(config.FEATURES_CSV, index=False)
    print(f"  CSV saved: {config.FEATURES_CSV}")

    # ── Train / val / test split ──────────────────────────────────────────
    print("Creating stratified split …")
    split = make_split(y)
    save_split(split)
    for k, idx in split.items():
        print(f"  {k:>6}: {len(idx):,} rules  "
              f"({len(idx)/N*100:.1f}%)")

    # ── Feature statistics ────────────────────────────────────────────────
    stats = {
        "n_rules":    N,
        "n_features": config.N_FEATURES,
        "lambda_mean": float(X[:, 32].mean()),
        "lambda_std":  float(X[:, 32].std()),
        "frac_quiescent":       float(X[:, 33].mean()),
        "frac_anti_quiescent":  float(X[:, 34].mean()),
        "frac_lr_symmetric":    float(X[:, 35].mean()),
        "frac_totalistic":      float(X[:, 39].mean()),
        "frac_outer_totalistic": float(X[:, 40].mean()),
        "z_param_mean":         float(X[:, 68].mean()),
        "split_sizes": {k: int(len(v)) for k, v in split.items()},
        "extraction_time_s": round(elapsed, 2),
    }
    save_results(stats, "feature_stats")
    print("Phase 1 complete.")


if __name__ == "__main__":
    main()
