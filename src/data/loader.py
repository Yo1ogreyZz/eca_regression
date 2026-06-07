"""Load and preprocess the rule-level ground-truth CSV."""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


_LOAD_COLS = (
    ["rule_id", "source_batch", "dominant_class_guarded",
     "mixed_rule_guarded", "guard_corrected_fraction",
     "entropy_mean_guarded_bits", "dominant_prob_guarded"]
    + config.MEAN_PROB_COLS
    + config.STD_PROB_COLS
)


def load_rule_level(path=None) -> pd.DataFrame:
    """
    Load the rule-level CSV and return a clean DataFrame.

    Columns returned:
      rule_id, source_batch, label (int), dominant_class_guarded,
      mixed_rule_guarded, guard_corrected_fraction,
      mean_prob_guarded_{class} × 5,
      std_prob_guarded_{class}  × 5
    """
    path = path or config.RULE_LEVEL_CSV
    df = pd.read_csv(path, usecols=_LOAD_COLS, low_memory=False)

    # Integer label
    df["label"] = df["dominant_class_guarded"].map(config.CLASS_TO_IDX).astype(np.int8)

    # Boolean mixed flag
    df["mixed_rule_guarded"] = df["mixed_rule_guarded"].astype(bool)

    # Soft-label matrix (N×5) — mean probabilities as float32
    df[config.MEAN_PROB_COLS] = df[config.MEAN_PROB_COLS].astype(np.float32)
    df[config.STD_PROB_COLS]  = df[config.STD_PROB_COLS].astype(np.float32)

    df["rule_id"] = df["rule_id"].astype(np.int64)
    df = df.reset_index(drop=True)
    return df


def get_soft_labels(df: pd.DataFrame) -> np.ndarray:
    """Return (N, 5) float32 array of mean guarded probabilities."""
    return df[config.MEAN_PROB_COLS].values.astype(np.float32)


def get_std_labels(df: pd.DataFrame) -> np.ndarray:
    """Return (N, 5) float32 array of std guarded probabilities."""
    return df[config.STD_PROB_COLS].values.astype(np.float32)


def get_hard_labels(df: pd.DataFrame) -> np.ndarray:
    """Return (N,) int8 array of class indices."""
    return df["label"].values.astype(np.int8)
