"""Serialisation helpers for models and results."""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


def save_model(model, name: str, out_dir: Path = None) -> Path:
    out_dir = out_dir or config.MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def load_model(name: str, model_dir: Path = None):
    model_dir = model_dir or config.MODELS_DIR
    return joblib.load(model_dir / f"{name}.joblib")


def save_results(results: dict, name: str, out_dir: Path = None) -> Path:
    out_dir = out_dir or config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with open(path, "w") as f:
        json.dump(_to_serialisable(results), f, indent=2)
    return path


def load_results(name: str, results_dir: Path = None) -> dict:
    results_dir = results_dir or config.RESULTS_DIR
    with open(results_dir / f"{name}.json") as f:
        return json.load(f)


def _to_serialisable(obj):
    if isinstance(obj, dict):
        return {k: _to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serialisable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_predictions_csv(
    rule_ids: np.ndarray,
    y_pred_mean: np.ndarray,
    y_pred_std: np.ndarray,
    name: str = "static_predictions",
    out_dir: Path = None,
) -> Path:
    """
    Save regression prediction table (mean + std for each class).
    """
    out_dir = out_dir or config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: dict = {"rule_id": rule_ids}
    for j, cls in enumerate(config.CLASS_NAMES):
        col = cls.lower()
        rows[f"pred_mean_prob_{col}"] = y_pred_mean[:, j]
        rows[f"pred_std_prob_{col}"]  = y_pred_std[:, j]

    df   = pd.DataFrame(rows)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    return path
