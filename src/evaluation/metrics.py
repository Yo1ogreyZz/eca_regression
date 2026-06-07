"""
Unified evaluation metrics for both classification and regression tasks.

Classification  : macro_f1, per_class_f1, mcc, confusion_matrix
Regression      : mae, rmse, pearson_r, spearman_r (per class)
Distribution    : mean_kl_div, mean_js_div (per-sample, then averaged)
Uncertainty     : mae_std, rmse_std (std prediction quality)
"""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from scipy.special import kl_div
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    confusion_matrix as sk_confusion_matrix,
)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
import config

EPS = 1e-9


# ── Classification ─────────────────────────────────────────────────────────

def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    scores = f1_score(y_true, y_pred, average=None,
                      labels=list(range(config.N_CLASSES)), zero_division=0)
    return {config.IDX_TO_CLASS[i]: float(s) for i, s in enumerate(scores)}


def mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(matthews_corrcoef(y_true, y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return sk_confusion_matrix(y_true, y_pred,
                               labels=list(range(config.N_CLASSES)))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy":  accuracy(y_true, y_pred),
        "macro_f1":  macro_f1(y_true, y_pred),
        "mcc":       mcc(y_true, y_pred),
        "per_class_f1": per_class_f1(y_true, y_pred),
    }


# ── Regression (mean-prob prediction) ─────────────────────────────────────

def mae_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """y_true, y_pred: (N, 5) arrays."""
    mae = np.abs(y_true - y_pred).mean(axis=0)
    return {config.CLASS_NAMES[i]: float(mae[i]) for i in range(config.N_CLASSES)}


def rmse_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0))
    return {config.CLASS_NAMES[i]: float(rmse[i]) for i in range(config.N_CLASSES)}


def pearson_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    results = {}
    for i, name in enumerate(config.CLASS_NAMES):
        r, _ = pearsonr(y_true[:, i], y_pred[:, i])
        results[name] = float(r)
    return results


def spearman_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    results = {}
    for i, name in enumerate(config.CLASS_NAMES):
        r, _ = spearmanr(y_true[:, i], y_pred[:, i])
        results[name] = float(r)
    return results


def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae":      mae_per_class(y_true, y_pred),
        "rmse":     rmse_per_class(y_true, y_pred),
        "pearson":  pearson_per_class(y_true, y_pred),
        "spearman": spearman_per_class(y_true, y_pred),
        "mae_mean": float(np.abs(y_true - y_pred).mean()),
        "rmse_mean": float(np.sqrt(((y_true - y_pred) ** 2).mean())),
    }


# ── Distribution divergence ────────────────────────────────────────────────

def _safe_normalize(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1, keepdims=True)
    return np.where(s > EPS, p / np.maximum(s, EPS), np.ones_like(p) / p.shape[1])


def mean_kl_divergence(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-sample KL(y_true || y_pred)."""
    p = _safe_normalize(np.clip(y_true, EPS, 1))
    q = _safe_normalize(np.clip(y_pred, EPS, 1))
    kl = (p * np.log(p / q)).sum(axis=1)
    return float(kl.mean())


def mean_js_divergence(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-sample Jensen-Shannon divergence (base-2, range [0,1])."""
    p = _safe_normalize(np.clip(y_true, EPS, 1))
    q = _safe_normalize(np.clip(y_pred, EPS, 1))
    m = 0.5 * (p + q)
    js = 0.5 * (p * np.log2(p / m) + q * np.log2(q / m)).sum(axis=1)
    return float(np.clip(js, 0, 1).mean())


def divergence_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mean_kl_divergence": mean_kl_divergence(y_true, y_pred),
        "mean_js_divergence": mean_js_divergence(y_true, y_pred),
    }


# ── Std prediction quality ────────────────────────────────────────────────

def std_mae(std_true: np.ndarray, std_pred: np.ndarray) -> dict:
    mae = np.abs(std_true - std_pred).mean(axis=0)
    return {config.CLASS_NAMES[i]: float(mae[i]) for i in range(config.N_CLASSES)}


def std_report(std_true: np.ndarray, std_pred: np.ndarray) -> dict:
    return {
        "mae": std_mae(std_true, std_pred),
        "mae_mean": float(np.abs(std_true - std_pred).mean()),
    }


# ── Joint vector RMSE (mean + std concatenated) ───────────────────────────
#
# Concatenate [mean₁…₅, std₁…₅] into a 10-dim vector per sample.
# Per-sample distance = ‖x_i − p_i‖₂  (L2 norm of the 10-dim difference).
# Scalar metric       = mean over all N samples.
#
# Treats mean and std errors on equal footing, never divides by σ,
# and serves as the training loss for the GNN regressor.

def joint_vector_rmse(
    mean_true: np.ndarray,
    std_true:  np.ndarray,
    mean_pred: np.ndarray,
    std_pred:  np.ndarray,
) -> float:
    """
    Mean per-sample L2 distance of the concatenated [mean, std] 10-dim vector.

    Parameters
    ----------
    mean_true, mean_pred : (N, 5)
    std_true,  std_pred  : (N, 5)

    Returns
    -------
    float – mean_i( ‖[mean_true_i, std_true_i] − [mean_pred_i, std_pred_i]‖₂ )
    """
    x = np.concatenate([mean_true, std_true], axis=1).astype(np.float64)
    p = np.concatenate([mean_pred, std_pred], axis=1).astype(np.float64)
    per_sample = np.sqrt(((x - p) ** 2).sum(axis=1))   # (N,)
    return float(per_sample.mean())


def joint_vector_report(
    mean_true: np.ndarray,
    std_true:  np.ndarray,
    mean_pred: np.ndarray,
    std_pred:  np.ndarray,
) -> dict:
    """
    Full joint report: scalar joint_rmse + per-dimension RMSE for all 10 dims.

    Returns
    -------
    dict with:
      'joint_rmse'   – mean per-sample L2 distance (scalar)
      'per_dim_rmse' – {dim_name: rmse} for each of the 10 output dimensions
    """
    x    = np.concatenate([mean_true, std_true], axis=1).astype(np.float64)
    p    = np.concatenate([mean_pred, std_pred], axis=1).astype(np.float64)
    diff = x - p                                          # (N, 10)
    per_sample   = np.sqrt((diff ** 2).sum(axis=1))      # (N,)
    per_dim_rmse = np.sqrt((diff ** 2).mean(axis=0))     # (10,)
    dim_names = (
        [f"mean_{c}" for c in config.CLASS_NAMES] +
        [f"std_{c}"  for c in config.CLASS_NAMES]
    )
    return {
        "joint_rmse":   float(per_sample.mean()),
        "per_dim_rmse": {dim_names[i]: float(per_dim_rmse[i]) for i in range(10)},
    }


# Alias kept for any stale import of the old name.
def gaussian_kl_report(mean_true, std_true, mean_pred, std_pred) -> dict:
    """Deprecated – delegates to joint_vector_report."""
    return joint_vector_report(mean_true, std_true, mean_pred, std_pred)
