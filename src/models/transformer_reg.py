"""
Feature-Tokenizer Transformer (FT-Transformer) Regressor.

Predicts [mean_prob × 5, std_prob × 5] from 70-dim static rule features.

Architecture
------------
  FeatureTokenizer  :  x_f (scalar) → W_f · x_f + b_f  ∈ R^d_model  (per feature)
  CLS token         :  learnable global query prepended to the sequence
  Transformer Enc.  :  n_layers × (MHA + FFN) with Pre-LayerNorm
  CLS output        :  → mean_head → 5 mean probabilities
                       → std_head  → 5 std  probabilities

Loss (training)
---------------
  MSE over all 10 dims  +  λ · (Σ pred_mean - 1)²  (soft simplex constraint)
  Mixed rules weighted at 0.5.

Reference
---------
  Gorishniy et al. (2021) "Revisiting Deep Learning Models for Tabular Data"
  https://arxiv.org/abs/2106.11959
"""

import math
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
import config

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

TRANSFORMER_PT = config.MODELS_DIR / "transformer_reg.pt"


# ── Feature Tokenizer ─────────────────────────────────────────────────────────

class FeatureTokenizer(nn.Module):
    """
    Project each scalar feature independently to d_model dimensions.

    For feature f:  token_f = W_f · x_f + b_f   (W_f, b_f ∈ R^d_model)

    Input  : (N, F)
    Output : (N, F, d_model)
    """
    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias   = nn.Parameter(torch.zeros(n_features, d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (N, F) → unsqueeze → (N, F, 1)
        # weight: (F, d_model)  →  broadcast → (N, F, d_model)
        return x.unsqueeze(-1) * self.weight + self.bias


# ── FT-Transformer ────────────────────────────────────────────────────────────

class FTTransformerRegressor(nn.Module):
    """
    Feature-Tokenizer Transformer for tabular regression.

    Parameters
    ----------
    n_features : number of input features (default 70)
    d_model    : token embedding size
    n_heads    : attention heads  (d_model % n_heads == 0)
    n_layers   : number of Transformer encoder layers
    d_ff       : feed-forward hidden size
    dropout    : dropout probability
    """
    def __init__(
        self,
        n_features: int   = 70,
        d_model:    int   = 128,
        n_heads:    int   = 8,
        n_layers:   int   = 4,
        d_ff:       int   = 256,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.hparams = dict(
            n_features=n_features, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, dropout=dropout,
        )

        # ── Tokenizer ──────────────────────────────────────────────────────
        self.tokenizer = FeatureTokenizer(n_features, d_model)

        # ── CLS token ──────────────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # ── Transformer encoder (Pre-LN for stability) ─────────────────────
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,        # Pre-LayerNorm
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)

        # ── Dual regression heads ──────────────────────────────────────────
        half = d_model // 2
        self.mean_head = nn.Sequential(
            nn.Linear(d_model, half),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(half, config.N_CLASSES),   # → 5 mean probs
        )
        self.std_head = nn.Sequential(
            nn.Linear(d_model, half),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(half, config.N_CLASSES),   # → 5 std probs
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Parameters  x : (N, n_features)
        Returns       : (N, 10)  [mean_pred × 5 | std_pred × 5]  (raw, no clipping)
        """
        N = x.shape[0]
        tokens = self.tokenizer(x)                              # (N, F, d)
        cls    = self.cls_token.expand(N, -1, -1)              # (N, 1, d)
        tokens = torch.cat([cls, tokens], dim=1)               # (N, F+1, d)
        tokens = self.transformer(tokens)                       # (N, F+1, d)
        cls_out = self.norm(tokens[:, 0])                      # (N, d)
        return torch.cat([self.mean_head(cls_out),
                          self.std_head(cls_out)], dim=1)      # (N, 10)


# ── Normalizer ────────────────────────────────────────────────────────────────

class NumpyScaler:
    """Minimal StandardScaler serialisable as plain numpy arrays."""

    def __init__(self):
        self.mean_  = None
        self.scale_ = None

    def fit(self, X: np.ndarray) -> "NumpyScaler":
        self.mean_  = X.mean(axis=0).astype(np.float32)
        self.scale_ = X.std(axis=0).astype(np.float32)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ── Loss ──────────────────────────────────────────────────────────────────────

def _mse_loss(
    pred:        "torch.Tensor",
    target:      "torch.Tensor",
    weights:     "torch.Tensor | None" = None,
    lambda_prob: float                 = 0.0,
) -> "torch.Tensor":
    """
    Weighted MSE + optional soft probability-sum constraint.

    Loss = mean_i( w_i · mean_d( (pred_id − true_id)² ) )
         + λ · mean_i( (Σ_d pred_mean_id − 1)² )
    """
    per_sample = ((pred - target) ** 2).mean(dim=1)   # (N,)
    if weights is not None:
        w    = weights / weights.mean()
        loss = (per_sample * w).mean()
    else:
        loss = per_sample.mean()
    if lambda_prob > 0.0:
        loss = loss + lambda_prob * ((pred[:, :5].sum(dim=1) - 1.0) ** 2).mean()
    return loss


# ── Training ──────────────────────────────────────────────────────────────────

def train_transformer(
    X:            np.ndarray,
    y_mean:       np.ndarray,
    y_std:        np.ndarray,
    train_idx:    np.ndarray,
    val_idx:      np.ndarray,
    test_idx:     "np.ndarray | None"   = None,
    mixed_mask:   "np.ndarray | None"   = None,
    # model
    d_model:      int   = 128,
    n_heads:      int   = 8,
    n_layers:     int   = 4,
    d_ff:         int   = 256,
    dropout:      float = 0.1,
    # training
    n_epochs:       int   = 500,
    batch_size:     int   = 2048,
    lr:             float = 3e-4,
    weight_decay:   float = 1e-4,
    patience:       int   = 40,
    lambda_prob:    float = 0.02,
    early_stop_on:  str   = "mse",   # "mse" or "mae"
    cosine_T0:      int   = 100,     # CosineAnnealingWarmRestarts T_0
) -> tuple:
    """
    Train FTTransformerRegressor.

    Returns
    -------
    (model, scaler, history, best_val_mse)

    history keys: train_mse, val_mse, train_mae, val_mae
                  test_mse, test_mae  (if test_idx provided)
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch required: pip install torch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")

    # Normalise on train split only
    scaler = NumpyScaler().fit(X[train_idx])
    X_sc   = scaler.transform(X)

    # Joint target (N, 10)
    y_joint = np.clip(
        np.concatenate([y_mean, y_std], axis=1), 0.0, 1.0
    ).astype(np.float32)

    # Sample weights
    w_np = (np.where(mixed_mask, 0.5, 1.0).astype(np.float32)
            if mixed_mask is not None
            else np.ones(len(X), dtype=np.float32))

    # CPU tensors — GPU batches allocated per forward pass, never the full set
    X_t = torch.tensor(X_sc,    dtype=torch.float32)
    y_t = torch.tensor(y_joint, dtype=torch.float32)
    w_t = torch.tensor(w_np,    dtype=torch.float32)

    X_tr = X_t[train_idx]
    y_tr = y_t[train_idx]
    w_tr = w_t[train_idx]
    n_tr = len(train_idx)

    # Sliced CPU tensors for val/test (sent to GPU in eval_batched)
    X_va_cpu = X_t[val_idx]
    y_va_cpu = y_t[val_idx]
    X_te_cpu = X_t[test_idx] if test_idx is not None else None
    y_te_cpu = y_t[test_idx] if test_idx is not None else None

    # Build model
    model = FTTransformerRegressor(
        n_features=X_sc.shape[1],
        d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, d_ff=d_ff, dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters : {n_params:,}")
    print(f"  Train      : {n_tr:,}   Val: {len(val_idx):,}"
          + (f"   Test: {len(test_idx):,}" if test_idx is not None else ""))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cosine_T0, T_mult=2, eta_min=1e-5,
    )

    history = {k: [] for k in
               ["train_mse", "val_mse", "train_mae", "val_mae",
                "test_mse",  "test_mae"]}

    best_val   = float("inf")
    best_state = None
    no_improve = 0

    # 同时写到文件，绕过 stdout 缓冲（Windows Start-Process 管道有 OS 级缓冲）
    import sys as _sys
    _log_path  = Path(__file__).parents[2] / "train.log"
    _log_fh    = open(_log_path, "a", buffering=1, encoding="utf-8")  # line-buffered

    def _log(msg: str) -> None:
        print(msg, flush=True)
        _log_fh.write(msg + "\n")
        _log_fh.flush()

    header = (f"  {'Ep':>5}  {'Tr-MSE':>9}  {'Va-MSE':>9}"
              f"  {'Tr-MAE':>9}  {'Va-MAE':>9}"
              + (f"  {'Te-MSE':>9}" if test_idx is not None else "")
              + f"  {'LR':>8}")
    _log(header)
    _log("  " + "-" * (len(header) - 2))

    # Pre-pin all CPU tensors for fast async CPU→GPU transfer
    X_tr = X_tr.pin_memory()
    y_tr = y_tr.pin_memory()
    w_tr = w_tr.pin_memory()
    X_va_cpu = X_va_cpu.pin_memory()
    y_va_cpu = y_va_cpu.pin_memory()
    if X_te_cpu is not None:
        X_te_cpu = X_te_cpu.pin_memory()
        y_te_cpu = y_te_cpu.pin_memory()

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm             = torch.randperm(n_tr)
        X_sh, y_sh, w_sh = X_tr[perm], y_tr[perm], w_tr[perm]

        # Accumulate losses as GPU scalars — only one float() conversion at epoch end
        acc_mse = torch.zeros(1, device=device)
        acc_mae = torch.zeros(1, device=device)
        n_batches = 0

        for s in range(0, n_tr, batch_size):
            e  = min(s + batch_size, n_tr)
            xb = X_sh[s:e].to(device, non_blocking=True)
            yb = y_sh[s:e].to(device, non_blocking=True)
            wb = w_sh[s:e].to(device, non_blocking=True)

            optimizer.zero_grad()
            pred = model(xb)
            loss = _mse_loss(pred, yb, wb, lambda_prob)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                acc_mse += ((pred - yb) ** 2).mean()
                acc_mae += torch.abs(pred - yb).mean()
            n_batches += 1

        scheduler.step(epoch - 1)

        # Single GPU→CPU transfer per epoch (one float() call each)
        tr_mse = float(acc_mse) / n_batches
        tr_mae = float(acc_mae) / n_batches

        model.eval()

        def _eval_batched(Xc, yc):
            """MSE and MAE, GPU-accumulated, single float() at end."""
            n     = len(Xc)
            g_mse = torch.zeros(1, device=device)
            g_mae = torch.zeros(1, device=device)
            with torch.no_grad():
                for s in range(0, n, batch_size):
                    xb = Xc[s:s + batch_size].to(device, non_blocking=True)
                    yb = yc[s:s + batch_size].to(device, non_blocking=True)
                    p  = model(xb)
                    g_mse += ((p - yb) ** 2).mean()
                    g_mae += torch.abs(p - yb).mean()
            nb = -(-n // batch_size)   # ceil division = number of batches
            return float(g_mse) / nb, float(g_mae) / nb

        va_mse, va_mae = _eval_batched(X_va_cpu, y_va_cpu)
        te_mse = te_mae = None
        if X_te_cpu is not None:
            te_mse, te_mae = _eval_batched(X_te_cpu, y_te_cpu)

        history["train_mse"].append(tr_mse)
        history["val_mse"].append(va_mse)
        history["train_mae"].append(tr_mae)
        history["val_mae"].append(va_mae)
        history["test_mse"].append(te_mse)
        history["test_mae"].append(te_mae)

        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            row = (f"  {epoch:>5}  {tr_mse:>9.5f}  {va_mse:>9.5f}"
                   f"  {tr_mae:>9.5f}  {va_mae:>9.5f}")
            if te_mse is not None:
                row += f"  {te_mse:>9.5f}"
            row += f"  {lr_now:>8.2e}"
            _log(row)

        # Early-stop criterion: MSE or MAE (MAE is more robust to outliers)
        val_criterion = va_mae if early_stop_on == "mae" else va_mse

        if val_criterion < best_val:
            best_val   = val_criterion
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            _log(f"  Early stop at epoch {epoch}  (patience={patience})")
            break

    _log_fh.close()
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    print(f"\n  Best val MSE = {best_val:.5f}", flush=True)
    return model, scaler, history, best_val


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_transformer(
    model:  "FTTransformerRegressor",
    X:      np.ndarray,
    scaler: "NumpyScaler | None" = None,
    batch_size: int = 4096,
) -> np.ndarray:
    """
    Returns (N, 10) float32 — [mean×5, std×5] — clipped to [0, 1].
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch required.")
    X_in   = scaler.transform(X) if scaler is not None else X.astype(np.float32)
    device = next(model.parameters()).device
    model.eval()
    parts  = []
    for s in range(0, len(X_in), batch_size):
        xb = torch.tensor(X_in[s:s + batch_size], device=device)
        with torch.no_grad():
            parts.append(model(xb).cpu().numpy())
    return np.clip(np.concatenate(parts, axis=0), 0.0, 1.0).astype(np.float32)


# ── Persistence ───────────────────────────────────────────────────────────────

def save_transformer(
    model:   "FTTransformerRegressor",
    scaler:  "NumpyScaler | None",
    history: dict,
    val_mse: float,
) -> None:
    if not _HAS_TORCH:
        return
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state":  model.state_dict(),
        "model_config": model.hparams,
        "history":      history,
        "best_val_mse": val_mse,
    }
    if scaler is not None:
        payload["scaler_mean"]  = scaler.mean_
        payload["scaler_scale"] = scaler.scale_
    torch.save(payload, TRANSFORMER_PT)
    print(f"  Saved → {TRANSFORMER_PT}")


def load_transformer() -> tuple:
    """Returns (model, scaler, history)."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch required.")
    if not TRANSFORMER_PT.exists():
        raise FileNotFoundError(f"Not found: {TRANSFORMER_PT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(TRANSFORMER_PT, map_location=device, weights_only=False)

    model  = FTTransformerRegressor(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scaler = None
    if "scaler_mean" in ckpt:
        scaler        = NumpyScaler()
        scaler.mean_  = ckpt["scaler_mean"]
        scaler.scale_ = ckpt["scaler_scale"]

    return model, scaler, ckpt.get("history", {})
