"""
Static feature extraction for 1D binary 5-cell-neighbourhood CA rules.

Feature layout (70 dimensions total):
  [ 0: 32)  Group A – raw rule table bits
  [32: 35)  Group B – density (λ, quiescence flags)
  [35: 39)  Group C – symmetry (LR, complement, self-complement, combined)
  [39: 42)  Group D – totalistic properties + deviation
  [42: 49)  Group E – per-position sensitivity + aggregates
  [49: 59)  Group F – conditional output distribution (outer-totalistic approx)
  [59: 67)  Group G – key-pattern outputs + birth/death statistics
  [67: 70)  Group H – information-theoretic (entropy, Z-param, activity variance)
"""
import numpy as np

# ── Precomputed lookup tables ──────────────────────────────────────────────

_P = np.arange(32, dtype=np.int32)   # pattern indices 0..31

# Center cell: bit 2 of pattern (c_0, value weight 4)
_CENTER = ((_P >> 2) & 1).astype(np.uint8)

# Neighbour sum: bits 0,1,3,4  (c_{+2}, c_{+1}, c_{-1}, c_{-2})
_NSUM = ((_P & 1) + ((_P >> 1) & 1) + ((_P >> 3) & 1) + ((_P >> 4) & 1)).astype(np.uint8)

# Total cell sum (all 5 cells)
_TSUM = np.array([bin(i).count("1") for i in range(32)], dtype=np.uint8)

# Outer-totalistic key: center*5 + neighbour_sum  → 0..9
_OT_KEY = (_CENTER * 5 + _NSUM).astype(np.uint8)

# Left-right mirror of each 5-bit pattern
def _build_mirror():
    m = np.zeros(32, dtype=np.int32)
    for i in range(32):
        b = [(i >> k) & 1 for k in range(5)]
        m[i] = sum(b[4 - k] << k for k in range(5))
    return m

_MIRROR = _build_mirror()   # shape (32,)

# Complement of all 5 input bits: pattern i → 31 - i
_COMP_INPUT = (31 - _P).astype(np.int32)

# Center-cell-flip: XOR pattern with 0b00100 = 4
_CENTER_FLIP = (_P ^ 4).astype(np.int32)

# Sensitivity pairs for each of the 5 positions
def _build_sens_pairs():
    pairs = []
    for k in range(5):
        mask = 1 << k
        a, b = [], []
        for i in range(32):
            j = i ^ mask
            if i < j:
                a.append(i)
                b.append(j)
        pairs.append((np.array(a, dtype=np.int32), np.array(b, dtype=np.int32)))
    return pairs

_SENS_PAIRS = _build_sens_pairs()


# ── Feature names (for DataFrames / SHAP labels) ──────────────────────────

FEATURE_NAMES = (
    [f"rule_bit_{i}" for i in range(32)]
    + ["lambda", "quiescent", "anti_quiescent"]
    + ["lr_symmetric", "complement_symmetric", "self_complement", "lr_and_complement"]
    + ["is_totalistic", "is_outer_totalistic", "totalistic_deviation"]
    + [f"sens_pos{k}" for k in range(5)]
    + ["mean_sensitivity", "center_vs_neighbor_sens"]
    + [f"out_c{c}_ns{ns}" for c in range(2) for ns in range(5)]
    + [
        "out_isolated_center", "out_empty", "out_full",
        "out_left_neighbor", "out_right_neighbor", "out_center_three",
        "birth_rate_sparse", "death_rate_dense",
    ]
    + ["rule_entropy", "z_parameter", "activity_variance"]
)
assert len(FEATURE_NAMES) == 70


# ── Core computation ───────────────────────────────────────────────────────

def extract_features_batch(rule_ids) -> np.ndarray:
    """
    Compute static features for N rules.

    Parameters
    ----------
    rule_ids : array-like, shape (N,)

    Returns
    -------
    np.ndarray, shape (N, 70), dtype float32
    """
    rule_ids = np.asarray(rule_ids, dtype=np.int64)
    N = len(rule_ids)
    shifts = np.arange(32, dtype=np.int64)
    R = ((rule_ids[:, None] >> shifts[None, :]) & 1).astype(np.float32)  # (N, 32)
    return _compute(R, N)


def extract_features_single(rule_id: int) -> np.ndarray:
    """Convenience wrapper for a single rule. Returns shape (70,)."""
    return extract_features_batch(np.array([rule_id], dtype=np.int64))[0]


def _compute(R: np.ndarray, N: int) -> np.ndarray:
    """Internal: R is (N, 32) float32 rule tables → (N, 70) float32 features."""
    out = np.empty((N, 70), dtype=np.float32)

    # ── Group A: raw bits ─────────────────────────────────────────────────
    out[:, :32] = R

    # ── Group B: density ──────────────────────────────────────────────────
    lam = R.mean(axis=1)                        # Langton's λ
    out[:, 32] = lam
    out[:, 33] = (R[:, 0] == 0).astype(np.float32)    # quiescent
    out[:, 34] = (R[:, 31] == 0).astype(np.float32)   # anti-quiescent

    # ── Group C: symmetry ─────────────────────────────────────────────────
    R_mirror   = R[:, _MIRROR]        # (N,32) – LR-mirrored patterns
    R_comp_in  = R[:, _COMP_INPUT]    # (N,32) – complemented input patterns

    lr_sym    = (R == R_mirror).all(axis=1).astype(np.float32)
    comp_sym  = (R == 1.0 - R_comp_in).all(axis=1).astype(np.float32)   # r[i]=1-r[31-i]
    self_comp = (R == R_comp_in).all(axis=1).astype(np.float32)          # r[i]=r[31-i]
    out[:, 35] = lr_sym
    out[:, 36] = comp_sym
    out[:, 37] = self_comp
    out[:, 38] = lr_sym * comp_sym   # both simultaneously

    # ── Group D: totalistic ───────────────────────────────────────────────
    is_tot = np.ones(N, dtype=bool)
    for s in range(6):
        mask = _TSUM == s
        if mask.sum() > 1:
            cols = R[:, mask]
            is_tot &= cols.max(axis=1) == cols.min(axis=1)

    is_ot = np.ones(N, dtype=bool)
    for key in range(10):
        mask = _OT_KEY == key
        if mask.sum() > 1:
            cols = R[:, mask]
            is_ot &= cols.max(axis=1) == cols.min(axis=1)

    # Totalistic deviation: Hamming distance (as fraction) from nearest totalistic rule
    tot_pred = np.zeros_like(R)
    for s in range(6):
        mask = _TSUM == s
        if mask.sum() > 0:
            gm = R[:, mask].mean(axis=1, keepdims=True)       # (N,1)
            tot_pred[:, mask] = (gm >= 0.5).astype(np.float32)
    tot_dev = (R != tot_pred).mean(axis=1)

    out[:, 39] = is_tot.astype(np.float32)
    out[:, 40] = is_ot.astype(np.float32)
    out[:, 41] = tot_dev

    # ── Group E: sensitivity ──────────────────────────────────────────────
    sens = np.empty((N, 5), dtype=np.float32)
    for k, (pa, pb) in enumerate(_SENS_PAIRS):
        sens[:, k] = (R[:, pa] != R[:, pb]).mean(axis=1)
    out[:, 42:47] = sens
    out[:, 47] = sens.mean(axis=1)
    out[:, 48] = sens[:, 2] - sens[:, [0, 1, 3, 4]].mean(axis=1)

    # ── Group F: conditional output distribution ──────────────────────────
    for key in range(10):
        mask = _OT_KEY == key
        out[:, 49 + key] = R[:, mask].mean(axis=1) if mask.sum() > 0 else 0.0

    # ── Group G: key-pattern outputs ──────────────────────────────────────
    # pattern 4  = (0,0,1,0,0) isolated centre cell
    # pattern 0  = (0,0,0,0,0) empty neighbourhood
    # pattern 31 = (1,1,1,1,1) full neighbourhood
    # pattern 8  = (0,1,0,0,0) left-1 neighbour only
    # pattern 2  = (0,0,0,1,0) right-1 neighbour only
    # pattern 14 = (0,1,1,1,0) centre three cells
    out[:, 59] = R[:, 4]
    out[:, 60] = R[:, 0]
    out[:, 61] = R[:, 31]
    out[:, 62] = R[:, 8]
    out[:, 63] = R[:, 2]
    out[:, 64] = R[:, 14]

    sum2 = _TSUM == 2
    sum4 = _TSUM == 4
    out[:, 65] = R[:, sum2].mean(axis=1)                          # birth from sparse
    out[:, 66] = (1.0 - R[:, sum4]).mean(axis=1)                  # death at dense

    # ── Group H: information-theoretic ───────────────────────────────────
    lam_c = np.clip(lam, 1e-6, 1.0 - 1e-6).astype(np.float64)
    entropy = -lam_c * np.log2(lam_c) - (1.0 - lam_c) * np.log2(1.0 - lam_c)
    out[:, 67] = np.nan_to_num(entropy, nan=0.0).astype(np.float32)

    # Z-parameter: fraction of patterns where centre-cell flip leaves output unchanged
    out[:, 68] = (R == R[:, _CENTER_FLIP]).mean(axis=1)

    # Activity variance: mean of per-center-value variance across neighbour-sum values
    act_var = np.zeros(N, dtype=np.float32)
    for c in range(2):
        means_ns = []
        for ns in range(5):
            key = c * 5 + ns
            mask = _OT_KEY == key
            if mask.sum() > 0:
                means_ns.append(R[:, mask].mean(axis=1))
        if means_ns:
            stacked = np.stack(means_ns, axis=1)   # (N, #ns_values)
            act_var += stacked.var(axis=1)
    out[:, 69] = act_var / 2.0

    return out
