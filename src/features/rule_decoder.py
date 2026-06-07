"""
Decode rule_id (32-bit unsigned int) to the 32-entry binary rule table
for a 1D, 2-state, 5-cell-neighbourhood CA.

Bit convention (Wolfram):
  Pattern index i  = 16·c_{-2} + 8·c_{-1} + 4·c_0 + 2·c_{+1} + 1·c_{+2}
  r[i] = (rule_id >> i) & 1
"""
import numpy as np


def decode_rule(rule_id: int) -> np.ndarray:
    """Return length-32 uint8 array: r[i] = output for neighbourhood pattern i."""
    rid = np.int64(rule_id)
    return np.array([(rid >> i) & 1 for i in range(32)], dtype=np.uint8)


def decode_rules_batch(rule_ids) -> np.ndarray:
    """
    Vectorised decode for N rule_ids.

    Parameters
    ----------
    rule_ids : array-like of int, shape (N,)

    Returns
    -------
    np.ndarray, shape (N, 32), dtype uint8
    """
    rule_ids = np.asarray(rule_ids, dtype=np.int64)
    shifts = np.arange(32, dtype=np.int64)
    # Broadcasting: (N,1) >> (1,32) → (N, 32)
    return ((rule_ids[:, None] >> shifts[None, :]) & 1).astype(np.uint8)


def pattern_to_cells(pattern_idx: int) -> tuple:
    """Return (c_{-2}, c_{-1}, c_0, c_{+1}, c_{+2}) for a 5-bit pattern index."""
    return tuple((pattern_idx >> (4 - k)) & 1 for k in range(5))


def cells_to_pattern(cells) -> int:
    """Inverse of pattern_to_cells."""
    result = 0
    for k, c in enumerate(cells):
        result |= (int(c) << (4 - k))
    return result
