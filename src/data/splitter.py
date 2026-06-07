"""Stratified train / val / test split with reproducible indices."""
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


def make_split(labels: np.ndarray, seed: int = config.RANDOM_SEED) -> dict:
    """
    Stratified split into train / val / test.

    Returns
    -------
    dict with keys 'train', 'val', 'test' → np.ndarray of integer indices
    """
    n = len(labels)
    idx_all = np.arange(n)

    # First: carve out test set
    test_frac = config.TEST_FRAC
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(sss1.split(idx_all, labels))

    # Then: split remaining into train / val
    val_frac_of_trainval = config.VAL_FRAC / (1.0 - test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_of_trainval,
                                   random_state=seed + 1)
    train_rel, val_rel = next(sss2.split(trainval_idx, labels[trainval_idx]))
    train_idx = trainval_idx[train_rel]
    val_idx   = trainval_idx[val_rel]

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def save_split(split: dict, path=None) -> None:
    import config as cfg
    path = path or cfg.SPLIT_INDICES_NPZ
    np.savez(path, **split)


def load_split(path=None) -> dict:
    import config as cfg
    path = path or cfg.SPLIT_INDICES_NPZ
    data = np.load(path)
    return {k: data[k] for k in data.files}
