from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent
DATASET_DIR = ROOT / "dataset"
OUTPUTS_DIR = ROOT / "outputs"
FEATURES_DIR = OUTPUTS_DIR / "features"
MODELS_DIR   = OUTPUTS_DIR / "models"
RESULTS_DIR  = OUTPUTS_DIR / "results"
FIGURES_DIR  = OUTPUTS_DIR / "figures"

RULE_LEVEL_CSV = DATASET_DIR / "rule_level_mean_std_100000rules_20seeds_guard_corrected.csv"
SEED_LEVEL_CSV = DATASET_DIR / "seed_level_predictions_100000rules_20seeds_guard_corrected.csv"
MANIFEST_JSON  = DATASET_DIR / "dataset_manifest_100000rules_20seeds_guard_corrected.json"

FEATURES_CSV      = FEATURES_DIR / "static_features_100k.csv"
FEATURES_NPY      = FEATURES_DIR / "static_features_100k.npy"
RULE_IDS_NPY      = FEATURES_DIR / "rule_ids_100k.npy"
SPLIT_INDICES_NPZ = FEATURES_DIR / "split_indices.npz"

# ── CA definition ──────────────────────────────────────────────────────────
N_NEIGHBORS      = 5          # 5-cell neighbourhood
N_STATES         = 2          # binary
N_PATTERNS       = 2 ** N_NEIGHBORS   # 32
RULE_SPACE_SIZE  = 2 ** N_PATTERNS    # 2^32 = 4 294 967 296

# ── Classes ────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Homogeneous", "Blinker", "Propagating", "Chaotic", "Complex"]
N_CLASSES   = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_NAMES)}

# Guarded probability columns (ground-truth targets)
MEAN_PROB_COLS = [f"mean_prob_guarded_{c.lower()}" for c in CLASS_NAMES]
STD_PROB_COLS  = [f"std_prob_guarded_{c.lower()}"  for c in CLASS_NAMES]

# ── Feature groups ─────────────────────────────────────────────────────────
FEATURE_GROUP_SLICES = {
    "raw_table":         slice(0,  32),
    "density":           slice(32, 35),
    "symmetry":          slice(35, 39),
    "totalistic":        slice(39, 42),
    "sensitivity":       slice(42, 49),
    "conditional_out":   slice(49, 59),
    "key_patterns":      slice(59, 67),
    "info_theory":       slice(67, 70),
}
N_FEATURES = 70

# ── Data split ─────────────────────────────────────────────────────────────
TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.10
TEST_FRAC   = 0.20
RANDOM_SEED = 42

# ── Training ───────────────────────────────────────────────────────────────
CV_FOLDS = 5
N_OPTUNA_TRIALS = 50
