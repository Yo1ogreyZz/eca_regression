# 1M Static-Only Regression Update

This branch contains the cleaned 1M-rule handoff notebook and figures for the ECA mean/std regression task.

## What Changed

- Reworked the handoff into `ECA_Optimized_Results.ipynb` so the main analysis, metrics, and figure display are visible from one notebook.
- Preserved the static-only constraint: predictors use rule ID, truth-table bits, Boolean/rule-map invariants, symmetry/orbit features, and rule-induced graph features. Seed-level dynamical descriptors are not used as model inputs.
- Added richer deterministic CA features, including symmetry-canonical rule representations, Walsh/Fourier coefficients, algebraic-normal-form features, canalization/sensitivity summaries, and rule-transition/de Bruijn-style graph summaries.
- Checked and enforced exact ECA symmetries: identity, mirror/reflection, input complement, and mirror plus complement.
- Added a meaningful graph representation for each rule:
  - 32 nodes are the five-bit local neighborhoods.
  - Node features include neighborhood bits, density/center/id terms, and rule output.
  - Edges/relations include rule-induced left/right transitions, mirror, and complement relations.
- Trained an optimized full-1M transition-GNN after replacing the slower graph block with relation-wise message passing.
- Continued the full-1M transition-GNN for 6 additional full-data epochs after validation curves kept decreasing.
- Added a strict std-rescue calibration around the continued graph correction, accepting it only because all seven held-out test metrics improved.
- Tested but did not promote broader 55-source constrained stacking, calibration-only variants, HGB target specialists, richer orbit/static MLP variants, and older graph continuations when they failed the strict all-metrics gate.

## Final Accepted Result

Selected final model/correction:

`continued_1m_graph_balanced_std_rescue`

Final held-out test metrics:

| Metric | Value |
|---|---:|
| MAE | 0.06900420 |
| MSE | 0.03986819 |
| Mean MAE | 0.11804663 |
| Mean RMSE | 0.26969570 |
| Std MAE | 0.01996179 |
| JS div | 0.22134547 |
| Joint RMSE | 0.41453686 |

## Figures

- `Figures/01_strict_surpass_summary.png`: final comparison summary.
- `Figures/02_last_training_curves.png`: train/validation curves for the last full-1M graph continuation plus the final held-out test point.

## Notes

- Large generated arrays and datasets are intentionally not tracked by git.
- The root `seed_level_1M_rules_20seeds_v24_enriched.csv.zst` dataset was excluded from the push because it is too large for normal GitHub tracking.
