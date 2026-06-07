# 100k-rule large-inference dataset

This package combines the existing 30k-rule and non-overlapping 70k-rule
large-inference outputs into one deliverable.

## Files

- `seed_level_predictions_100000rules_20seeds_guard_corrected.csv`: seed-level predictions, 2,000,000 expected rows.
- `rule_level_mean_std_100000rules_20seeds_guard_corrected.csv`: rule-level aggregation, 100,000 expected rows.
- `dataset_manifest_100000rules_20seeds_guard_corrected.json`: machine-readable provenance and validation summary.

## Aggregation

Each rule is represented by `20` random initial-condition
seeds. The rule-level table reports class-wise mean and population standard
deviation (`ddof=0`) of both raw and homogeneous-guarded soft probabilities.

Class names are normalized in aggregate columns:

- Stable -> Blinker
- Propagate / Propagator -> Propagating

## Observed counts

- Seed-level rows: `2000000`
- Unique rules: `100000`
- Expected seeds per rule: `20`

