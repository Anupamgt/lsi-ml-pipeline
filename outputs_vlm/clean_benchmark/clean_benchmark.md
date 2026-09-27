# Clean FR/ML benchmark

This file is the **comparison baseline for VLM work**. It does not replace the
locked Phase 0 numbers in `outputs_vlm/baseline.md` (RF **0.8337**, LR **0.7707**).
Those stay historical until the user decides whether to re-lock.

Aizawl remains **test-only** for VLM training. This run is benchmark hygiene only.

## Why the locked numbers are optimistic

1. **FR leakage.** `data/fr_class_table_17factor.csv` was computed from 15 of the 22
   landslides (`fr_results_17factor.json` → `split.train_fids`; `N_i_train` sums to 15).
   Buffered LOOCV then tests on all 22, so those 15 already encode their own location.
2. **Location error.** NASA GLC `location_accuracy` on the 22 points: 1 km ×6, 5 km ×10,
   10 km ×2, 25 km ×2, 50 km ×2. Features are 30 m point samples.
3. **Pseudo-absences.** 22 random pixels (seed 42), ≥500 m from positives, reaching
   tens of kilometres north of the northernmost positive. A single draw.

## Method (this file)

- Fold-wise FR: `FR_c = (n_c / n_pos_train) / (area_pct_c / 100)`, Laplace `alpha=0.0`.
  Classes with `n_c = 0` get FR 0 (legacy convention). Area percents come from the FR table.
- Codes-only: RF on ordinal class codes, LR on one-hot codes. No FR at all.
- Buffered LOOCV radius = 1000 m, per-fold `StandardScaler`.
- Region-restricted negatives: convex hull of positives + 5000 m,
  ≥ 500 m from every positive, ratio in {1, 5},
  mean over 3 seeds.
- Neighbourhood variant: modal class within `r = min(accuracy, 5 km)`. Negative radii
  are a seeded shuffle of the positive radius multiset (no label leak from smoothing).

Runtime: **388.4 s** (`--fast` smoke config: fewer trees and seeds).

## Headline table

| Row | Encoding | Negatives | Subset | RF AUC | LR AUC | RF seed p2.5/97.5 | RF bootstrap CI (median seed) | Neg. north extent (m) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| legacy (locked) | table FR (leaky) | single draw, seed 42 | all 22 | **0.8337** | **0.7707** | — | — | ~56–70 km | historical; FR leak + one negative draw |
| fold-wise FR / legacy draw / all_22 | fold-wise FR | legacy draw | all_22 | 0.8388 | 0.8017 | [0.8388, 0.8388] | [0.6831, 0.9510] | 56051 | Single historical pseudo-absence draw (seed 42) |
| codes-only / legacy draw / all_22 | codes-only | legacy draw | all_22 | 0.8647 | 0.8202 | [0.8647, 0.8647] | [0.7204, 0.9796] | 56051 | Single historical pseudo-absence draw (seed 42)
| fold-wise FR / region ratio 1 / all_22 | fold-wise FR | region ratio 1 | all_22 | 0.7972 ± 0.0803 | 0.7831 ± 0.0083 | [0.7113, 0.8467] | [0.7158, 0.9456] | 951 | all 22 points |
| codes-only / region ratio 1 / all_22 | codes-only | region ratio 1 | all_22 | 0.7841 ± 0.0407 | 0.7486 ± 0.0158 | [0.7408, 0.8124] | [0.6685, 0.9333] | 951 | all 22 points |
| fold-wise FR / region ratio 5 / all_22 | fold-wise FR | region ratio 5 | all_22 | **0.7952 ± 0.0148** | 0.7877 ± 0.0074 | [0.7820, 0.8099] | [0.6831, 0.9020] | 2151 | all 22 points |
| codes-only / region ratio 5 / all_22 | codes-only | region ratio 5 | all_22 | 0.7861 ± 0.0224 | 0.7948 ± 0.0412 | [0.7639, 0.8063] | [0.6505, 0.9075] | 2151 | all 22 points |
| fold-wise FR / region ratio 5 / le_1km | fold-wise FR | region ratio 5 | le_1km | 0.9713 ± 0.0357 | 0.9704 ± 0.0513 | [0.9333, 0.9967] | [0.9397, 1.0000] | 3962 | sensitivity only (n=6) |
| codes-only / region ratio 5 / le_1km | codes-only | region ratio 5 | le_1km | 0.9815 ± 0.0321 | 0.9611 ± 0.0674 | [0.9472, 1.0000] | [1.0000, 1.0000] | 3962 | sensitivity only (n=6) |
| fold-wise FR / region ratio 1 / le_1km | fold-wise FR | region ratio 1 | le_1km | 0.9259 ± 0.0321 | 0.9537 ± 0.0802 | [0.8917, 0.9444] | [0.7423, 1.0000] | 3562 | sensitivity only (n=6) |
| fold-wise FR / region ratio 5 / le_5km | fold-wise FR | region ratio 5 | le_5km | 0.8536 ± 0.0109 | 0.7594 ± 0.0519 | [0.8455, 0.8652] | [0.7176, 0.9495] | 2962 | location_accuracy ≤ 5 km (n=16) |
| codes-only / region ratio 5 / le_5km | codes-only | region ratio 5 | le_5km | 0.8716 ± 0.0370 | 0.8211 ± 0.0400 | [0.8434, 0.9106] | [0.7333, 0.9628] | 2962 | location_accuracy ≤ 5 km (n=16) |
| fold-wise FR / region ratio 1 / le_5km | fold-wise FR | region ratio 1 | le_5km | 0.8438 ± 0.0614 | 0.7891 ± 0.0179 | [0.7783, 0.8859] | [0.6863, 1.0000] | 2162 | location_accuracy ≤ 5 km (n=16) |
| neighbourhood + fold-wise FR / region ratio 5 / all_22 | neighbourhood + fold-wise FR | region ratio 5 | all_22 | 0.8484 ± 0.0210 | 0.8181 ± 0.0082 | [0.8262, 0.8640] | [0.7183, 0.9607] | 2151 | Modal class within r=min(accuracy, 5 km); negative radii drawn from the positive radius distribution |

## Recommended clean benchmark (for VLM comparisons)

Use **fold-wise FR**, **region-restricted negatives**, **ratio 5**, **all 22 points**,
**mean over 3 seeds**: RF 0.7952 ± 0.0148
(2.5/97.5 [0.7820, 0.8099]; median-seed bootstrap [0.6831, 0.9020],
permutation p=0.0050), LR 0.7877 ± 0.0074.
This removes the train-set FR leak, keeps negatives inside a 5 km hull buffer of the
inventory, and averages the single-draw lottery. The locked RF **0.8337** / LR **0.7707**
remain the historical Phase 0 figures; they are not overwritten here.

This file is from `--fast` (3 seeds, 20 trees). The full config (30 seeds, 200 trees)
was not run here: the smoke run already took ~6.5 min, and 10× seeds plus 10× trees
would exceed the ~60 min budget. Re-run without `--fast` when you want the locked-style seed spread.

The ≤1 km subset (6 points) is a **sensitivity check only** — an AUC on n=6 is not a
stable ranking statistic. The neighbourhood / modal-class row is an ablation, not the headline:
it tests whether 30 m point samples are brittle given kilometre-scale GLC coordinates, with
negative radii matched to the positive radius distribution so smoothing is not a label leak.

## Repro

```text
python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml
python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml --fast
```

Laplace alpha = 0.0; RF n_estimators override = 20.

