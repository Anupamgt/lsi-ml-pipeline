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
  mean over 10 seeds.
- Neighbourhood variant: modal class within `r = min(accuracy, 5 km)`. Negative radii
  are a seeded shuffle of the positive radius multiset (no label leak from smoothing).
- Built-up rule: score = 1 if `lulc == 3` else 0 (no fitting). LULC codes: 1 Water,
  3 Build-up, 4 Barren, 5 Agriculture, 6 Forest.
- Feature drops: RF/LR on fold-wise FR and codes-only after removing `lulc`, and after
  removing `lulc` + `ndvi` (NDVI is a land-cover proxy).
- LULC-matched negatives: same hull+5 km region and ≥500 m rule; per-class quota
  `k × n_pos_c`. A short class may grow to 10 km then 20 km (that class only).
- Stratified AUC: within built-up points and within non-built-up points on the
  recommended unmatched row. A one-class stratum is undefined.

Runtime: **1747.9 s**. Config: 10 seeds, n_estimators=100, n_jobs=-1.

## Headline table

| Row | Encoding | Negatives | Subset | RF AUC | LR AUC | RF seed p2.5/97.5 | RF bootstrap CI (median seed) | Neg. north extent (m) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| legacy (locked) | table FR (leaky) | single draw, seed 42 | all 22 | **0.8337** | **0.7707** | — | — | ~56–70 km | historical; FR leak + one negative draw |
| fold-wise FR / legacy draw / all_22 | fold-wise FR | legacy draw | all_22 | 0.8233 | 0.8017 | [0.8233, 0.8233] | [0.6797, 0.9453] | 56051 | Single historical pseudo-absence draw (seed 42) |
| codes-only / legacy draw / all_22 | codes-only | legacy draw | all_22 | 0.8760 | 0.8202 | [0.8760, 0.8760] | [0.7450, 0.9752] | 56051 | Single historical pseudo-absence draw (seed 42) |
| fold-wise FR / region ratio 1 / all_22 | fold-wise FR | region ratio 1 | all_22 | 0.7836 ± 0.0440 | 0.7636 ± 0.0331 | [0.7152, 0.8373] | [0.6521, 0.9368] | 1181 | all 22 points |
| codes-only / region ratio 1 / all_22 | codes-only | region ratio 1 | all_22 | 0.7916 ± 0.0374 | 0.7979 ± 0.0626 | [0.7404, 0.8577] | [0.6418, 0.9210] | 1181 | all 22 points |
| fold-wise FR / region ratio 5 / all_22 | fold-wise FR | region ratio 5 | all_22 | **0.8010 ± 0.0160** | 0.7776 ± 0.0167 | [0.7799, 0.8233] | [0.6595, 0.9370] | 3071 | all 22 points |
| codes-only / region ratio 5 / all_22 | codes-only | region ratio 5 | all_22 | 0.7995 ± 0.0271 | 0.7997 ± 0.0450 | [0.7593, 0.8424] | [0.6538, 0.9292] | 3071 | all 22 points |
| fold-wise FR / region ratio 5 / le_1km | fold-wise FR | region ratio 5 | le_1km | 0.9867 ± 0.0144 | 0.9800 ± 0.0219 | [0.9624, 1.0000] | [0.9429, 1.0000] | 4262 | sensitivity only (n=6) |
| codes-only / region ratio 5 / le_1km | codes-only | region ratio 5 | le_1km | 0.9883 ± 0.0226 | 0.9833 ± 0.0187 | [0.9390, 1.0000] | [1.0000, 1.0000] | 4262 | sensitivity only (n=6) |
| fold-wise FR / region ratio 1 / le_1km | fold-wise FR | region ratio 1 | le_1km | 0.9778 ± 0.0537 | 0.9722 ± 0.0600 | [0.8583, 1.0000] | [1.0000, 1.0000] | 1862 | sensitivity only (n=6) |
| fold-wise FR / region ratio 5 / le_5km | fold-wise FR | region ratio 5 | le_5km | 0.8698 ± 0.0316 | 0.7875 ± 0.0435 | [0.8105, 0.9025] | [0.7514, 0.9829] | 3722 | location_accuracy ≤ 5 km (n=16) |
| codes-only / region ratio 5 / le_5km | codes-only | region ratio 5 | le_5km | 0.8819 ± 0.0266 | 0.8336 ± 0.0516 | [0.8295, 0.9080] | [0.7729, 0.9891] | 3722 | location_accuracy ≤ 5 km (n=16) |
| fold-wise FR / region ratio 1 / le_5km | fold-wise FR | region ratio 1 | le_5km | 0.8645 ± 0.0420 | 0.7586 ± 0.0793 | [0.7830, 0.9189] | [0.7208, 0.9843] | 872 | location_accuracy ≤ 5 km (n=16) |
| neighbourhood + fold-wise FR / region ratio 5 / all_22 | neighbourhood + fold-wise FR | region ratio 5 | all_22 | 0.8146 ± 0.0288 | 0.8051 ± 0.0221 | [0.7719, 0.8643] | [0.6874, 0.9177] | 3071 | Modal class within r=min(accuracy, 5 km); negative radii drawn from the positive radius distribution |

## Reported-event track (unmatched region negatives)

**Headline for VLM comparison is the physical-susceptibility track below** (LULC-matched
negatives). The unmatched rows stay as the **reported-event** control: NASA GLC positives
are news-reported, so they sit in towns. GSI Bhukosh is not available.

Unmatched reference (fold-wise FR, region ratio 5, all 22,
mean over 10 seeds): RF 0.8010 ± 0.0160
(2.5/97.5 [0.7799, 0.8233]; median-seed bootstrap [0.6595, 0.9370],
permutation p=0.0005), LR 0.7776 ± 0.0167.
This removes the train-set FR leak and averages the single-draw lottery. The locked
RF **0.8337** / LR **0.7707** remain the historical Phase 0 figures.

The ≤1 km subset (6 points) is a **sensitivity check only** — an AUC on n=6 is not a
stable ranking statistic. The neighbourhood / modal-class row is an ablation, not the headline.

## Reporting-bias checks

15/22 GLC positives have LULC class 3 (Build-up; 1.6% of the study area). 0/22 legacy
negatives are built-up; about 2.6% of hull+5 km negatives are. A one-feature rule
`lulc == 3` therefore ranks the unmatched designs about as well as (or better than) RF.

| Check | Negatives | AUC | Bootstrap CI (median seed) | Notes |
|---|---|---|---|---|
| builtup_rule | legacy draw | 0.8409 | [0.7400, 0.9349] | Shortcut: score=1 if lulc==3 else 0 (no fit) |
| builtup_rule | region ratio 1 | 0.8250 ± 0.0187 | [0.7381, 0.9375] | Shortcut: score=1 if lulc==3 else 0 (no fit) |
| builtup_rule | region ratio 5 | 0.8277 ± 0.0087 | [0.7217, 0.9272] | Shortcut: score=1 if lulc==3 else 0 (no fit) |
| builtup_rule | matched ratio 1 | 0.5000 | [0.3589, 0.6491] | Shortcut on matched negatives; by construction AUC ≈ 0.5 |
| builtup_rule | matched ratio 5 | 0.5000 | [0.3867, 0.6090] | Shortcut on matched negatives; by construction AUC ≈ 0.5 |

| Encoding | Drop | Negatives | RF AUC | LR AUC |
|---|---|---|---|---|
| fold-wise FR | no LULC | region_r5 | 0.7606 ± 0.0340 | 0.7517 ± 0.0209 |
| codes-only | no LULC | region_r5 | 0.7510 ± 0.0257 | 0.7829 ± 0.0387 |
| fold-wise FR | no LULC+NDVI | region_r5 | 0.5686 ± 0.0588 | 0.6521 ± 0.0313 |
| codes-only | no LULC+NDVI | region_r5 | 0.5676 ± 0.0536 | 0.6171 ± 0.0337 |
| fold-wise FR | no LULC | region_r1 | 0.7451 ± 0.0727 | 0.7248 ± 0.0474 |
| codes-only | no LULC | region_r1 | 0.7388 ± 0.0619 | 0.7713 ± 0.0781 |
| fold-wise FR | no LULC+NDVI | region_r1 | 0.6041 ± 0.1166 | 0.6529 ± 0.0595 |
| codes-only | no LULC+NDVI | region_r1 | 0.5992 ± 0.1332 | 0.6471 ± 0.1056 |

### Stratified AUC (recommended unmatched row)

Fold-wise FR × RF × region ratio 5 × all 22, split by whether the **test point**
is built-up (median seed 7):

- Built-up: 0.4994 ± 0.1530 (n_pos=15, n_neg=3; 1 seed(s) undefined)
- Non-built-up: 0.4510 ± 0.0371 (n_pos=7, n_neg=107)

Same design, LR:

- Built-up: 0.4407 ± 0.2050 (n_pos=15, n_neg=3; 1 seed(s) undefined)
- Non-built-up: 0.3742 ± 0.0386 (n_pos=7, n_neg=107)

## Physical-susceptibility track (matched negatives)

**Headline recommendation for VLM comparison:** LULC-matched negatives, **ratio 1**
(22 pos + 22 neg) for the VLM-sized set in `data/benchmark_points/`, plus **ratio 5**
for ML stability. Keep the unmatched rows above as the reported-event track.

| Encoding | Drop | Ratio | RF AUC | LR AUC | Notes |
|---|---|---|---|---|---|
| fold-wise FR | none | 1 | 0.4936 ± 0.1173 | 0.5554 ± 0.1001 | LULC-matched negatives (physical-susceptibility track) |
| codes-only | none | 1 | 0.5111 ± 0.0867 | 0.5256 ± 0.0648 | LULC-matched negatives (physical-susceptibility track) |
| fold-wise FR | no LULC | 1 | 0.5361 ± 0.1249 | 0.5816 ± 0.0989 | LULC-matched negatives (physical-susceptibility track) | dropped lulc |
| codes-only | no LULC | 1 | 0.5267 ± 0.0885 | 0.5417 ± 0.0685 | LULC-matched negatives (physical-susceptibility track) | dropped lulc |
| fold-wise FR | no LULC+NDVI | 1 | 0.4945 ± 0.1357 | 0.5699 ± 0.1156 | LULC-matched negatives (physical-susceptibility track) | dropped lulc, ndvi |
| codes-only | no LULC+NDVI | 1 | 0.4293 ± 0.1281 | 0.5183 ± 0.0998 | LULC-matched negatives (physical-susceptibility track) | dropped lulc, ndvi |
| fold-wise FR | none | 5 | **0.5232 ± 0.0475** | 0.5816 ± 0.0540 | LULC-matched negatives (physical-susceptibility track) |
| codes-only | none | 5 | 0.5200 ± 0.0521 | 0.5572 ± 0.0530 | LULC-matched negatives (physical-susceptibility track) |
| fold-wise FR | no LULC | 5 | 0.5477 ± 0.0477 | 0.6030 ± 0.0426 | LULC-matched negatives (physical-susceptibility track) | dropped lulc |
| codes-only | no LULC | 5 | 0.5366 ± 0.0468 | 0.5629 ± 0.0493 | LULC-matched negatives (physical-susceptibility track) | dropped lulc |
| fold-wise FR | no LULC+NDVI | 5 | 0.5021 ± 0.0485 | 0.5831 ± 0.0487 | LULC-matched negatives (physical-susceptibility track) | dropped lulc, ndvi |
| codes-only | no LULC+NDVI | 5 | 0.4160 ± 0.0596 | 0.5493 ± 0.0650 | LULC-matched negatives (physical-susceptibility track) | dropped lulc, ndvi |

The built-up rule on matched negatives should sit near 0.5 (same LULC mix in both classes).
Observed builtup_rule matched ratio 1: 0.5000.
Observed builtup_rule matched ratio 5: 0.5000.

Matched ratio 5, fold-wise FR (ML-stable): RF 0.5232 ± 0.0475,
LR 0.5816 ± 0.0540.
Matched ratio 1, fold-wise FR (VLM-sized): RF 0.4936 ± 0.1173,
LR 0.5554 ± 0.1001.

## Repro

```text
python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml
python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml --fast
```

Laplace alpha = 0.0; RF n_estimators override = 100; n_jobs = -1; seeds = 10.

