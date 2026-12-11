# Distance-to-roads fix: summary

Date: 2026-12-01. Diagnosis: [roads_diagnosis.md](roads_diagnosis.md).

## Root cause

The continuous distance-to-roads raster was computed in **pixel units** (GDAL proximity
default) instead of metres. Its district maximum was 284.1 "m" (really pixels = 8.5 km).
It was then classified with Sonker et al. (2022) metre breaks, whose first class is
0–1000 m, so every one of the 3,827,299 district cells became class 1. The OSM road data
was correct (2,723 km of motorable roads in the district, matching the raw extract).

## What changed

| Item | Before | After |
|---|---|---|
| Continuous raster | `distance_to_roads_clip.tif`, pixel units, unaligned 1993×4064 grid | `final_maps/sonker_17/S17_15_Distance_roads_m.tif`, **metres**, 16-factor grid (2003×4066, 30 m, EPSG:32646), -9999 outside district |
| Roads | network clipped to the district | same motorable OSM classes, **10 km buffer** around the district (6,640 features, 4,627 km) so border cells see roads just outside: `final_maps/sonker_roads_aizawl_network_buf10km.gpkg` |
| Class raster | 1 class (all cells = 1) | Sonker 1000 m classes (below) |
| Script | interactive QGIS | `rebuild_roads_distance.py` (reproducible) |

The original roads class raster is kept as `final_maps/sonker_17/S17_15_Distance_roads_classes_OLD.tif`
(`rebuild_roads_distance.py` reads it). The pre-fix tables and ML results
(`data/*_OLD.*`, `results/aizawl_17fr_OLD/`) were removed from the tree on 2026-12-11;
they remain in git history: `git show 008d8e0:data/fr_results_17factor_OLD.json`.

### Distance distribution (district cells)

| | Before (raster as stored, pixels) | After (metres) |
|---|---|---|
| min / max / mean | 0 / 284.1 / 41.6 | **0 / 6,703 / 1,210 m** (median 901 m) |
| 0–100 m | 91.0% (of pixel values) | 10.98% |
| 100–250 m | 9.0% | 9.68% |
| 250–500 m | 0% | 12.93% |
| 500–1000 m | 0% | 19.89% |
| 1000–2000 m | 0% | 25.15% |
| >2000 m | 0% | 21.38% |

### Classes and FR (Sonker et al. 2022 road classes, as already listed in `compute_fr_lsi.py`)

| Class | Range | Area before | Area after | Landslides (train / all) | FR before | FR after |
|---|---|---|---|---|---|---|
| 1 | 0–1000 m | 99.97% | 53.46% | 15 / 22 | 1.000 | **1.871** |
| 2 | 1000–2000 m | 0% | 25.14% | 0 / 0 | — | 0 |
| 3 | 2000–3000 m | 0% | 13.25% | 0 / 0 | — | 0 |
| 4 | 3000–4000 m | 0% | 5.81% | 0 / 0 | — | 0 |
| 5 | >4000 m | 0% | 2.32% | 0 / 0 | — | 0 |

All 22 GLC landslides lie within 1 km of a road. The GLC inventory is news-reported, so
part of this signal is reporting bias (events near roads get reported), not only physical
susceptibility. Read the roads FR with that in mind.

## FR/LSI recompute (only the roads factor changed)

`compute_fr_lsi.py` (in `LSI_btp_sikkim_replication/02_fr_tables/`) was re-run headless
with QGIS Python on a patched copy. Faults pointed to the `gem4` rasters the repo uses,
roads to the new rasters, and all outputs went to a scratch folder. The original script and
folder were not modified. **A baseline run with the old roads raster reproduced the repo's
FR table byte-for-byte (all 67 rows), plus the AUCs, zones and train/test split.** In the
fixed run, all 62 non-roads rows are identical to the repo. New LSI and zone rasters are in
`final_maps/sonker_17/LSI_FR17_frn_sum_30m.tif` and `LSI_FR17_zones_30m.tif`.

| FR model | Before | After |
|---|---|---|
| AUC, all 22 landslides (Mann-Whitney) | 0.8915 | **0.9242** |
| AUC, 7 hold-out landslides | 0.7918 | **0.8536** |

| Zone | Area before | Area after | Landslides before | Landslides after (test) |
|---|---|---|---|---|
| Very Low | 7.19% | 11.72% | 0 | 0 (0) |
| Low | 27.08% | 25.74% | 1 | 0 (0) |
| Medium | 34.14% | 29.83% | 1 | 2 (1) |
| High | 23.60% | 23.20% | 4 | 3 (2) |
| **Very High** | **8.00% (275.6 km²)** | **9.52% (328.0 km²)** | **16** | **17 (4)** |

## Training data and ML pipeline

- `data/landslide_training_data.csv`: same 44 points. The other 16 features are unchanged.
  `distance_roads_fr` now varies (1.871 for all 22 landslides, and 0 for 9 of 22
  pseudo-absences); before, it was a constant 1.0003.
- `data/aizawl_grid.csv`: same 2,393 cells; only `distance_roads_fr` changed.
- `run_pipeline.py` re-run into `results/aizawl_17fr/` with the same command as before.

| Model | Buffered LOOCV AUC (1 km) before | after | 5-fold CV AUC before | after |
|---|---|---|---|---|
| Random Forest | 0.8337 | **0.8533** | 0.8625 ± 0.1179 | 0.8825 ± 0.0727 |
| Logistic Regression | 0.7707 | **0.8430** | 0.7200 ± 0.1483 | 0.8525 ± 0.0850 |
| XGBoost | 0.7335 | **0.7727** | 0.8325 ± 0.1198 | 0.8625 ± 0.0944 |

`distance_roads_fr` RF importance: before, 0 (a constant feature, tied last with
elevation, TRI and geology); after, **0.082, rank 6 of 17**. Top 5 now: lulc 0.258, ndvi
0.111, gravity 0.105, faults 0.104, rainfall 0.087.

## Not done / follow-ups

- **Figures fig03_factors_all, fig06_fr17_lsi, fig10_models, fig11_importance,
  fig12_three_maps were not regenerated.** Their scripts (`fig_factors_all.py` and the
  others) are not in the repo or anywhere under the user folder. `run_pipeline.py` did
  regenerate `results/aizawl_17fr/roc_comparison.png` and `feature_importance.png`.
- The report text (README and FR report) was not edited, as instructed. Numbers quoted
  there (e.g. RF 0.8337 / LR 0.7707, roads "WEAK") are now out of date.
- The VLM work on `feature/vlm`/`feature/stage-b` locks RF 0.8337 / LR 0.7707 as the legacy
  benchmark. Those branches are not touched here.
- `pytest tests/`: 29 passed.
