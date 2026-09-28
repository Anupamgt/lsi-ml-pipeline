# Aizawl benchmark point sets (physical-susceptibility track)

These CSVs are the **LULC-matched** negative design for VLM comparison. NASA GLC
positives are news-reported events (15/22 sit on LULC class 3, Build-up, 1.6% of
the study area). Unmatched hull+5 km negatives almost never land on built-up, so
a one-feature rule `lulc == 3` reaches AUC ≈ 0.83 and beats clean RF. That is
**reporting bias**, not physical susceptibility.

GSI Bhukosh mapped polygons are **not available**. Labels stay the 22 GLC points.

## Design

- **Positives:** the 22 GLC landslides (same coordinates as
  `data/landslide_training_data.csv`, `target=1`).
- **Negatives:** sampled in the convex hull of the positives + 5 km, at least
  500 m from every positive. Per LULC class `c`, the negative count is
  `quota_c = k × n_pos_c` (exact). If class `c` is short inside the 5 km region,
  only that class may grow to 10 km, then 20 km.
- **Ratio 1 (these files):** 22 positives + 22 matched negatives — the VLM-sized
  set. Ratio 5 is for ML stability and is not exported here.
- **Seeds 0, 1, 2.** Each seed is an independent matched draw.
- **CRS:** EPSG:32646. Columns `x,y` use the same metre convention as
  `data/landslide_training_data.csv`.
- **LULC class codes** (from `data/fr_class_table_17factor.csv`, factor `lulc`):
  1 Water, 3 Build-up, 4 Barren, 5 Agriculture, 6 Forest.

By construction the built-up rule scores about 0.5 on these files. Use them for
the **physical-susceptibility** VLM track. The unmatched region-restricted
negatives remain the **reported-event** control track.

Aizawl is the test set only. Do not fine-tune a VLM on these points.

## B0 point sets (`b0_point_sets.csv`, Stage B)

Built by `python -m lsi_vlm.stage_b.points` from the same samplers and config
(`configs/clean_benchmark.yaml`) as the clean benchmark. One long table:

- `design`: `matched` (LULC-matched, headline physical-susceptibility track) or
  `region` (hull + 5 km, unmatched, reported-event control track).
- `ratio`: negatives per positive (1 or 5). `seed`: 0, 1, 2.
- `point_id`: stable id from coordinates rounded to 1 m. Sets that share a
  location share the id, so imagery chips are fetched once per location
  (744 unique locations).
- Positives carry `fid`, `location_accuracy_m` and `event_date` (from
  `final_maps/Aizawl_Points_UTM.gpkg`); negatives have `fid = -1`.
- The `matched` ratio-1 rows reproduce `matched_ratio1_seed{0,1,2}.csv` exactly.
