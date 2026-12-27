# Viksit Bharat 2027 — conference figure pack

PNGs at **300 dpi**. Numbers are taken only from committed JSON/CSV under `results/`.
Winter-NDVI validation is the abstract baseline; see `results/uttarakhand/ndvi_premonsoon.md`
before quoting premonsoon external AUCs.

| File | Caption |
|---|---|
| `01_study_areas.png` | Aizawl vs Uttarakhand: area, inventory, FR and RF LOOCV, no-fit baselines. |
| `02_auc_collapse.png` | News-trained FR/RF look strong in CV, then fall to ~chance on 6,825 ISRO mapped landslides; slope/roads shown. |
| `03_uk_heatmap.png` | Heat-map of winter external AUCs (maps × ISRO / GSI / Chamoli). |
| `04_isro_time_holdout.png` | ISRO-trained temporal holdouts (early→2023 and 2023→early); honest claim is RF/XGB ≈ 0.85 (0.84 before the slope fix). |
| `05_side_by_side_notes.png` | Index of side-by-side map figures. |
| `05_side_by_side_zones.png` | Aizawl vs UK FR zones (from committed compare export). |
| `06_eval_protocol.png` | Evaluation flow: inventories → maps → 20k-cell background (seed 11) → AUC; local ring, baselines, holdouts. |
| `07_aizawl_baselines.png` | Aizawl abstract claims: leak-free RF 0.80 vs built-up 0.83 vs LULC-matched 0.52. |
| `08_isro_region_loro.png` | ISRO leave-one-region-out (foothills / Garhwal / Kumaon) with bootstrap 95% CIs. |
| `UK_V02_isro_on_fr_glc.png` | ISRO landslides on the news-trained FR map. |
| `UK_V03_isro_on_fr_scar.png` | ISRO landslides on the Nepal-scar-trained FR map. |
| `UK_V04_external_auc.png` | Dot plot: every map on every inventory (winter/premonsoon rerun). |
| `UK_V05_gsi_on_fr_glc.png` | GSI field-validated points on the news-trained FR map. |

Regenerate: `python -m uttarakhand.conference_figures`

Generated files:
- `01_study_areas.png`
- `02_auc_collapse.png`
- `03_uk_heatmap.png`
- `04_isro_time_holdout.png`
- `05_side_by_side_notes.png`
- `06_eval_protocol.png`
- `07_aizawl_baselines.png`
- `05_side_by_side_zones.png`
