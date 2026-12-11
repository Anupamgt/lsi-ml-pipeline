# Uttarakhand LSI: curated results

Start with `PROJECT_SUMMARY.md`: what was done, every result, and what is left.

Small summaries from `bash uttarakhand/run_all.sh` (run 2026-12-07). The full outputs (rasters,
QGIS project `Uttarakhand_LSI.qgz`, all 27 maps) are in `outputs_uttarakhand/` (gitignored).

- `fr_primary/`, `fr_all/`, `fr_primary_phys/`: FR tables, AUCs and zone shares for the GLC <= 5 km
  points, all 187 points, and the physical-factors-only ablation.
- `scar_transfer/`: FR + RF/LR/XGB trained on the Far-West Nepal mapped scars, applied to Uttarakhand.
- `../uttarakhand_primary/`, `../uttarakhand_all/`: `lsi_pipeline` ML runs (buffered LOOCV); pickles
  and the 240 m score tables are not committed.
- `dashboard/`: the CSVs behind the supervisor dashboard.
- `figures/`: susceptibility maps, study area, Nepal external test, QGIS layout.
- `compare/`: Aizawl vs Uttarakhand comparison (`comparison.md`, CSVs, four figures), from
  `python -m uttarakhand.compare_aizawl`.

GLiM-derived rasters are not included (GLiM is personal research use only).
