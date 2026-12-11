# Uttarakhand: 17-factor FR + ML landslide susceptibility (state-wide)

Replicates the Aizawl workflow (17 Sonker factors -> Frequency Ratio -> RF / LR / XGBoost
with 1 km buffered spatial LOOCV) for the whole of Uttarakhand (53,418 km², 13 districts)
at 30 m in EPSG:32644. `lsi_pipeline/` is unchanged; Uttarakhand plugs in through
`configs/uttarakhand.yaml` as README §11 describes.

## Run order

Downloads and intermediates live in `%USERPROFILE%\lsi_data\uttarakhand` (override with
`LSI_UK_DATA`); outputs in `outputs_uttarakhand/` (gitignored); curated results in
`results/uttarakhand_primary/`.

```powershell
python -m uttarakhand.boundary          # geoBoundaries state + districts, 30 m mask
python -m uttarakhand.inventory         # NASA GLC (+ OSM) inventory, Far-West Nepal test set
python -m uttarakhand.terrain           # GDAL + GRASS (QGIS 3.44) 30 m terrain factors
python -m uttarakhand.b4_stack          # CHIRPS, USGS, GEM, SoilGrids, WorldCover, S2 NDVI at 90 m
python -m uttarakhand.ndvi_patch 44RLU 44RMU   # full S2 scenes where B4 kept only orbit slivers
python -m uttarakhand.other_factors     # 30 m layers incl. GGMplus Bouguer, OSM roads, GLiM
python -m uttarakhand.classify          # 17 class rasters + class_scheme.json
python -m uttarakhand.fr                # FR table, LSI = ΣFRn, Jenks zones, AUCs
python extract_training_data.py --study-config configs/uttarakhand.yaml --grid --grid-stride 8
python run_pipeline.py --study-config configs/uttarakhand.yaml `
  --input outputs_uttarakhand/ml_primary/landslide_training_data.csv `
  --grid outputs_uttarakhand/ml_primary/uttarakhand_grid.csv --output results/uttarakhand_primary
python -m uttarakhand.ml_eval --tag primary   # RF/LR/XGB zones, capture, Nepal transfer AUC
python -m uttarakhand.fr --physical-only      # ablation: drop roads + land cover
python -m uttarakhand.scar_transfer           # FR + RF/LR/XGB trained on Far-West Nepal scars
python -m uttarakhand.maps                    # figures + qgis_spec.json
& "C:\Program Files\QGIS 3.44.12\bin\python-qgis-ltr.bat" uttarakhand/qgis_project.py outputs_uttarakhand/qgis_spec.json
```

Everything after the factor builds is chained in `bash uttarakhand/run_all.sh` (Git Bash).

Comparison with the original Aizawl run (reads its saved results from the main checkout):
`python -m uttarakhand.compare_aizawl` → `outputs_uttarakhand/compare/` (findings in
`results/uttarakhand/compare/comparison.md`).

Sensitivity run with every inventory point: `python -m uttarakhand.fr --all` and the same
pipeline commands with `configs/uttarakhand_all.yaml` / `--tag all`.

## Data sources

| # | Factor | Source | Notes |
|---|--------|--------|-------|
| — | Inventory | NASA Global Landslide Catalog (repo CSV) | 205 records inside the state outline → 187 after 250 m dedup; **79 with ≤ 5 km accuracy (primary)** |
| — | External test | Far-West Nepal inventory, Zenodo 10.5281/zenodo.4290100 (CC BY 4.0) | 12,356 mapped scars inside the grid, just east of the Kali river; external test for the GLC models, training set for the scar-trained variant |
| 1 | Rainfall | CHIRPS v2.0 annual, 1991-2020 mean | quintiles |
| 2 | Earthquake | USGS FDSN, M ≥ 4, 1970-2025 (1,055 events) | IDW magnitude, quintiles |
| 3-6, 12-14 | Slope, altitude, drainage distance, TRI, STI, TWI, SPI | Copernicus GLO-30 (AWS open data) | gdaldem + GRASS r.watershed (MFD) |
| 7 | Geomorphology | GRASS r.geomorphon (search 450 m) | 10 forms → 6 groups |
| 8 | Geology | GLiM (Hartmann & Moosdorf 2012), 5° tiles | 10 lithologies in the state. **Personal research use only, not for redistribution**: do not commit derived rasters |
| 9 | Soil | ISRIC SoilGrids 250 m texture | USDA texture → 5 groups (NBSS map is not open) |
| 10 | Gravity | GGMplus gravity disturbance (Hirt et al. 2013) | dg − 0.1119·h (simple Bouguer), quintiles |
| 11 | Faults | GEM Global Active Faults | 0-2 / 2-5 / 5-10 / 10-20 / > 20 km (GEM traces are sparse here) |
| 15 | Roads | OSM (Geofabrik India central + northern zones, Nepal) | motorway … service, distance classes |
| 16 | LULC | ESA WorldCover 2021 (10 m → 90 m dominant) | 7 classes incl. snow/ice |
| 17 | NDVI | Sentinel-2 L2A Nov-Feb median (Planetary Computer) | Aizawl breaks; winter gaps filled (see below) |

## Deviations from Aizawl (and why)

- **Class breaks** widened where Aizawl's would collapse in Uttarakhand (altitude 200-7,800 m;
  faults median 53 km away; roads). Quantile breaks (rainfall, quake, gravity, TRI, STI, TWI, SPI)
  are computed over the state. All breaks are in `outputs_uttarakhand/class_scheme.json`.
- **Primary inventory filtered to ≤ 5 km accuracy**: the median GLC point in Uttarakhand is
  10 km from the event, which is larger than most terrain features.
- **LULC** from ESA WorldCover instead of ESRI LULC; **soil** from SoilGrids instead of NBSS.
- **ML maps** are predicted on a 240 m lattice (state-wide 30 m prediction is not needed for
  zoning); the FR LSI is computed at full 30 m.

## Inventory: what was looked for

Mapped (polygon) inventories inside Uttarakhand that would replace the news-located GLC points:

- **GSI Bhukosh / NLSM**: needs a login (out of scope: open data only).
- **NERC Bhagirathi-Bhilangna multi-temporal inventory 2011-2025** (BGS NGDC item 193797):
  embargoed until the 2028 review date.
- **UGLC** (Zenodo 10.5281/zenodo.16755044): no Indian source, no tile over the Himalaya.
- **NASA COOLR** feature services: unreachable (404) on 2026-12-07.
- **OSM** `natural=landslide`: one feature in the state.

Hence two designs side by side:

1. **Primary (replication)**: FR/ML trained on GLC points ≤ 5 km, as Aizawl. Validated on the
   held-out GLC points and, externally, on the Far-West Nepal mapped scars.
2. **Scar-trained variant** (`scar_transfer.py`): FR/ML trained on the Far-West Nepal scars
   (same Kumaon-Sudurpashchim belt, same factor classes), 5-fold 5 km spatial-block CV inside
   Nepal, then applied to Uttarakhand and checked against the GLC points.

A **physical-factors-only ablation** (`fr.py --physical-only`) drops roads and land cover,
which mostly record where landslides are reported (Aizawl caveat C1).

## Data fixes made along the way

- Sentinel-2 links are signed once at STAC search and expire after ~1 h; `b4_stack.py`
  re-signs each asset at read time and always crawls STAC (the cached-scene shortcut had left
  51 % of the state without NDVI).
- The B4 builder counts any scene with one valid pixel towards its 6-per-tile quota, so tile
  44RLU got six thin orbit-edge strips and left a ~8,000 km² rectangle without data.
  `ndvi_patch.py` adds up to 4 full scenes (>= 300k valid pixels) for 44RLU and 44RMU and
  writes the median of all 125 cached scenes to `work/ndvi_median_90m.tif`.
- The Nov-Feb window (Aizawl's dry season) is the Himalayan winter: snow and long terrain
  shadows still leave 27.1 % of the grid without a valid pixel. Gaps on snow/ice or barren
  land, or above 4,500 m, get NDVI 0 (22.4 % of the grid); the rest (shadow, cloud; 4.7 %)
  take the nearest observed pixel. `work/ndvi_fill_90m.tif` maps the filled cells.
  A pre-monsoon (Apr-May) composite would be the better choice for a rerun.
- Two GLC records tagged "Uttarakhand" lie just inside Uttar Pradesh; the inventory keeps
  only points inside the state outline.
- Road distance includes the Nepal OSM extract, so the external test area is not scored as
  ~50 km from any road.
