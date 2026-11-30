# Distance-to-roads factor: diagnosis

Date: 2026-12-01. Branch `fix/roads-distance` (from `main` @ 10385c3).

## Summary

`final_maps/sonker_17/S17_15_Distance_roads_classes.tif` has one value (1) on all
3,827,299 valid cells because **the continuous distance raster was computed in pixel
units, not metres**, and was then reclassified with Sonker et al. (2022) **metre** breaks
(0–1000 m, 1000–2000 m, …). The district-wide maximum "distance" was 284.1 (pixels,
really 8.5 km). That is below the first break of 1000, so every cell became class 1.
The road data itself is fine. It is a processing error, not a finding.

## 1. Roads source

| Item | Value |
|---|---|
| Raw extract | Geofabrik OSM `gis_osm_roads_free_1.shp` (in `LSI_btp_sikkim_replication/00_drop_raw/11_roads/`), EPSG:4326, 302,885 LineStrings (NE India) |
| District | `final_maps/AIZWAL.shp`, EPSG:4326, 1 polygon, 3,450 km² |
| Network used | `roads_aizawl_network.gpkg` (in `01_processed/`; same file as `final_maps/sonker_roads_aizawl_network.gpkg` on `feat/distance-to-roads`): EPSG:32646, 4,584 MultiLineStrings, 2,723 km, clipped to the district |
| Road classes in network | residential 886 km, unclassified 846, trunk 358, primary 245, tertiary 244, service 121, secondary 23, living_street 0.5 |
| Raw OSM clipped to district | 5,917 features, 3,580 km. The extra 857 km are `track` (496), `path` (356), `steps`, `footway`, `pedestrian`: non-motorable, deliberately excluded |

Every motorable class in the network matches the raw extract to the kilometre, so **no
roads are missing**. The district has roads (density 0.79 km/km²), so the input data is
not wrong, and the fix can proceed (no stop after Step 1).

## 2. Continuous distance raster

| File (`01_processed/`) | CRS / pixel | Grid | Values |
|---|---|---|---|
| `distance_to_roads.tif` (unclipped) | EPSG:32646, 30 m | 2033×4100, origin (461000, 2700500) | min 0, max 1008.9, mean 198.2, no nodata |
| `distance_to_roads_clip.tif` (input to the reclass; also `final_maps/sonker_distance_to_roads.tif` on `feat/distance-to-roads`) | EPSG:32646, 30 m | 1993×4064, origin (461700, 2699970), **not aligned** to the 16-factor grid | min 0, **max 284.1**, mean 41.6, nodata -9999 |

**Units test.** I recomputed the Euclidean distance in metres from the same network on the
16-factor grid (rasterise at 30 m, `scipy.ndimage.distance_transform_edt` × 30 m). The
correlation with `distance_to_roads_clip.tif` is 0.9999, and the **median ratio is
exactly 30.00**: the raster is in pixels. The true distances are min 0, **max 8,509 m**,
mean **1,244 m**. Pixel units are GDAL proximity's default (`DISTUNITS=PIXEL`).

## 3. Reclassification step

- No reclass script for roads exists in the repo, `results/`, or the replication folder.
  The step was done interactively in QGIS (`01_processed/_tmp_roads_warp_sonker.tif` and
  `_tmp_roads_reclass_sonker.tif`, 31 Aug). `BTP_1.qgz` has no roads layers (32 data
  sources, none for roads or distance).
- `02_fr_tables/compute_fr_lsi.py` reads the class raster `roads_dist_reclass_sonker.tif`
  (identical to the repo's `S17_15_Distance_roads_classes.tif`). It records the source as
  `distance_to_roads_clip.tif` with Sonker labels **1: 0–1000 m, 2: 1000–2000, 3: 2000–3000,
  4: 3000–4000, 5: >4000 m**. Its own caveat already says "WEAK: almost all Aizawl cells
  are class 1", but it attributes this wrongly to a "dense OSM road network".

## 4. Causes tested

| Hypothesis | Verdict |
|---|---|
| Distance in km vs thresholds in m | No. The values are pixels (ratio 30), not km (that would be ratio 1000) |
| Roads in EPSG:4326, distance in degrees | No. The network and raster are both EPSG:32646 |
| **Threshold above max distance** | **Yes, as the consequence**: the pixel max of 284 is below the 1000 m first break |
| **Distance computed in pixels** | **Yes, root cause** |
| Wrong input layer | No. The right network, wrong units |

## 5. `feat/distance-to-roads` vs `main`

`origin/feat/distance-to-roads` (5bdb234) adds only `final_maps/sonker_distance_to_roads.tif`
(the same pixel-unit raster as above, on an unaligned 1993×4064 grid) and
`final_maps/sonker_roads_aizawl_network.gpkg` (the network above). `main` has the class
raster only. Neither has a metre-based distance.

## 6. Other observations (not changed)

- `01_processed/roads_dist_paper.tif` (24 Nov) has 5 classes, but they overlap in true
  distance (class 1 covers 0–4,227 m and class 5 covers 1,172–8,549 m). So they are not
  distance thresholds on a correct raster. Not used.
- The replication folder's current faults factor and FR table (24 Nov) differ from the
  repo. The repo matches the archived `02_fr_tables/_backup_gem4/` snapshot and
  `faults_dist_reclass_sonker_gem4.tif` exactly. Step 4 therefore re-runs the FR/LSI
  computation against the repo's own rasters, so no other factor changes.
- The reference grid of the 16 factors is the `sonker_17` grid (EPSG:32646, 30 m,
  2003×4066, origin 461520, 2700000), which is also the grid `compute_fr_lsi.py` uses.
  `DEM_UTF_FINAL.tif` is on a different, non-square grid (28.25 × 30.75 m, 7256×7213),
  so the regenerated roads raster follows the 16 factors, not `DEM_UTF_FINAL.tif`.
- The figure scripts named in the task (`fig_factors_all.py`, fig06/10/11/12) and a
  `compute.py` are not in the repo or anywhere under the user folder. The FR/LSI script is
  `compute_fr_lsi.py`.
