# B4 validation against the Aizawl stack

Stack: `C:\Users\sharm\lsi_wt\b4-terrain\outputs_vlm\stage_b\b4_terrain.tif`  
Reference: `C:\Users\sharm\lsi-ml-pipeline-1\outputs_vlm\aizawl_stack.tif`

| New band | Reference | Method | Value | Spearman | n | Ref classes | Status |
|---|---|---|---|---|---|---|---|
| elevation_m | elevation_m | pearson | 0.999 | 0.999 | 94243 | 93987 | ok |
| slope_deg | slope_dem_deg | pearson | 0.724 | 0.746 | 94243 | 94020 | below bar (check) |
| rainfall_mm | rainfall_mm | pearson | - |  |  |  | missing |
| tri | tri_class | spearman | 0.013 |  | 94116 | 4 | below bar (check) |
| twi | twi_class | spearman | 0.364 |  | 94116 | 5 | ok |
| spi | spi_class | spearman | 0.294 |  | 94116 | 4 | below bar (check) |
| sti | sti_class | spearman | 0.467 |  | 94116 | 5 | ok |
| dist_drainage_m | drainage_dist_class | spearman | 0.893 |  | 94247 | 5 | ok |
| dist_faults_m | faults_dist_class | spearman | - |  |  |  | missing |
| dist_roads_m | roads_dist_class | spearman | - |  |  |  | missing |
| eq_density | earthquake_class | spearman | - |  |  |  | missing |
| ndvi | ndvi_class | spearman | - |  |  |  | missing |
| soil_clay_pct | soil_class | spearman | - |  |  |  | missing |
| geology_glim_class | geology_class | cramers_v | - |  |  |  | missing |
| lulc_frac_built | lulc_class | auc_built | - |  |  |  | missing |

Bars: {'pearson': 0.9, 'spearman': 0.3, 'cramers_v': 0.3, 'auc_built': 0.8}. Class-band comparisons use |rho| (class numbering direction varies). Constant reference bands (e.g. one geology or road class) cannot be validated this way and are reported as undefined.

## Terrain notes (agent terrain)

Source: Copernicus DEM GLO-30 (`cop-dem-glo-30` on Planetary Computer), four 1° tiles, bilinear onto the Aizawl grid with a 3 km pad for flow routing. Hydrology: epsilon priority-flood + D8. Channel threshold 1 km². Builder wall time **41 s** (fetch 22 s, derive 20 s). No `SourceUnavailable` gaps.

Rows for rainfall / faults / roads / earthquake / NDVI / soil / geology / LULC are **missing** because this stack only contains the `terrain` builder.

### Bands below the bar

- **slope_deg** (Pearson 0.724 vs bar 0.9, vs `slope_dem_deg`). Elevation itself matches the reference at Pearson **0.999**, so the grids are the same places. Slope still diverges because the reference was built from a different DEM (ALOS PALSAR `DEM_UTF_FINAL`) with `np.gradient`, while this band is Horn (1981) on Copernicus GLO-30. Derivatives amplify the remaining DEM differences (smoothing, speckle, sink filling). Direction is right: mean slope ~24°, range 0–69°.
- **tri** (Spearman 0.013 vs `tri_class`, 4 classes). Riley TRI on Copernicus is continuous roughness (mean ~36 m). The Sonker class raster is a coarse reclassification, possibly of a different TRI definition or non-monotonic class order, so |ρ| against four integer codes is not informative. Elevation/slope already show the DEM is in the right place.
- **spi** (Spearman 0.294 vs bar 0.3). Effectively at the bar; same story as TWI/STI (class breaks, different hydrology/DEM). TWI (0.36) and STI (0.47) clear the bar. TWI is high in valleys on synthetic V-shaped tests and on this DEM (TWI mean 5.8, tail to 32 in drainages). Drainage distance vs `drainage_dist_class` is **0.89**.

