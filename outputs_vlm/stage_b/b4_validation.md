# B4 validation against the Aizawl stack

Stack: `outputs_vlm\stage_b\b4_stack_aizawl.tif`  
Reference: `C:\Users\sharm\lsi-ml-pipeline-1\outputs_vlm\aizawl_stack.tif`

| New band | Reference | Method | Value | Spearman | n | Ref classes | Status |
|---|---|---|---|---|---|---|---|
| elevation_m | elevation_m | pearson | 0.999 | 0.999 | 94243 | 93987 | ok |
| slope_deg | slope_dem_deg | pearson | 0.724 | 0.746 | 94243 | 94020 | below bar (check) |
| rainfall_mm | rainfall_mm | pearson | 0.999 | 0.999 | 94247 | 92865 | ok |
| tri | tri_class | spearman | 0.013 |  | 94116 | 4 | below bar (check) |
| twi | twi_class | spearman | 0.364 |  | 94116 | 5 | ok |
| spi | spi_class | spearman | 0.294 |  | 94116 | 4 | below bar (check) |
| sti | sti_class | spearman | 0.467 |  | 94116 | 5 | ok |
| dist_drainage_m | drainage_dist_class | spearman | 0.893 |  | 94247 | 5 | ok |
| dist_faults_m | faults_dist_class | spearman | 0.184 |  | 94116 | 5 | below bar (check) |
| dist_roads_m | roads_dist_class | spearman | - |  | 94073 | 1 | undefined (constant band) |
| eq_density | earthquake_class | spearman | -0.086 |  | 94070 | 3 | below bar (check) |
| ndvi | ndvi_class | spearman | 0.116 |  | 94150 | 4 | below bar (check) |
| soil_clay_pct | soil_class | spearman | -0.254 |  | 93830 | 3 | below bar (check) |
| geology_glim_class | geology_class | cramers_v | - |  |  |  | missing |
| lulc_frac_built | lulc_class | auc_built | 0.708 |  | 94247 | 5 | below bar (check) |

Bars: {'pearson': 0.9, 'spearman': 0.3, 'cramers_v': 0.3, 'auc_built': 0.8}. Class-band comparisons use |rho| (class numbering direction varies). Constant reference bands (e.g. one geology or road class) cannot be validated this way and are reported as undefined.

## Orchestrator verification (independent checks, 2026-09-29)

Rows below the bar were checked against the builders' own outputs, to separate builder bugs from reference-layer issues:

| Band | Check | Result | Verdict |
|---|---|---|---|
| slope_deg | B4 slope vs `np.gradient` of the B4 DEM | Pearson 0.994 | Builder math correct. The same method on the reference DEM vs the B4 DEM gives 0.756, so the gap is the DEM (ALOS vs Copernicus), not the code. |
| tri | B4 TRI vs B4 slope | Spearman 0.969 | B4 TRI is sane. Reference `tri_class` vs reference slope is 0.029, so **the reference TRI class layer looks broken**. |
| spi | vs `spi_class` | 0.294 (bar 0.3) | Borderline; TWI (0.36), STI (0.47) and drainage distance (0.89) agree. |
| dist_faults_m | median B4 distance per reference class 1..5 | 825, 1815, 2835, 3825, 13181 m | Monotonic. Spearman is low only because 74.5% of the reference is class 5. |
| eq_density | reference class shares | 96.2% class 3 | The reference is nearly constant, so it cannot validate the band. 131 USGS M≥4 events since 1970. |
| ndvi | B4 NDVI vs B4 tree fraction; reference `ndvi_class` vs reference forest | +0.404; 0.298 | B4 NDVI is consistent; the reference NDVI class layer is weakly tied to forest itself. |
| lulc_frac_built | 1 km block correlation with reference built-up | Pearson 0.845 | Same places; WorldCover labels less area as built-up (0.32% vs 1.6% of the grid), as expected for hill towns under canopy. |
| geology_glim_class | — | gap | GLiM vector is not programmatically downloadable. Set `LSI_GLIM_PATH` to a local copy. |

Stacks: `b4_stack_aizawl.tif` (26 bands) and `b4_stack_aizawl_no_settlement.tif` (17 bands, without the 8 LULC fractions and road distance); ≥ 99.8% valid pixels in every band. The TIFFs are gitignored; the stats JSONs are committed.
