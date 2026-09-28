# B4 validation against the Aizawl stack

Stack: `C:\Users\sharm\lsi_wt\b4-hazards\outputs_vlm\stage_b\b4_hazards.tif`  
Reference: `C:\Users\sharm\lsi-ml-pipeline-1\outputs_vlm\aizawl_stack.tif`

| New band | Reference | Method | Value | Spearman | n | Ref classes | Status |
|---|---|---|---|---|---|---|---|
| elevation_m | elevation_m | pearson | - |  |  |  | missing |
| slope_deg | slope_dem_deg | pearson | - |  |  |  | missing |
| rainfall_mm | rainfall_mm | pearson | 0.999 | 0.999 | 94247 | 92865 | ok |
| tri | tri_class | spearman | - |  |  |  | missing |
| twi | twi_class | spearman | - |  |  |  | missing |
| spi | spi_class | spearman | - |  |  |  | missing |
| sti | sti_class | spearman | - |  |  |  | missing |
| dist_drainage_m | drainage_dist_class | spearman | - |  |  |  | missing |
| dist_faults_m | faults_dist_class | spearman | 0.184 |  | 94116 | 5 | below bar (check) |
| dist_roads_m | roads_dist_class | spearman | - |  | 94073 | 1 | undefined (constant band) |
| eq_density | earthquake_class | spearman | -0.086 |  | 94070 | 3 | below bar (check) |
| ndvi | ndvi_class | spearman | - |  |  |  | missing |
| soil_clay_pct | soil_class | spearman | - |  |  |  | missing |
| geology_glim_class | geology_class | cramers_v | - |  |  |  | missing |
| lulc_frac_built | lulc_class | auc_built | - |  |  |  | missing |

Bars: {'pearson': 0.9, 'spearman': 0.3, 'cramers_v': 0.3, 'auc_built': 0.8}. Class-band comparisons use |rho| (class numbering direction varies). Constant reference bands (e.g. one geology or road class) cannot be validated this way and are reported as undefined.

## Roads plausibility (`roads_dist_class` is one class)

From OSM Overpass build meta on this grid:

- road density: **0.746 km / km²** (`road_km_per_km2`)
- share of grid within 1 km of a road: **0.574** (`frac_within_1km`)
- ways used: 10842 (highway types motorway…track; footway/path/steps excluded)
