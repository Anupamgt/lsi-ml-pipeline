# B4 validation against the Aizawl stack

Stack: `C:\Users\sharm\lsi_wt\b4-landcover\outputs_vlm\stage_b\b4_landcover.tif`  
Reference: `C:\Users\sharm\lsi-ml-pipeline-1\outputs_vlm\aizawl_stack.tif`

| New band | Reference | Method | Value | Spearman | n | Ref classes | Status |
|---|---|---|---|---|---|---|---|
| elevation_m | elevation_m | pearson | - |  |  |  | missing |
| slope_deg | slope_dem_deg | pearson | - |  |  |  | missing |
| rainfall_mm | rainfall_mm | pearson | - |  |  |  | missing |
| tri | tri_class | spearman | - |  |  |  | missing |
| twi | twi_class | spearman | - |  |  |  | missing |
| spi | spi_class | spearman | - |  |  |  | missing |
| sti | sti_class | spearman | - |  |  |  | missing |
| dist_drainage_m | drainage_dist_class | spearman | - |  |  |  | missing |
| dist_faults_m | faults_dist_class | spearman | - |  |  |  | missing |
| dist_roads_m | roads_dist_class | spearman | - |  |  |  | missing |
| eq_density | earthquake_class | spearman | - |  |  |  | missing |
| ndvi | ndvi_class | spearman | 0.116 |  | 94150 | 4 | below bar (check) |
| soil_clay_pct | soil_class | spearman | -0.254 |  | 93830 | 3 | below bar (check) |
| geology_glim_class | geology_class | cramers_v | - |  |  |  | missing |
| lulc_frac_built | lulc_class | auc_built | 0.708 |  | 94247 | 5 | below bar (check) |

Bars: {'pearson': 0.9, 'spearman': 0.3, 'cramers_v': 0.3, 'auc_built': 0.8}. Class-band comparisons use |rho| (class numbering direction varies). Constant reference bands (e.g. one geology or road class) cannot be validated this way and are reported as undefined.
