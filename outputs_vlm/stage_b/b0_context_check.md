# B0 post-hoc confound check: urban context at chip scale

**Not pre-registered.** B0 matched negatives on land cover at the point; chips span ~6.7 km. `nb_built` = Build-up share of the 224 x 224 px window (LULC class raster).

| design | subset | seed | nb_rule_auc | nb_gap | prithvi_auc | prithvi_ci | clay_auc | clay_ci |
|---|---|---|---|---|---|---|---|---|
| matched (B0) | all_22 | 0 | 0.721 | 0.176 |  |  |  |  |
| matched (B0) | all_22 | 1 | 0.713 | 0.163 |  |  |  |  |
| matched (B0) | all_22 | 2 | 0.691 | 0.144 |  |  |  |  |
| rematched (LULC + nb_built) | all_22 | 0 | 0.616 | 0.025 | 0.541 | [0.40, 0.67] | 0.563 | [0.43, 0.70] |
| rematched (LULC + nb_built) | all_22 | 1 | 0.620 | 0.027 | 0.611 | [0.47, 0.74] | 0.558 | [0.42, 0.70] |
| rematched (LULC + nb_built) | all_22 | 2 | 0.616 | 0.025 | 0.540 | [0.41, 0.66] | 0.550 | [0.41, 0.70] |
| rematched (LULC + nb_built) | le_5km | 0 | 0.685 | 0.030 | 0.634 | [0.45, 0.79] | 0.284 | [0.17, 0.41] |
| rematched (LULC + nb_built) | le_5km | 1 | 0.685 | 0.030 | 0.616 | [0.43, 0.78] | 0.210 | [0.10, 0.34] |
| rematched (LULC + nb_built) | le_5km | 2 | 0.685 | 0.030 | 0.623 | [0.43, 0.79] | 0.279 | [0.16, 0.40] |

Reading: on the B0 matched sets, `nb_built` alone (an unfitted rule, like the built-up rule) scores higher than either probe, so the B0 GO can be explained by urban context. After re-matching on `nb_built` (gap not fully closed: the negative pool is thin in very built-up surroundings), the probes fall to CIs that include 0.5.
