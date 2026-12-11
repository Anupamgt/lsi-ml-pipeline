# B0 frozen-encoder probe (Aizawl)

## Pre-registered decision rule

Primary cell: design `matched` (LULC-matched), ratio 5, subset `all_22`, mean over seeds 0-2. Only the matched track counts.

- **GO**: probe AUC >= 0.65 with median-seed bootstrap CI lower bound > 0.5, or RF + embedding PCs beats RF on fold-wise FR by >= 0.03 on every seed.
- **WEAK**: 0.55 <= probe AUC < 0.65 (go; B1 weights the factor branch).
- **NO-GO**: otherwise (about 0.5). Stop and discuss before B1.

## Verdict

- **clay: GO**. Probe AUC 0.653, CI [0.509, 0.727], RF gain per seed [0.0889, 0.1593, 0.0488]
- **prithvi: GO**. Probe AUC 0.634, CI [0.511, 0.740], RF gain per seed [0.1044, 0.1304, 0.1882]

## Results

| Encoder | Method | Design | Ratio | Subset | AUC mean ± sd | Seeds | Median-seed 95% CI | p | n pos/neg |
|---|---|---|---|---|---|---|---|---|---|
| - | builtup_rule | matched | 1 | all_22 | 0.500 ± 0.000 | [0.5, 0.5, 0.5] | [0.36, 0.64] | 0.619 | 22/22 |
| clay | probe_lr | matched | 1 | all_22 | 0.668 ± 0.134 | [0.6116, 0.5393, 0.8533] | [0.43, 0.78] | 0.099 | 22/22 |
| prithvi | probe_lr | matched | 1 | all_22 | 0.660 ± 0.099 | [0.7128, 0.5207, 0.7459] | [0.54, 0.87] | 0.005 | 22/22 |
| - | builtup_rule | matched | 1 | le_5km | 0.565 ± 0.000 | [0.5653, 0.5653, 0.5653] | [0.42, 0.70] | 0.302 | 16/22 |
| clay | probe_lr | matched | 1 | le_5km | 0.670 ± 0.148 | [0.5994, 0.5341, 0.875] | [0.41, 0.79] | 0.159 | 16/22 |
| prithvi | probe_lr | matched | 1 | le_5km | 0.770 ± 0.076 | [0.7188, 0.7131, 0.8778] | [0.54, 0.88] | 0.013 | 16/22 |
| - | builtup_rule | matched | 5 | all_22 | 0.500 ± 0.000 | [0.5, 0.5, 0.5] | [0.38, 0.61] | 0.610 | 22/110 |
| clay | probe_lr | matched | 5 | all_22 | 0.653 ± 0.065 | [0.6219, 0.7426, 0.5934] | [0.51, 0.73] | 0.034 | 22/110 |
| prithvi | probe_lr | matched | 5 | all_22 | 0.634 ± 0.085 | [0.6318, 0.7393, 0.5314] | [0.51, 0.74] | 0.027 | 22/110 |
| - | rf_fr | matched | 5 | all_22 | 0.513 ± 0.059 | [0.5138, 0.5841, 0.4405] | [0.36, 0.67] | 0.413 | 22/110 |
| clay | rf_fr_plus_emb | matched | 5 | all_22 | 0.612 ± 0.104 | [0.6027, 0.7434, 0.4893] | [0.47, 0.73] | 0.064 | 22/110 |
| prithvi | rf_fr_plus_emb | matched | 5 | all_22 | 0.654 ± 0.043 | [0.6182, 0.7145, 0.6287] | [0.50, 0.74] | 0.021 | 22/110 |
| clay | probe_lr | matched | 5 | all_22_no_post_event | 0.540 ± 0.076 | [0.5691, 0.6145, 0.4364] | [0.40, 0.73] | 0.303 | 5/110 |
| prithvi | probe_lr | matched | 5 | all_22_no_post_event | 0.719 ± 0.066 | [0.8109, 0.66, 0.6855] | [0.50, 0.88] | 0.081 | 5/110 |
| - | builtup_rule | matched | 5 | le_5km | 0.565 ± 0.000 | [0.5653, 0.5653, 0.5653] | [0.45, 0.66] | 0.222 | 16/110 |
| clay | probe_lr | matched | 5 | le_5km | 0.570 ± 0.063 | [0.5619, 0.6511, 0.4972] | [0.41, 0.70] | 0.213 | 16/110 |
| prithvi | probe_lr | matched | 5 | le_5km | 0.765 ± 0.009 | [0.7693, 0.7722, 0.7528] | [0.61, 0.91] | 0.000 | 16/110 |
| - | rf_fr | matched | 5 | le_5km | 0.594 ± 0.047 | [0.6094, 0.6429, 0.5298] | [0.43, 0.77] | 0.081 | 16/110 |
| clay | rf_fr_plus_emb | matched | 5 | le_5km | 0.687 ± 0.103 | [0.696, 0.8077, 0.5568] | [0.54, 0.84] | 0.007 | 16/110 |
| prithvi | rf_fr_plus_emb | matched | 5 | le_5km | 0.695 ± 0.021 | [0.7173, 0.7006, 0.667] | [0.54, 0.84] | 0.005 | 16/110 |
| - | builtup_rule | region | 1 | all_22 | 0.826 ± 0.021 | [0.8409, 0.8409, 0.7955] | [0.74, 0.94] | 0.000 | 22/22 |
| clay | probe_lr | region | 1 | all_22 | 0.849 ± 0.071 | [0.9421, 0.8347, 0.7707] | [0.68, 0.95] | 0.000 | 22/22 |
| prithvi | probe_lr | region | 1 | all_22 | 0.789 ± 0.069 | [0.814, 0.8574, 0.6942] | [0.66, 0.95] | 0.000 | 22/22 |
| - | builtup_rule | region | 1 | le_5km | 0.891 ± 0.021 | [0.9062, 0.9062, 0.8608] | [0.80, 1.00] | 0.000 | 16/22 |
| clay | probe_lr | region | 1 | le_5km | 0.839 ± 0.071 | [0.8892, 0.8892, 0.7386] | [0.74, 1.00] | 0.000 | 16/22 |
| prithvi | probe_lr | region | 1 | le_5km | 0.853 ± 0.069 | [0.8778, 0.9233, 0.7585] | [0.70, 1.00] | 0.001 | 16/22 |
| - | builtup_rule | region | 5 | all_22 | 0.823 ± 0.006 | [0.8136, 0.8273, 0.8273] | [0.72, 0.92] | 0.000 | 22/110 |
| clay | probe_lr | region | 5 | all_22 | 0.881 ± 0.029 | [0.8401, 0.9045, 0.8992] | [0.81, 0.97] | 0.000 | 22/110 |
| prithvi | probe_lr | region | 5 | all_22 | 0.839 ± 0.039 | [0.8008, 0.8219, 0.893] | [0.69, 0.93] | 0.000 | 22/110 |
| - | rf_fr | region | 5 | all_22 | 0.800 ± 0.010 | [0.7882, 0.7994, 0.8136] | [0.66, 0.92] | 0.000 | 22/110 |
| clay | rf_fr_plus_emb | region | 5 | all_22 | 0.831 ± 0.036 | [0.7798, 0.8583, 0.8543] | [0.73, 0.96] | 0.000 | 22/110 |
| prithvi | rf_fr_plus_emb | region | 5 | all_22 | 0.829 ± 0.012 | [0.818, 0.8238, 0.8465] | [0.69, 0.94] | 0.000 | 22/110 |
| - | builtup_rule | region | 5 | le_5km | 0.888 ± 0.006 | [0.879, 0.8926, 0.8926] | [0.78, 0.99] | 0.000 | 16/110 |
| clay | probe_lr | region | 5 | le_5km | 0.861 ± 0.023 | [0.8324, 0.8631, 0.8881] | [0.70, 0.99] | 0.000 | 16/110 |
| prithvi | probe_lr | region | 5 | le_5km | 0.854 ± 0.024 | [0.8205, 0.8767, 0.8659] | [0.68, 1.00] | 0.000 | 16/110 |
| - | rf_fr | region | 5 | le_5km | 0.878 ± 0.008 | [0.8699, 0.8756, 0.8886] | [0.75, 0.98] | 0.000 | 16/110 |
| clay | rf_fr_plus_emb | region | 5 | le_5km | 0.894 ± 0.019 | [0.8702, 0.8974, 0.9153] | [0.78, 0.99] | 0.000 | 16/110 |
| prithvi | rf_fr_plus_emb | region | 5 | le_5km | 0.877 ± 0.010 | [0.8622, 0.8861, 0.8815] | [0.71, 1.00] | 0.000 | 16/110 |

Buffered LOOCV (1 km); PCA and scaler fit inside each fold. `le_5km` keeps positives with location accuracy <= 5 km and all negatives of the set. `region` = unmatched hull + 5 km negatives (reported-event control track; expect high AUC from towns). `all_22_no_post_event` drops dated positives whose event precedes the composite (probe_lr on the primary cell only).

## Provenance

- **Composite window**: `2015-11-01/2016-02-29` (one window for every point). Fill 99.84%. Fill order: `eo:cloud_cover then id`.
- **Contributing scenes**: `S2A_MSIL2A_20160204T041952_R090_T46QDM_20210528T021254,S2A_MSIL2A_20151116T043132_R090_T46QDM_20210413T000325,S2A_MSIL2A_20160204T041952_R090_T46QEM_20210528T021234,S2A_MSIL2A_20160204T041952_R090_T46QEL_20210528T021236,S2A_MSIL2A_20160105T042142_R090_T46QDM_20210527T085133,S2A_MSIL2A_20160204T041952_R090_T46QDL_20210528T021242,S2A_MSIL2A_20160105T042142_R090_T46QEL_20210527T085136,S2A_MSIL2A_20160105T042142_R090_T46QDL_20210527T085133,S2A_MSIL2A_20151206T042142_R090_T46QDL_20210413T122836,S2A_MSIL2A_20160105T042142_R090_T46QEM_20210527T085140,S2A_MSIL2A_20151116T043132_R090_T46QEM_20210413T000335,S2A_MSIL2A_20151116T043132_R090_T46QEL_20210413T000334`.
- **Skipped empty-on-AOI (orbit slivers, not counted)**: `S2A_MSIL2A_20151219T043212_R133_T46QDM_20210526T084850,S2A_MSIL2A_20151219T043212_R133_T46QDL_20210526T084845,S2A_MSIL2A_20160118T043122_R133_T46QDL_20210527T193142,S2A_MSIL2A_20160118T043122_R133_T46QDM_20210527T193143,S2A_MSIL2A_20160217T042842_R133_T46QDL_20210528T073707,S2A_MSIL2A_20160217T042842_R133_T46QDM_20210528T073708`.
- **Chip manifest**: 744 unique points, min valid fraction 0.9604; post_event positives 17/22.
- **Image dates (positives)**: {'2016-02-04': 22}.
- **Image dates (negatives)**: {'2016-02-04': 722}.
- **Encoders**:
  - `prithvi`: {"bands": ["B02", "B03", "B04", "B05", "B06", "B07"], "coords_encoding": [], "mean": [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], "num_frames_used": 1, "pooling": "mean over patch tokens, cls excluded", "repo": "ibm-nasa-geospatial/Prithvi-EO-2.0-300M", "std": [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]}
  - `clay`: {"band_keys": ["blue", "green", "red", "nir08", "swir16", "swir22"], "checkpoint": "made-with-clay/Clay v1.5", "gsd_m": 30.0, "pooling": "mean over patch tokens, cls excluded", "time_latlon": "zeros (not used)", "waves_um": [0.493, 0.56, 0.665, 0.865, 1.61, 2.19]}
- **Library versions**: {"kaggle": {"bundle": "1b13db77e1ba2988a12f455878418158d91bee53", "cuda": "12.8", "torch": "2.10.0+cu128"}, "local_python": "3.12", "numpy": "2.0.0", "pandas": "2.2.2", "sklearn": "1.9.1"}
