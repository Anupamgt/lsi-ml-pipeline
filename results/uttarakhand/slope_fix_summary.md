# Slope-class fix in the ISRO-trained models: old versus new

25 Dec 2026. Affects only models trained on the 6,825 ISRO landslides
(`isro_trained`, `isro_region_holdout`, `robustness`). News-trained, Nepal-scar-trained and
Aizawl results are unaffected.

## What was wrong

`uttarakhand/isro_trained.py` stored slope classes under `slope`, then overwrote them with slope
in degrees for the no-fit baseline. Every slope FR became 0, so the "17" and "21" factor models
really used 16 and 20, and flat cells were dropped from the background. Degrees now have their
own column, `slope_deg`.

| | Old | New |
|---|---|---|
| Background cells (180 m) | 1,643,398 | 1,648,731 |
| Slope FR: 0-15, 15-25, 25-35, 35-45, >45 deg | 0, 0, 0, 0, 0 | 0.304, 1.189, 1.353, 1.288, 0.860 |
| Slope importance, 17 factors (RF / XGB) | 0 / 0 | 0.045 / 0.030 |

## AUC, old → new (pre-monsoon NDVI stack)

| Test | Factors | FR | RF | LR | XGB |
|---|---|---|---|---|---|
| Train 2023, test 2014+2017 | 17 | 0.748 → 0.754 | 0.844 → 0.849 | 0.770 → 0.773 | 0.846 → 0.852 |
| Train 2023, test 2014+2017 | 21 | 0.795 → 0.796 | 0.861 → 0.867 | 0.829 → 0.832 | 0.865 → 0.870 |
| Train 2014+2017, test 2023 | 17 | 0.901 → 0.892 | 0.922 → 0.916 | 0.901 → 0.910 | 0.915 → 0.911 |
| Train 2014+2017, test 2023 | 21 | 0.905 → 0.898 | 0.934 → 0.931 | 0.920 → 0.925 | 0.928 → 0.927 |
| 10 km block CV | 17 | 0.870 → 0.892 | 0.924 → 0.937 | 0.887 → 0.906 | 0.927 → 0.938 |
| 10 km block CV | 21 | 0.889 → 0.907 | 0.935 → 0.946 | 0.910 → 0.925 | 0.937 → 0.947 |
| Region holdout (mean of 3) | 17 | 0.829 → 0.833 | 0.898 → 0.898 | see CSV | 0.900 → 0.900 |

**Do not read the block-CV rise as an improvement.** The extra background cells reshuffle the
random folds; the no-fit rules moved too (slope 0.603 → 0.594).

## Effect of slope alone

Same cells, folds and seeds, with slope FR forced to 0 and then switched on:

| Test | Factors | FR | RF | XGB |
|---|---|---|---|---|
| Train 2023, test 2014+2017 | 17 | 0.749 → 0.754 | 0.847 → 0.849 | 0.851 → 0.852 |
| Train 2014+2017, test 2023 | 17 | 0.901 → 0.892 | 0.916 → 0.916 | 0.911 → 0.911 |
| 10 km block CV | 17 | 0.890 → 0.892 | 0.936 → 0.937 | 0.938 → 0.938 |
| Train 2023, test 2014+2017 | 21 | 0.795 → 0.796 | 0.866 → 0.867 | 0.869 → 0.870 |

Slope adds at most 0.002 to RF and XGB here; TRI and the other terrain factors probably already
carry it. The rest of the shift comes from resampled backgrounds, negatives and folds.

## Winter-NDVI stack (`PROJECT_SUMMARY.md` §4b, `validation_report.md` §4b)

| Test | FR | RF | XGB |
|---|---|---|---|
| Train 2023, test 2014+2017 | 0.711 → 0.718 | 0.843 → 0.846 | 0.844 → 0.849 |
| Train 2014+2017, test 2023 | 0.889 → 0.879 | 0.913 → 0.910 | 0.905 → 0.908 |
| Chamoli 1999 | 0.497 → 0.513 | 0.803 → 0.815 | 0.800 → 0.800 |
| Nepal scars | 0.493 → 0.500 | 0.628 → 0.631 | 0.645 → 0.645 |

## Maps

Cells that change zone, almost all by one class: 17 factors FR 16%, RF 14%, LR 8%, XGB 14%;
21 factors FR 14%, RF 13%, LR 9%, XGB 14%.

## A second error fixed by the rerun

The old "no faults" rows in `factor_experiments.md` were run on winter NDVI but compared with a
pre-monsoon baseline. On one stack, dropping fault distance costs FR nothing back in time
(+0.002, not -0.035); RF and XGB lose 0.004 and 0.006.

## Conclusions that stand

RF and XGB remain the best maps on ISRO landslides, region holdout stays at 0.90, and slope alone
still beats every 17-factor ISRO-trained map on Chamoli and Nepal. The headline "0.84 on unseen
years" is now 0.85.

## Checks

The old code reproduces the published pre-monsoon AUC and FR tables byte for byte, and the winter
validation rows exactly. In the refreshed validation tables only ISRO-trained rows changed.
