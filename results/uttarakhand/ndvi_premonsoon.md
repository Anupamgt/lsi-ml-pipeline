# Premonsoon NDVI swap: before / after

Status: 13 Dec 2026. Season switch via `LSI_NDVI_SEASON=premonsoon` after
`python -m uttarakhand.ndvi_season premonsoon` (Mar–May 2021 Sentinel-2 median).

**Abstract claims are not updated here.** Several external AUCs moved by more than
0.02; those deltas are flagged below and left for a human decision.

## Composite quality

| | Winter (Nov–Feb) | Premonsoon (Mar–May 2021) |
|---|---|---|
| Clear-pixel gap before fill | 27.1% of the 90 m grid | **15.2%** (`ndvi_median_90m_premonsoon.json`) |
| Scenes used | (prior B4 builder + patch) | 91 scenes, 4 per MGRS tile (fallback partly clear) |
| Fill after swap | snow/ice/barren/>4500 m → 0; remainder nearest | same rule; log: 14.1% set to 0, 1.1% nearest-filled |

Premonsoon fills more of the state with observed NDVI. That is the intended fix.

## Cross-validation (news inventory, ≤ 5 km)

Winter numbers = committed `results/uttarakhand_*` before this swap.
Premonsoon = working-tree rerun (`rerun_premonsoon.log`, 11 Dec).

| Metric | Winter | Premonsoon | Δ |
|---|---:|---:|---:|
| FR success (train) | 0.915 | 0.909 | −0.006 |
| FR prediction (held-out 30%) | 0.823 | 0.818 | −0.005 |
| RF buffered LOOCV | 0.896 | 0.888 | −0.008 |
| LR buffered LOOCV | 0.899 | 0.894 | −0.005 |
| XGB buffered LOOCV | 0.869 | 0.865 | −0.003 |
| RF LOOCV (all 187 points) | 0.848 | 0.848 | 0.000 |

All LOOCV shifts are &lt; 0.02. Abstract range **UK news LOOCV 0.81–0.90** still holds.

## External validation (same protocol: 20k cells, seed 11)

Winter tag: `outputs_uttarakhand/validation/winter_ndvi/`
Premonsoon tag: `outputs_uttarakhand/validation/premonsoon_ndvi/`
ISRO-trained rows were rerun on 25 Dec 2026 after the slope-class fix (`slope_fix_summary.md`).
Full delta table: `results/uttarakhand/validation/ndvi_season_auc_delta.csv`

### News-trained maps on all ISRO landslides (n = 6,825)

| Map | Winter | Premonsoon | Δ | Flag |
|---|---:|---:|---:|---|
| FR, GLC ≤ 5 km | 0.478 | 0.503 | **+0.025** | **>0.02**; leaves abstract band 0.45–0.48 |
| RF, GLC ≤ 5 km | 0.460 | 0.487 | **+0.027** | **>0.02** |
| LR, GLC ≤ 5 km | 0.450 | 0.445 | −0.005 | |
| XGB, GLC ≤ 5 km | 0.447 | 0.459 | +0.012 | |
| No fit: slope | 0.599 | 0.599 | 0 | |
| No fit: roads | 0.519 | 0.519 | 0 | |

News-trained maps remain at or below chance on mapped ISRO landslides and still lose to slope. The FR/RF bump does **not** change that conclusion, but the FR point estimate no longer sits inside the submitted abstract’s 0.45–0.48 wording.

### Other inventories (selected)

| Set | Map | Winter | Premonsoon | Δ | Flag |
|---|---|---:|---:|---:|---|
| GSI field | FR, GLC ≤ 5 km | 0.740 | 0.731 | −0.009 | |
| GSI field | roads (no fit) | 0.886 | 0.886 | 0 | |
| GSI field | FR, ISRO-trained | 0.699 | 0.733 | **+0.034** | **>0.02** |
| Chamoli 1999 | FR, GLC ≤ 5 km | 0.705 | 0.664 | **−0.041** | **>0.02** |
| Chamoli 1999 | FR, ISRO-trained | 0.514 | 0.572 | **+0.058** | **>0.02** |
| Chamoli 1999 | slope (no fit) | 0.863 | 0.863 | 0 | still beats every ISRO-trained ML map |

### ISRO-trained time holdout (retrained after NDVI swap)

| Test | Model | Premonsoon AUC | Abstract claim |
|---|---|---:|---|
| 2023 → 2014+2017 | RF | 0.849 | 0.84 (pre-fix) — now 0.85 |
| 2023 → 2014+2017 | XGB | 0.852 | 0.84 (pre-fix) — now 0.85 |
| 2014+2017 → 2023 | RF | 0.916 | (not in abstract) |
| Chamoli / Nepal | slope alone | 0.86 / 0.68 | still beats ISRO-trained FR |

## Cause of the larger external shifts

Only NDVI (factor 17) changed; terrain, roads, geology and inventories did not.
FR and ML were fully refit, so class weights and decision surfaces move slightly.
No-fit slope/roads AUCs are unchanged (they do not use NDVI), which confirms the
scoring protocol and background sample are stable.

Likely drivers of the FR/RF bump on ISRO and the Chamoli FR drop: denser clear
NDVI in the Siwalik foothills (where ISRO 2023 clusters) and different gap-fill
in the high Chamoli terrain. Not investigated further here.

## Decision needed (do not silently edit the abstract)

1. Keep abstract **“News on 6825 ISRO: 0.45–0.48”** as the winter baseline, and cite premonsoon separately (0.50 FR / 0.49 RF), **or**
2. Widen the claim to ≈0.45–0.50 and note the season.

Recommend (1) until the region-holdout and validation report are in.

## Files

- Premonsoon composite: `%USERPROFILE%\lsi_data\uttarakhand\work\ndvi_median_90m_premonsoon.tif`
- Winter backup: `...\work\ndvi_winter_backup\`
- Validation CSVs: `results/uttarakhand/validation/{winter,premonsoon}_ndvi/`
- Rerun log: `outputs_uttarakhand/rerun_premonsoon.log`
