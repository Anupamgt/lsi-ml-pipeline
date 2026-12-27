# Uttarakhand LSI — external validation report

For the supervisor. Drawn from `PROJECT_SUMMARY.md` §3–§4, plus the premonsoon
NDVI check (`ndvi_premonsoon.md`) and the ISRO region holdout
(`isro_region_holdout.md`). **Headline numbers below are the winter-NDVI
baseline** used in the Viksit Bharat 2027 abstract, unless a row is marked
premonsoon.

AUC 0.5 = no skill; 1.0 = perfect ranking. Every trained-map AUC is shown next
to no-fit baselines (slope, nearness to roads, built-up where available).

---

## 1. Inventories and licences

| Inventory | n in state | Type | Access / licence | Used for |
|---|---:|---|---|---|
| NASA GLC (≤ 5 km / all) | 79 / 187 | News points | Public domain | Training (primary / sensitivity) |
| ISRO NRSC 2014 | 1,599 | Satellite polygons → centroids | Bhuvan; free to view, **not redistributed** | External test; ISRO training |
| ISRO NRSC 2017 | 455 | Satellite-mapped | Bhuvan | External test; ISRO training |
| ISRO NRSC 2023 | 4,771 | Satellite-mapped + trigger | Bhuvan | External test; ISRO training |
| Chamoli 1999 (IIT Roorkee) | 73 | Earthquake polygons | Zenodo 15647406, CC BY 4.0 | Independent test |
| Himalayan rainfall set 2026 | 99 | Points | Zenodo 20084989, CC BY 4.0 | Independent test |
| GSI Bhusanket field inventory | 5,420 | Field-validated points | Public Excel; **not redistributed** | Independent test |
| Far-West Nepal scars | 12,356 | Google Earth scars | Zenodo 4290100, CC BY 4.0 | Scar-trained variant + transfer |

Raw ISRO/GSI files stay under `%USERPROFILE%\lsi_data\uttarakhand\ext_inventories\`
(gitignored). Summaries only are committed under `results/uttarakhand/`.

Not usable: BGS/Aberdeen Bhagirathi (embargoed 2028); GSI NLSM map service
(token); Martha 2015 / Springer 2024 (never released as data); UGLC (code only).

---

## 2. Scoring protocol

| Setting | Value |
|---|---|
| Background | 20,000 random cells inside the state mask |
| Random seed | **11** |
| Local ring | cells **250 m – 5 km** from the inventory’s landslides (same n) |
| Metric | Mann–Whitney AUC of map score at landslides vs background |
| Train/test dedup (ISRO time/region) | drop test points within **250 m** of a training landslide |
| ML negatives (ISRO-trained) | state cells ≥ 500 m from training landslides, 1:1 |

Code: `uttarakhand/validate_external.py`, `uttarakhand/isro_trained.py`,
`uttarakhand/isro_region_holdout.py`.

---

## 3. News-trained maps vs mapped inventories (winter)

| Map | All ISRO (6,825) | Chamoli 1999 | GSI field | Roads baseline (same set) |
|---|---:|---:|---:|---:|
| FR, GLC ≤ 5 km | **0.48** | 0.71 | 0.74 | ISRO 0.52 / GSI **0.89** |
| RF / LR / XGB, GLC ≤ 5 km | 0.46 / 0.45 / 0.45 | 0.86 / 0.85 / 0.82 | 0.83 / 0.83 / 0.82 | |
| FR, Nepal-scar-trained | 0.53 | 0.93 | 0.77 | |
| XGB, Nepal-scar-trained | **0.64** | 0.90 | 0.75 | |
| No fit: slope | 0.60 | **0.86** | 0.68 | |
| No fit: nearness to roads | 0.52 | 0.68 | **0.89** | |

Findings:

1. News points mark real landslide areas (27% within 1 km of an ISRO landslide vs
   10% of random cells) but maps trained on them do **not** predict mapped
   landslides (≤ chance on ISRO; slope alone wins).
2. Road-cut / Anthropogenic ISRO 2023 landslides (n = 226): roads alone 0.86;
   news FR 0.76. Rainfall-triggered (n = 4,544): news FR ≈ 0.44.
3. GSI field points are road landslides (84% within 250 m of a road). Roads alone
   beat every map on GSI.
4. Cross-validation AUCs in §1 of the project summary (~0.81–0.90) mainly measure
   how well models find roads and towns.

Figures: `UK_V02_isro_on_fr_glc`, `UK_V03_isro_on_fr_scar`, `UK_V04_external_auc`
(also under `outputs_uttarakhand/figures/`).

---

## 4. Maps trained on mapped landslides (winter baseline)

### 4a. Far-West Nepal scars → Uttarakhand

Within-Nepal 5 km block CV: FR 0.69, RF 0.72, LR 0.71, XGB 0.73.
Best non-ISRO-trained map on Uttarakhand ISRO landslides: XGB **0.64**.

### 4b. ISRO-trained (`isro_trained.py`, n = 6,825)

| Test | FR | RF | XGB | Slope | Roads |
|---|---:|---:|---:|---:|---:|
| Train 2014+2017 → test 2023 | 0.88 | 0.91 | 0.91 | 0.56 | 0.49 |
| Train 2023 → test 2014+2017 | 0.72 | **0.85** | **0.85** | 0.66 | 0.61 |
| 10 km block CV | 0.88 | 0.94 | 0.94 | 0.59 | 0.52 |
| Chamoli 1999 | 0.51 | 0.82 | 0.80 | **0.86** | 0.68 |
| Far-West Nepal scars | 0.50 | 0.63 | 0.65 | **0.68** | 0.55 |
| GLC news points | 0.49 | 0.72 | 0.69 | 0.47 | **0.85** |

- Rerun on 25 Dec 2026 after the slope-class fix (`slope_fix_summary.md`).
- Honest cross-period number: RF/XGB **0.85** (train 2023 → test 2014+2017;
  the abstract's 0.84 is the pre-fix value). Spatial CV is likely inflated by 2023 clustering in the
  Siwalik foothills.
- On Chamoli and Nepal, **slope alone beats every ISRO-trained map**.
- Dropping fault distance barely changes the table; the model is picking the
  foothill belt (altitude &lt; 1,000 m, geology class 2, gravity), not the faults
  themselves.

Region leave-one-out (foothills / Garhwal / Kumaon) with bootstrap CIs — summary:

| Hold-out | RF AUC [95% CI] | XGB | Slope |
|---|---:|---:|---:|
| foothills | 0.938 [0.934–0.943] | 0.943 | 0.834 |
| garhwal | 0.926 [0.922–0.930] | 0.920 | 0.510 |
| kumaon | 0.829 [0.816–0.847] | 0.836 | 0.642 |
| mean of 3 | **0.898** | **0.900** | 0.662 |

Train 2014+2017 → test 2023: RF **0.916** [0.912–0.920]. Detail:
`isro_region_holdout.md`.

---

## 5. Premonsoon NDVI sensitivity (A2)

Gap 27% → 15%. LOOCV unchanged within 0.01. External AUCs that moved by **>0.02**
(do not edit the abstract without a yes):

| Claim / row | Winter | Premonsoon | Δ |
|---|---:|---:|---:|
| News FR on all ISRO | 0.478 | 0.503 | +0.025 |
| News RF on all ISRO | 0.460 | 0.487 | +0.027 |
| Chamoli FR, GLC ≤ 5 km | 0.705 | 0.664 | −0.041 |
| GSI FR, ISRO-trained | 0.699 | 0.733 | +0.034 |
| Chamoli FR, ISRO-trained | 0.514 | 0.572 | +0.058 |

Detail: `ndvi_premonsoon.md`. Conclusion of §3 is unchanged: news maps fail on
mapped ISRO landslides relative to slope.

---

## 6. Limitations (UK_V02–V04 context)

1. **No unbiased inventory.** GSI follows highways; ISRO 2023 follows the Siwalik
   foothills; GLC follows roads and towns. Each map must be read against no-fit
   rules on the **same** inventory.
2. **Reporting bias in training.** Built-up alone scores 0.83 in Aizawl; roads
   alone 0.79 in Uttarakhand on the news points.
3. **ISRO maps are not yet a general state susceptibility product.** Strong on
   other ISRO years; weak where slope dominates (Chamoli, Nepal).
4. **GLiM geology** is personal-research use only; derived rasters are not
   redistributed.
5. **GSI NLSM** susceptibility map could not be downloaded (token); only GSI
   points are compared.
6. Premonsoon NDVI improves coverage but moves a few external AUCs; winter
   remains the abstract baseline until decided otherwise.

---

## 7. Files

| What | Path |
|---|---|
| This report | `results/uttarakhand/validation_report.md` |
| Project narrative | `results/uttarakhand/PROJECT_SUMMARY.md` |
| Premonsoon check | `results/uttarakhand/ndvi_premonsoon.md` |
| Region holdout | `results/uttarakhand/isro_region_holdout.md` |
| Winter / premonsoon AUC CSVs | `results/uttarakhand/validation/` |
| ISRO time/block AUC | `results/uttarakhand/isro_trained/isro_auc.csv` |
| Figures UK_V02–V04 | `outputs_uttarakhand/figures/` (gitignored rasters; PNGs may be copied into `results/conference_2027/`) |
