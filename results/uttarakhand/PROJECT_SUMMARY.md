# Uttarakhand landslide susceptibility: what this project has done

Status as of 10 Dec 2026, on branch `feature/uttarakhand`. AUC 0.5 means no skill and 1.0 means perfect ranking.

The project has three parts:
1. It reproduced the Aizawl (Mizoram) 17-factor method across the whole of Uttarakhand.
2. It compared the two study areas.
3. It tested every map against landslide inventories published by other groups.

The main finding came from that third part. Maps trained on the news-based landslide catalogue score well on paper but fail on mapped landslides. So the project went on to train maps on mapped inventories (Nepal scars, then the ISRO NRSC inventory).

---

## 1. Replicating the Aizawl method for the whole state

| | |
|---|---|
| Area | 53,418 km², 13 districts, 30 m grid, EPSG:32644 |
| Factors | The same 17 factors as Aizawl, all built from open data (table below) |
| Inventory | NASA Global Landslide Catalog: 205 records in the state, 187 after removing duplicates within 250 m. The main run uses the 79 located to within 5 km. |
| Models | Frequency Ratio (LSI = ΣFRn, 5 Jenks zones). RF, LR and XGBoost through the unchanged `lsi_pipeline/`, scored with 1 km buffered LOOCV. |
| Code | `uttarakhand/` package; one rerun script, `uttarakhand/run_all.sh` |

**Data sources for the 17 factors.** All are open:

| # | Factor | Source |
|---|---|---|
| 1 | Rainfall | CHIRPS 1991–2020 |
| 2 | Earthquake | USGS catalogue, M ≥ 4 |
| 3–7, 12–14 | Terrain | Copernicus GLO-30 DEM, processed with GDAL and GRASS (geomorphons, r.watershed) |
| 8 | Geology | GLiM. Personal research use only, so the derived rasters are not committed. |
| 9 | Soil | SoilGrids |
| 10 | Gravity | GGMplus, simple Bouguer |
| 11 | Faults | GEM Global Active Faults |
| 15 | Roads | OpenStreetMap |
| 16 | Land cover | ESA WorldCover 2021 |
| 17 | NDVI | Sentinel-2 L2A via the Planetary Computer |

**Data problems found and fixed:**
- **Sentinel-2 links expired.** The download links are signed for about an hour, so the builder now re-signs each file when it reads it. Before this fix, 51% of the state had no NDVI.
- **Thin edge strips filled one tile's quota.** For tile 44RLU, slivers at the edge of the satellite's path counted as full scenes, leaving an area of about 8,000 km² with no data. `ndvi_patch.py` adds full scenes for that tile and its neighbour, 44RMU.
- **The winter NDVI composite had gaps.** Snow and shadow left 27% of the grid with no clear pixel, which had to be filled. A March–May composite is being built to replace it (see §6).
- **Two catalogue points were in Uttar Pradesh.** They were tagged Uttarakhand but lie outside the state boundary, so they were dropped.
- **Class breaks:** wherever Aizawl's breaks would merge into one class across Uttarakhand, they were widened.

**Results on the news points.** The FR success and prediction AUCs use the same 70/30 split as Aizawl. ML scores are 1 km buffered LOOCV.

| Model | GLC ≤ 5 km (79 points) | GLC, all 187 points |
|---|---|---|
| FR success / prediction | 0.915 / 0.823 | 0.853 / 0.812 |
| RF (LOOCV) | 0.896 | 0.848 |
| LR (LOOCV) | 0.899 | 0.854 |
| XGB (LOOCV) | 0.869 | 0.809 |
| FR, physical factors only (no roads or land cover) | 0.878 / 0.725 | |

The FR Very high zone covers 11.3% of the state and holds 65.8% of the points.

**Deliverables:**
- 30 presentation maps, each with a north arrow, scale bar and graticule, in `outputs_uttarakhand/figures/`.
- QGIS project `Uttarakhand_LSI.qgz`: the factor class layers, every susceptibility map, the inventories and a print layout.
- A second QGIS project, `Uttarakhand_LSI_ISRO.qgz`, that opens on the ISRO-trained map.
- A supervisor dashboard: https://claude.ai/artifact/Siusb5wJfYzydGVuihhdKc

## 2. Aizawl vs Uttarakhand (`compare/comparison.md`)

| | Aizawl | Uttarakhand |
|---|---|---|
| FR success / prediction | 0.938 / 0.792 | 0.915 / 0.823 |
| RF / LR / XGB, buffered LOOCV | 0.834 / 0.771 / 0.734 | 0.896 / 0.899 / 0.869 |
| Very high zone: area / landslide points | 8.0% / 72.7% | 11.3% / 65.8% |

- **FR scores are about the same in both areas.** ML does better in Uttarakhand, which has 3.6 times more points.
- **The Sikkim class bins used for Aizawl don't fit its terrain.** In 7 of its 17 factors, a single class covers at least 90% of the district.
- **Factor rankings disagree between the two areas.** The Spearman correlation between their single-factor AUCs is only 0.13.
- **Both inventories are biased by where landslides get reported.** Two rules with nothing fitted:

  | Rule | Area | Share of area | Share of landslide points | AUC |
  |---|---|---|---|---|
  | Built-up land | Aizawl | 1.6% | 68% | **0.83** |
  | Within 250 m of a road | Uttarakhand | 25% | 84% | **0.79** |

  Both rules compete with the trained models. Every AUC in this project should be read against them.

## 3. Checking the maps against other studies' inventories

I searched for published landslide inventories covering Uttarakhand. These six had data I could get:

| Inventory | Landslides in the state | Type | Access |
|---|---|---|---|
| ISRO NRSC 2014 | 1,599 | Satellite-mapped polygons | Bhuvan. Free to view, not for redistribution, so the raw files stay outside git. |
| ISRO NRSC 2017 | 455 | Satellite-mapped | Bhuvan |
| ISRO NRSC 2023 | 4,771 | Satellite-mapped, with the cause recorded | Bhuvan |
| Chamoli 1999 earthquake (IIT Roorkee) | 73 | Mapped polygons | Zenodo 15647406, CC BY 4.0 |
| Himalayan rainfall-triggered set (2026) | 99 | Points | Zenodo 20084989, CC BY 4.0 |
| **GSI field-validated inventory** (Bhusanket, NLFC) | 5,420 (of 5,523 rows) | Points checked in the field by GSI | Public "Download Excel" on bhusanket.gsi.gov.in; kept outside git |

Not usable:
- The BGS/Aberdeen Bhagirathi inventory (2011–2025) is embargoed until 2028.
- GSI's national susceptibility map (NLSM) can only be viewed on Bhusanket; its data service needs a sign-in token, and the Bhukosh download portal does not load from this laptop. `uttarakhand/validate_gsi.py` will compare it with our maps if the 1:50,000 file is obtained.
- The Martha et al. 2015 inventory (6,013 landslides from 2013) and the Springer 2024 inventory (7,182) were never released as data.
- UGLC on Zenodo contains code only, no landslide data.

**How each map was scored:** the landslides of each inventory were ranked against 20,000 random cells in the state (seed 11). A stricter version also ranks them against cells 250 m to 5 km from those landslides.

**What the check found:**

| Map | All ISRO landslides (6,825) | Chamoli 1999 |
|---|---|---|
| FR, GLC ≤ 5 km | **0.48** | 0.71 |
| RF / LR / XGB, GLC ≤ 5 km | 0.46 / 0.45 / 0.45 | 0.86 / 0.85 / 0.82 |
| FR, trained on Nepal scars | 0.53 | 0.93 |
| XGB, trained on Nepal scars | **0.64** | 0.90 |
| No fit: slope | 0.60 | 0.86 |
| No fit: nearness to roads | 0.52 | 0.68 |

- **The news points mark real landslide areas.** 27% of them are within 1 km of an ISRO-mapped landslide, compared with 10% of random points. The median distance is 2.1 km, against 4.2 km for random points.
- **But maps trained on them don't predict mapped landslides.** On the ISRO landslides they score at or below chance, and lower than slope alone. Their Very high zone holds only 7% of the ISRO landslides.
- **Road-cut landslides behave like the news points.** ISRO tags 226 of its 2023 landslides "Anthropogenic". On those, nearness to roads alone scores 0.86, and the news-trained FR map scores 0.76. On the 4,544 rainfall-triggered landslides, every news-trained map scores about 0.44.
- **GSI's field-validated landslides are road landslides too.** 84% lie within 250 m of a road, against 26% of random points and 13% of ISRO's 2023 landslides. 99% of the GSI records name the highway they are on. On GSI's points:

  | Map | AUC vs random state cells | Very high / High + Very high |
  |---|---|---|
  | No fit: nearness to roads | **0.89** | |
  | RF / LR / XGB, GLC ≤ 5 km | 0.83 / 0.83 / 0.82 | |
  | XGB, ISRO-trained | 0.78 | |
  | FR, Nepal-scar-trained | 0.77 | 47% / 85% |
  | FR, GLC ≤ 5 km | 0.74 | 33% / 71% |
  | FR, ISRO-trained | 0.70 | |
  | No fit: slope | 0.68 | |

  The news-trained maps look good on GSI's points for the same reason they look good in cross-validation: both inventories follow the roads. Nearness to roads alone beats every map.
- **The three Indian inventories record different things.** GSI's field checks follow the highway network, ISRO's 2023 satellite mapping follows the Siwalik foothills, and the GLC news reports follow both roads and towns. No single inventory is an unbiased sample of where slopes fail, so each map must be read against the no-fit rules on the same inventory.
- **Conclusion:** the news catalogue mostly records landslides that block roads. The high cross-validation AUCs in §1 mainly measure how well the models find roads.

Figures:
- `UK_V02_isro_on_fr_glc.png`: ISRO landslides on the news-trained FR map.
- `UK_V03_isro_on_fr_scar.png`: ISRO landslides on the Nepal-trained FR map.
- `UK_V04_external_auc.png`: every map scored on every inventory.

## 4. Maps trained on mapped landslides

**4a. Trained on Far-West Nepal scars** (12,356 scars mapped just across the Kali river):
- Inside Nepal, 5 km block cross-validation gives FR 0.69, RF 0.72, LR 0.71 and XGB 0.73.
- Applied to Uttarakhand, XGB is the best map on the ISRO landslides that wasn't trained on them (0.64).

**4b. Trained on the ISRO inventory** (`uttarakhand/isro_trained.py`, 6,825 landslides):

*Winter-NDVI stack. Rerun on 25 Dec 2026 after fixing a bug that had set every slope FR to 0 in the ISRO-trained models; old and new values are in `slope_fix_summary.md`.*

Three ways of testing on landslides the model didn't train on:
- **By time:** train on one period's landslides and test on another's. Test landslides within 250 m of a training landslide are dropped, because they are the same slope mapped again.
- **By space:** cross-validation on 10 km blocks.
- **On other inventories:** Chamoli 1999, the Himalayan rainfall set, the GLC news points, and the Nepal scars (scored against cells in Nepal's mapping area).

| Test | FR | RF | XGB | Slope only | Roads only |
|---|---|---|---|---|---|
| Train 2014+2017, test 2023 | 0.88 | 0.91 | 0.91 | 0.56 | 0.49 |
| Train 2023, test 2014+2017 | 0.72 | **0.85** | **0.85** | 0.66 | 0.61 |
| 10 km block CV | 0.88 | 0.94 | 0.94 | 0.59 | 0.52 |
| Chamoli 1999 | 0.51 | 0.82 | 0.80 | **0.86** | 0.68 |
| Far-West Nepal scars | 0.50 | 0.63 | 0.65 | **0.68** | 0.55 |
| GLC news points | 0.49 | 0.72 | 0.69 | 0.47 | **0.85** |

- **On ISRO's own landslides, these are the strongest maps in the project.** Trained on 2023 and tested on 2014+2017, RF and XGB score 0.85. This is the most honest of these numbers. The spatial CV figure is probably inflated, because the 2023 landslides are clustered.
- **They do worse on the other inventories.** On the Chamoli and Nepal landslides, slope alone beats every ISRO-trained map, and the FR map is at chance.
- **Fault distance dominated the 17-factor model.** It accounts for 29% of XGB's feature importance. Land within 2 km of a fault has an FR of 8.0.

**Retrained without fault distance (16 factors, `--drop faults_dist`):**

| Test | FR | RF | XGB |
|---|---|---|---|
| Train 2014+2017, test 2023 | 0.84 | 0.90 | 0.90 |
| Train 2023, test 2014+2017 | 0.72 | 0.84 | 0.84 |
| 10 km block CV | 0.87 | 0.93 | 0.93 |
| Chamoli 1999 | 0.53 | 0.80 | 0.79 |
| Far-West Nepal scars | 0.50 | 0.63 | 0.64 |

- **Dropping fault distance changes almost nothing.** Gravity takes its place as the top factor (26% of XGB importance), followed by TRI and altitude. The strongest FR classes are altitude below 1,000 m (FR 2.8) and GLiM geology class 2 (3.2).
- **So the model is not learning the faults themselves.** Faults, gravity, low altitude and geology class 2 all point to the same place: the Siwalik foothills along the frontal thrust. 83% of the ISRO 2023 landslides lie below 1,000 m, against 38% of the 2014 landslides and 63% of the 2017 ones.
- **The ISRO maps rank the 2023 foothill belt highest.** That is real, mapped landslide activity. But it is one region and one event year, so the maps are not yet a general susceptibility map for the state.
- **A fair next test** would hold out whole regions, or train on 2014+2017 only, which are spread across the state.

The maps are in `outputs_uttarakhand/isro_trained/` and `outputs_uttarakhand/isro_trained_no_faults_dist/`. In QGIS, open the group "Susceptibility, ISRO-trained".

## 5. What this means

1. **The news-trained maps reproduce the Aizawl method faithfully.** Their AUCs match or beat Aizawl's. But checked against mapped landslides, they show mainly where landslides reach the news, along roads and in towns. Aizawl has the same weakness: its built-up rule alone scores 0.83.
2. **Training on mapped inventories helps, with limits.** Trained on ISRO, the models predict other years of ISRO landslides well. They do less well on the Chamoli earthquake landslides and the Nepal scars.
3. **Slope alone is a hard baseline to beat** on landslides the models never saw. Any map that scores below it adds nothing beyond slope.

## 6. Status and open work (13 Dec 2026)

### Already committed on `feature/uttarakhand`

| Commit | What |
|---|---|
| `0430e82` | Uttarakhand LSI replication and Aizawl comparison |
| `6272b12` | External validation (`validate_external.py`, `validate_gsi.py`) and ISRO-trained maps (`isro_trained.py`) |
| `3a298e7` | GSI / ISRO / Aizawl-comparison layers in the QGIS projects |
| `ba3c3d0` | Premonsoon NDVI option (`ndvi_season.py`), dashboard GSI section, this summary |

§1–§5 above still describe the **winter NDVI** baseline (news-trained LOOCV RF/LR/XGB ≈ 0.90 / 0.90 / 0.87; news maps on all ISRO ≈ 0.45–0.48; ISRO-trained RF/XGB train-2023→test-2014+2017 = 0.85, or 0.84 before the slope fix). Premonsoon numbers belong in `ndvi_premonsoon.md` once the swap is verified.

### Premonsoon NDVI (A2) — see `ndvi_premonsoon.md`

- Composite built (gap **15.2%** vs winter 27%); pipeline + `validate_external --tag premonsoon_ndvi` rerun.
- LOOCV shifts all &lt; 0.02 (news RF/LR/XGB still in 0.81–0.90).
- **Stop flags (>0.02, abstract not updated):** news FR on all ISRO 0.478→0.503; news RF 0.460→0.487; Chamoli FR GLC 0.705→0.664; GSI FR ISRO-trained 0.699→0.733; Chamoli FR ISRO-trained 0.514→0.572 (ISRO-trained values rerun after the slope fix). Keep winter figures in §1–§5 until a human chooses.

### Conference Part A artefacts

- `isro_region_holdout.md` — train 2014+2017→2023 + leave-one-region-out (foothills/Garhwal/Kumaon) with bootstrap CIs.
- `validation_report.md` — supervisor write-up of §3–§4 + A2/A3.
- `results/conference_2027/` — 300 dpi talk figures + captions (also on `feature/conf-validation`).
- Dashboard data regenerated under `results/uttarakhand/dashboard/` (ISRO mapped column, baselines, GSI, ISRO-trained, progress through region holdout). Hosted Claude artifact needs a manual republish.

## Files

| What | Where |
|---|---|
| Code | `uttarakhand/*.py` |
| Curated results | `results/uttarakhand/` |
| Full outputs: rasters, maps, QGIS, validation | `outputs_uttarakhand/` (gitignored) |
| External inventories (raw, not in git) | `%USERPROFILE%\lsi_data\uttarakhand\ext_inventories\` |
