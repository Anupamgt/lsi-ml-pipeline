# Aizawl vs Uttarakhand: same LSI method, two areas

Made by `python -m uttarakhand.compare_aizawl`, using only saved result files:
- **Aizawl:** `data/fr_class_table_17factor.csv`, `data/fr_results_17factor.json`, `results/aizawl_17fr/` and `outputs_vlm/clean_benchmark/`.
- **Uttarakhand:** `results/uttarakhand/` (main run on the 79 points located to within 5 km).

AUC 0.5 means no skill.

## 1. The two studies

| | Aizawl | Uttarakhand |
|---|---|---|
| Area | 3,445 km² | 53,418 km² (15.5× larger) |
| Landslide points | 22 (15 train / 7 test) | 79 (58 / 21) |
| Points located to ≤ 1 km | 6 | 29 |
| Points per 1,000 km² | 6.4 | 1.5 |
| Class scheme | Sonker (Sikkim) bins reused | State quintiles or fixed bins |
| External check | none | 12,356 mapped landslides in Far-West Nepal |

Both use the same NASA Global Landslide Catalog (news-based points), the same 17 factors, FR with Jenks zones, and RF/LR/XGB with 1 km buffered LOOCV.

## 2. Headline scores (`compare_metrics.csv`)

| Metric | Aizawl | Uttarakhand | Difference |
|---|---|---|---|
| FR success (training points) | 0.938 | 0.915 | −0.02 |
| FR prediction (held-out 30%) | 0.792 | 0.823 | +0.03 |
| RF buffered LOOCV | 0.834 | 0.896 | +0.06 |
| LR buffered LOOCV | 0.771 | 0.899 | +0.13 |
| XGB buffered LOOCV | 0.734 | 0.869 | +0.14 |

**FR is about equal in the two areas.** **The ML models do clearly better in Uttarakhand**: they get 3.6× more points, and none of the 17 factors is nearly constant (see §3).

These scores are not proof of better susceptibility mapping. With Aizawl's 22 points, one point changes a LOOCV AUC by up to about 0.05. Both areas also share the reporting bias described in §5.

## 3. Factors (`compare_factor_auc.csv`, figure C02)

For each factor alone, we ranked classes by FR and scored landslide points against the area. Classes were ranked by FR fitted on the training points, so these AUCs are in-sample and a little optimistic, but they are computed the same way for both areas.

- **Seven of Aizawl's 17 factors barely vary across the district.** In each of them, one class covers ≥ 90% of the area: earthquake, altitude, TRI, geology, roads, LULC and NDVI. The Sikkim class bins don't fit Mizoram's value range. Geology, TRI and roads are a single class over 100% of the area, so they add nothing. LULC and NDVI still score high, but only through a tiny class holding many points (built-up land; NDVI 0.02–0.42).
- **No Uttarakhand factor has that problem.** Its classes were set for the state.
- **Factor rankings barely agree between the areas** (Spearman 0.13).
  - **Aizawl's strongest factors** are LULC (0.85), NDVI (0.77), rainfall (0.75) and gravity (0.74).
  - **Uttarakhand's strongest factors** are distance to roads (0.82), NDVI (0.75), LULC (0.73) and distance to drainage (0.66).
- **The slope pattern reverses** (figure C03).
  - In Aizawl, FR peaks in the 25–35° class.
  - In Uttarakhand, FR is above 1 only below 25°, and falls on steeper ground.

  Points on gentle slopes match landslides reported along valley roads, not where slopes fail. Aizawl's slope classes carry Sonker labels but were stretched to the local value range, so the classes are not the same degrees.

## 4. Zones (`compare_zones.csv`, figures C01 and C04)

| Zone | Aizawl area / points | Uttarakhand area / points |
|---|---|---|
| Very high | 8.0% / 72.7% | 11.3% / 65.8% |
| High | 23.6% / 18.2% | 24.1% / 25.3% |
| Moderate | 34.1% / 4.5% | 29.1% / 8.9% |
| Low | 27.1% / 4.5% | 24.4% / 0% |
| Very low | 7.2% / 0% | 11.1% / 0% |

The capture curves have almost the same shape. Per unit area, Aizawl's Very high zone holds a little more of the points (9.1× density vs 5.8×).

- **Aizawl's map:** the Very high zone is a block around Aizawl town (west-centre) plus north–south stripes. The stripes come from the original run's layers and appear in its own output; this comparison did not add them.
- **Uttarakhand's map:** the Very high zone follows the middle-Himalayan river valleys of Garhwal and Kumaon. Most of the high Himalaya is Very low, because it has snow, no roads and no points.

## 5. The reporting bias, in each area (`compare_builtup.csv`)

| | Aizawl | Uttarakhand |
|---|---|---|
| Points on built-up land | 68% (on 1.6% of the area) | 19% (on 1.0%) |
| "Built-up" rule AUC (no fitting) | **0.83** | 0.59 |
| Points ≤ 250 m from a road | n/a (one road class covers 100%) | 84% (on 25% of the area) |
| "Near a road" rule AUC (no fitting) | 0.50 | **0.79** |

- **Each area's reporting bias shows up in a different factor.**
  - **Aizawl:** news-reported landslides sit in the town. A one-line "is it built-up?" rule scores 0.83, the same as the RF (0.834). This matches the clean benchmark: with negatives matched on land cover, Aizawl RF falls to 0.52 ± 0.05.
  - **Uttarakhand:** news reports follow the roads. A one-line "within 250 m of a road?" rule scores 0.79.
- **The external checks agree.**
  - In Uttarakhand, the Very high zone holds 65.8% of the news points but only 9.4% of the mapped landslides in Far-West Nepal. FR trained on those points scores 0.48 on the Nepal landslides.
  - FR trained on the Nepal landslides scores 0.65 on the Uttarakhand points.
- **Neither area's headline AUC measures physical susceptibility.** Both mostly measure where landslides get reported.

## 6. What carries over, and what to change

1. **Keep:** the pipeline transfers unchanged.
   - Same 17 factors, FR, Jenks zones, and buffered LOOCV.
   - Its scores and zone patterns are of similar size in both areas.
2. **Fix in Aizawl:** set class breaks from the area itself (quintiles or local fixed bins). Seven factors are now close to constant.
3. **Report both areas with a bias control.**
   - The built-up rule (Aizawl) or the road rule (Uttarakhand) as a no-fit baseline.
   - Aizawl's LULC-matched negatives, or an external mapped inventory (Nepal for Uttarakhand).
4. **The inventory is the bottleneck in both areas.** A polygon inventory would make both maps more meaningful than any change of model:
   - GSI Bhukosh (needs a login);
   - for Uttarakhand, published post-2013 Kedarnath inventories.

## Files

- `compare_overview.csv`, `compare_metrics.csv`, `compare_factor_auc.csv`, `compare_zones.csv`, `compare_builtup.csv`, `summary.json`
- `UK_C01_zones_side_by_side.png`: both zone maps, each with a north arrow and a scale bar
- `UK_C02_factor_auc.png`: single-factor AUC per factor in each area
- `UK_C03_fr_profiles.png`: FR by class for slope, land cover, roads, drainage, NDVI and rainfall
- `UK_C04_zone_capture.png`: cumulative share of points against share of area
