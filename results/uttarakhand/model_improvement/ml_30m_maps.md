# ML maps at 30 m vs 240 m (ISRO-trained, 21 factors)

Run: `python -m uttarakhand.isro_trained --add aspect plan_curv profile_curv local_relief --ml-res 30`.
The models are the same; only the map grid changes. Zones are equal-area quintiles in both.
The 30 m maps cover 59.4 M state cells and take about 8 minutes for all three models.
The AUC tests are unchanged (back in time: RF 0.867, XGB 0.870).

## Independent landslides (not used in training): % in High + Very high (Very high in brackets)

| Set | RF 240 m | RF 30 m | XGB 240 m | XGB 30 m | LR 240 m | LR 30 m |
|---|---|---|---|---|---|---|
| Chamoli 1999 (73) | 91.8 (60.3) | 95.9 (78.1) | 95.9 (60.3) | 93.2 (76.7) | 69.9 (45.2) | 83.6 (52.1) |
| Himalaya rain (97) | 67.0 (39.2) | 73.2 (41.2) | 68.0 (41.2) | 64.9 (41.2) | 54.6 (29.9) | 57.7 (30.9) |
| GLC news, 5 km (79) | 71.8 (23.1) | 75.9 (29.1) | 74.4 (30.8) | 72.2 (32.9) | 50.0 (25.6) | 51.9 (22.8) |

## ISRO polygons (training landslides, so in-sample): 240 m vs 30 m

| Model | Set | Cells per polygon | Polygon area in H + VH | Polygons mostly in H + VH |
|---|---|---|---|---|
| RF | 2014 + 2017 | 1.5 → 6.2 | 94.3 → 95.6 | 93.9 → 98.6 |
| RF | 2023 | 1.5 → 6.8 | 98.1 → 94.3 | 98.3 → 99.6 |
| XGB | 2014 + 2017 | 1.5 → 6.2 | 94.4 → 95.2 | 94.2 → 97.3 |
| XGB | 2023 | 1.5 → 6.8 | 97.9 → 95.3 | 97.9 → 99.4 |
| LR | 2014 + 2017 | 1.5 → 6.2 | 89.1 → 89.1 | 88.4 → 92.4 |
| LR | 2023 | 1.5 → 6.8 | 95.0 → 84.1 | 95.2 → 97.4 |

At 240 m a landslide is one or two map cells, so the check is close to a point test. At 30 m
each polygon spans about 6 cells, including the runout and deposit, which can fall in lower
zones; that is why the area share can drop while the share of polygons mostly in High + Very
high rises. The ISRO numbers are in-sample; the independent sets above are the fair comparison.
