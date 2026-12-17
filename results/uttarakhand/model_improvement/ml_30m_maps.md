# ML maps at 30 m vs 240 m (ISRO-trained, 21 factors)

Run: `python -m uttarakhand.isro_trained --add aspect plan_curv profile_curv local_relief --ml-res 30`.
The models are the same; only the map grid changes. Zones are equal-area quintiles in both.
The 30 m maps cover 59.4 M state cells and take about 8 minutes for all three models.
The AUC tests are unchanged (back in time: RF 0.861, XGB 0.865).

## Independent landslides (not used in training): % in High + Very high (Very high in brackets)

| Set | RF 240 m | RF 30 m | XGB 240 m | XGB 30 m | LR 240 m | LR 30 m |
|---|---|---|---|---|---|---|
| Chamoli 1999 (73) | 91.8 (57.5) | 95.9 (75.3) | 91.8 (61.6) | 94.5 (74.0) | 69.9 (46.6) | 84.9 (52.1) |
| Himalaya rain (97) | 71.1 (37.1) | 72.2 (41.2) | 69.1 (38.1) | 69.1 (44.3) | 52.6 (29.9) | 58.8 (29.9) |
| GLC news, 5 km (79) | 74.4 (23.1) | 78.5 (30.4) | 70.5 (28.2) | 68.4 (35.4) | 51.3 (26.9) | 57.0 (22.8) |

## ISRO polygons (training landslides, so in-sample): 240 m vs 30 m

| Model | Set | Cells per polygon | Polygon area in H + VH | Polygons mostly in H + VH |
|---|---|---|---|---|
| RF | 2014 + 2017 | 1.5 → 6.2 | 94.0 → 95.8 | 93.4 → 98.7 |
| RF | 2023 | 1.5 → 6.8 | 98.3 → 94.2 | 98.6 → 99.6 |
| XGB | 2014 + 2017 | 1.5 → 6.2 | 94.3 → 94.9 | 93.5 → 97.1 |
| XGB | 2023 | 1.5 → 6.8 | 97.9 → 95.3 | 98.1 → 99.5 |
| LR | 2014 + 2017 | 1.5 → 6.2 | 88.7 → 88.8 | 88.0 → 92.5 |
| LR | 2023 | 1.5 → 6.8 | 95.0 → 84.0 | 95.2 → 97.4 |

At 240 m a landslide is one or two map cells, so the check is close to a point test. At 30 m
each polygon spans about 6 cells, including the runout and deposit, which can fall in lower
zones; that is why the area share can drop while the share of polygons mostly in High + Very
high rises. The ISRO numbers are in-sample; the independent sets above are the fair comparison.
