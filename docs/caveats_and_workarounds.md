# Aizawl benchmark caveats and workaround plan

Status: 2026-09-28. Evidence comes from the Phase 0 audit, the clean benchmark
(`feature/clean-benchmark`, 10-seed medium run), and Stage A VLM v0 (Ollama Q4) / v1
(vLLM fp16, Kaggle T4x2).

## 1. Current comparison (AUC on Aizawl points)

| Method | AUC | Notes |
|---|---|---|
| FR/ML legacy (locked) | RF 0.834 / LR 0.771 | FR from 15/22 test landslides; single far-north negative draw |
| FR/ML clean | RF 0.801 ± 0.016 / LR 0.778 ± 0.017 | Fold-wise FR, hull+5 km negatives ×5, 10 seeds |
| **"Is built-up?" one-feature rule, legacy points** | **0.841** | 15/22 landslides vs 0/22 negatives are built-up |
| **"Is built-up?" rule, clean negatives** | **0.828 ± 0.008** | Beats clean RF |
| VLM v0 honest (Ollama Q4, no satellite) | 0.407 [0.25, 0.57] | |
| VLM v1 honest (vLLM fp16, satellite) | 0.526 [0.37, 0.68], p=0.38 | |
| VLM v1 honest, non-built-up points only (7 pos / 22 neg) | 0.597 | Tiny n |
| VLM v1 with LSI overlay, image only | 0.705 [0.57, 0.83] | Reads the FR answer from the overlay (leak) |

## 2. Caveat register

| # | Caveat | Evidence | Effect | Severity |
|---|---|---|---|---|
| C1 | **Reporting bias in labels.** NASA GLC positives are news-reported events, so they sit in towns and on roads | 15/22 positives are built-up (1.6% of area); 0/22 legacy negatives are. A built-up rule reaches AUC 0.83–0.84 | The FR/ML benchmark mostly measures "near a settlement". A physical-susceptibility judge (the VLM) is penalised. The VLM scores built-up landslides lower (63.3) than forest negatives (65.9) | **Critical** |
| C2 | **Location error.** GLC `location_accuracy`: 1 km ×6, 5 km ×10, 10/25/50 km ×2 each | ≤1 km subset: RF 0.99; ≤5 km: 0.87; all: 0.80 | For most points the slide is probably not inside the 1.9 km tile | High |
| C3 | **FR leakage** (fixed in the clean benchmark) | FR table built from 15/22 test points | Small: fold-wise FR gave 0.823 vs 0.834 | Low (fixed) |
| C4 | **Pseudo-absence placement** (fixed) | Legacy negatives up to 56 km north | About +0.03 on legacy RF | Medium (fixed) |
| C5 | **VLM score collapse** | v1 honest: 22/44 scores exactly 50; image-only: 42/44 = 50 | Ties destroy ranking, which pulls AUC to 0.5 | High |
| C6 | **Generic prior.** All of Aizawl is steep and wet | "steep slope" appears in 24–44 of 44 answers | No discrimination between tiles | High |
| C7 | **Post-event imagery** | 5 dated positives have imagery from 2020–24, after the event | Could turn susceptibility into scar detection | Medium (watch) |
| C8 | **Small n** | 44 points → CI width about ±0.15 | A true AUC of 0.60 would look like chance | High |
| C9 | **Zero-shot vs fitted** | RF/LR are fitted to this dataset, including C1 | Not a like-for-like comparison | Medium |
| C10 | **Tile information** | 64×64 px at 30 m; the model is small (7B) | Limited visual evidence | Medium |

## 3. Workaround plan

### W1: Make the benchmark honest about C1 (cheap, do first)
- Add rows to the clean benchmark: **built-up rule**, **RF/LR without LULC** (and without NDVI, which is a land-cover proxy), and **stratified AUC** (within built-up, within non-built-up).
- Add **land-cover-matched negatives**: sample negatives so their LULC distribution matches the positives (e.g. 68% built-up). This removes the settlement shortcut and tests physical susceptibility. Report RF/LR/VLM on both the unmatched and matched designs.
- Owner: Cursor (extend `lsi_vlm/clean_benchmark.py`). ETA: about 1–2 h including the 10-seed run.

### W2: Better labels (C1, C2, C8; highest value, needs data)
- **GSI Bhukosh national landslide inventory** (mapped polygons, Mizoram). The user downloads it from bhukosh.gsi.gov.in. It is not news-driven, has metre-level locations, and many more events.
- Fallback: hand-map scars on Sentinel-2 / Google Earth for the 22 GLC events (snap each to the visible scar within its accuracy radius) plus extra scars.
- Until then, report headline numbers on the ≤5 km subset as well as on all 22.

### W3: A fairer VLM evaluation (C5, C6, C7, C9, C10)
- **Two tracks, stated explicitly in the paper:**
  - *Physical susceptibility*: matched negatives (W1). The VLM is not told the land cover.
  - *Reported-event likelihood*: unmatched negatives, and the prompt gets land cover and distance to settlement/roads. This shows the VLM can use the same shortcut, as a control.
- **Score collapse**: evidence-first probability prompt (running now as Kaggle v4). Next, a **pairwise ranking** prompt (A vs B: which tile is more susceptible?), aggregated with Bradley-Terry. Ranking is more robust than absolute scores for small VLMs.
- **Tile context**: a larger window (e.g. 128 px ≈ 3.8 km) for points with >1 km accuracy, and higher-resolution rendering.
- **Model size**: one free, larger open model (`gemma-4-31b-it:free` via OpenRouter) on the honest ablation, to separate "method" from "7B".
- **Post-event (C7)**: use pre-event imagery for dated events (Sentinel-2 from 2015 on; Landsat before that), or exclude post-event tiles from the honest metric.

### W4: Statistics (C8)
- Always report bootstrap CIs and permutation p. Add a paired DeLong or bootstrap test for VLM vs RF on the same points.
- Pre-register the headline comparison (track, subset, metric) before the next runs, to avoid garden-of-forking-paths.

### W5: Stage B implications
- GLC training data globally has the same reporting bias. Use matched or stratified negatives, stratify evaluation by land cover and trigger, and consider down-weighting urban positives.
- Prefer inventories with mapped polygons where they exist. Keep Aizawl + 5 km excluded.

## 4. Proposed order

1. W1 (benchmark rows + matched negatives). Cursor, about 1–2 h.
2. Finish the prompt experiment (v4), then the pairwise ranking prompt and matched-negative VLM runs on Kaggle (W3).
3. W2 once the Bhukosh data is available: re-run everything on the better labels.
4. Freeze and pre-register the headline comparison, then write up.

## 5. Decisions needed from the user
- Can you get the GSI Bhukosh inventory for Aizawl/Mizoram?
- Which track leads the paper: physical susceptibility (recommended) or reported-event likelihood?
- OK to add the matched-negative design and the new rows to the clean benchmark (Cursor, on `feature/clean-benchmark`)?
