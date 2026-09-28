# Stage B design (B1): trained susceptibility model with an explanation layer

Status: **draft for Checkpoint B1** (2026-09-29). No training code is written until this is approved.
Inputs: `VLM_KICKOFF.md` §1a/§6, `docs/caveats_and_workarounds.md`, B0 (`outputs_vlm/stage_b/b0_probe.md`, `b0_context_check.md`, `b0_decision.md`), B4 (`outputs_vlm/stage_b/b4_validation.md`).

## 1. What we learned before this design

| Evidence | Implication |
|---|---|
| FR/ML on Aizawl: RF 0.83 legacy → 0.80 clean → **0.52 on LULC-matched negatives**; a built-up rule scores 0.83 | The Aizawl labels mostly encode reporting bias (news events in towns) |
| Stage A zero-shot VLM: honest AUC 0.53–0.63, chance on matched sets | The language model does not produce susceptibility skill; it may only explain |
| B0 frozen encoders: GO by the pre-registered rule, but the 6.7 km built-up share alone beats the probes; re-matched, probes ≈ 0.55 | Imagery embeddings mostly see settlements at chip scale. Matching must cover the chip scale too. |
| B4 global factor stack: 25 bands for any region, validated on Aizawl | The factor branch can be trained on other regions and applied to Aizawl without Aizawl-specific layers |

**Design principle:** skill comes from a model trained on **many mapped landslides elsewhere**, using **physical factors first**. Aizawl is a one-time transfer test on both tracks. The LLM only explains.

## 2. Architecture

**Chosen: factor-led, dual-branch with a switchable imagery branch** (the B0 `WEAK` path).

```
B4 factor stack patch (C x 64 x 64 @ 30 m) -> small CNN (factor branch) --+
                                                                          +-> fusion MLP -> logistic head -> p(landslide)
Sentinel-2/HLS chip (6 x 224 x 224) -> frozen Prithvi-EO-2.0 -> mean-pool -+  (optional, ablated)
                                                                          |
                     head score + factor values + fused features -> projector -> small LLM (B8) -> explanation
```

- **Factor branch (primary).** Input: the B4 bands on a 64×64 px (1.9 km) patch. The continuous bands are standardised with per-band training-set stats. The land-cover fractions and road distance form the switchable `settlement` group. Geology is absent until GLiM is supplied.
  - Encoder: a small CNN (4 conv blocks, ~0.5 M params), plus a **tabular baseline** on centre-pixel + patch-mean features (gradient boosting). The deep branch has to beat that baseline to be kept.
- **Imagery branch (ablation).** Frozen Prithvi-EO-2.0-300M: its mean-pooled 1024-d embedding through PCA or a linear projection to 32-d. Clay is dropped for B5 (it was unstable on the ≤5 km subset in B0). The branch is kept only if it improves dev-region AUC **on matched negatives**.
- **Why not single-branch with a re-initialised patch embedding:** the pretrained encoders learned reflectance, not terrain factors. Re-initialising the patch embedding for 25 non-spectral bands throws away most of the pretraining, and B0 showed imagery adds little here.
- **Head.** A logistic output on the fused features gives p(landslide) per patch. This is what is AUC-evaluated and mapped. The LLM (B8) never produces the score.

## 3. Data

### 3.1 Training inventory (B2), in priority order; verify availability and licence before ingesting
1. **Mapped polygon inventories**, not news-driven:
   - **Kodagu 2018** (Western Ghats, monsoon-triggered): masks from the Landslide4Sense release. The L4S imagery is post-event, so use only the mask locations and take pre-event imagery from B3.
   - **Gorkha 2015**: a USGS ScienceBase inventory. It is earthquake-triggered; tag it and report it separately.
   - **NRSC/Bhuvan landslide atlas** layers for NE India and the Himalaya, if downloadable.
2. **NASA GLC** (in repo) as a supplement: `location_accuracy` ≤ 1 km only, trigger-tagged, flagged as reporting-biased, down-weighted.
3. **Hard exclusion:** Aizawl extent + 5 km (unit-tested in B2).

### 3.2 Negatives: the main lesson of Stages A–B0
For every positive, sample *k* = 5 negatives:
- ≥ 500 m from any positive, inside the same region;
- **LULC-matched at the point** (as in W1);
- **matched on the built-up share of the 6.7 km window** (new, from B0; nearest-neighbour on the share, same point LULC);
- **inside the positives' terrain envelope** (slope 5th–95th percentile), so flat ground can't be a cue.

Sample weights: positives in built-up cells are down-weighted (×0.5, tuned on dev). GLC positives get ×0.5.

### 3.3 Imagery (B3)
Pre-event Sentinel-2/HLS chips, dry season, cloud-masked, dated. Landsat before 2016. Undated points use one fixed window for both classes. Every chip logs its date, and missing chips must not correlate with the label (lesson from Stage A v5).

### 3.4 Factors (B4, done)
`python -m lsi_vlm.stage_b.factors.stack --bounds ... --crs <UTM> --out ...` per training region, on the local UTM zone at 30 m. Settlement bands stay switchable.

## 4. Dev region and tuning

- **Dev region: Kodagu (Karnataka).** It has a monsoon trigger like Aizawl, a mapped inventory, and Western Ghats relief. It is never Aizawl.
- The `LSI_btp_sikkim_replication` folder is **not** usable: it is the Aizawl FR build using the Sikkim paper's method, and its inventory folder is empty.
- Fallback if Kodagu masks can't be used: a Himalayan district from the Bhuvan atlas, or Gorkha (earthquake-triggered, reported separately).
- **Splits:** spatial blocks (5 km) within the training regions for model selection. The dev region is a held-out *region* for transfer evidence. Hyperparameters are tuned on block-CV of the training regions, and dev-region AUC is reported at the end of B5.

## 5. Evaluation protocol (unchanged from §6 rules, plus the B0 lesson)

For every configuration:
- **Metrics:** AUC with bootstrap CI and permutation p on dev-region blocks and the dev region. Then **one** Aizawl run per frozen configuration.
- **Aizawl reporting:** both tracks (matched = headline, unmatched = control) × {all 22, ≤5 km}, next to clean RF/LR on the same points.
- **Baselines next to every row:** the **built-up rule** and the **chip-scale built-up-share rule**.
- **Ablations:** factors only / factors + imagery / imagery only; with and without the `settlement` group.
- **Frozen before the Aizawl run:** config file, code commit, normalisation stats, negative sampler seeds, model weights, and the decision thresholds. The Aizawl run is recorded, never iterated on.

## 6. Explanation layer (B8, after B5)
- A LLaVA-style projector from the fused features into a small instruction LLM (Qwen2.5-1.5B/3B-Instruct, LoRA).
- It is conditioned on the head score and the factor values. `key_factors` come from a fixed vocabulary of B4 band names.
- Metric: rank correlation with per-sample permutation importance (fold-averaged), reported as consistency, not correctness.

## 7. Compute and timeline

| Scope | Where | Estimate |
|---|---|---|
| B2 inventory + negatives | laptop (CPU, network) | 2–3 days |
| B3 pre-event chips | laptop (STAC) → Kaggle dataset | 1–2 days |
| B4 stacks for training regions | laptop, one builder at a time (≈2–3 GB RAM) | 0.5 day per region |
| Prithvi embeddings | Kaggle T4 | < 1 h per 10k chips |
| B5 training (CNN ~0.5 M params, tabular baseline) | Kaggle T4 (or laptop CPU for the tabular part) | 3–5 days |
| B7 combined model | laptop | 1 day |
| B8 explanation layer | Kaggle T4×2, LoRA fp16 | 1–2 weeks |

Memory rule from B4: never run more than one heavy builder or agent at a time on the laptop.

## 8. Risks and how we'll see them

| Risk | Signal | Response |
|---|---|---|
| Inventories unavailable or not licensable | B2 report | Fall back to GLC ≤ 1 km plus the Bhuvan atlas; flag reporting bias |
| Model learns settlement again | Big drop without the `settlement` group; chip-scale built-up rule ≥ model | Tighten matching, drop settlement bands from the headline |
| Transfer fails (dev fine, Aizawl ≈ 0.5 on matched) | B5 Aizawl row | Report honestly; B7 combined model as the best shot |
| Label noise dominates | AUC tracks `location_accuracy` strongly | Revisit S3 (scar snapping) |
| Post-event leakage | Dated positives score higher than undated ones | B3 pre-event imagery only |

## 9. Checkpoint B1 decisions (user, 2026-09-29)
1. **Approved:** the factor-led dual-branch design, with frozen Prithvi as an ablated branch and Clay dropped.
2. **Dev region: decided after the B2 source survey.** The survey reports availability, licence, size and trigger for Kodagu, Gorkha and the Bhuvan atlas; the user then picks.
3. **Approved:** the negative-sampling rule (point LULC + chip-scale built-up share + slope envelope; 5 per positive, ≥ 500 m).
4. **Execution:** B2 and B3 are built by Cursor agents (Auto model), one at a time in their own worktrees, and verified by the orchestrator before merging.
5. GLiM is still optional (`LSI_GLIM_PATH`).
