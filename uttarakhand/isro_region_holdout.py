"""ISRO time and region holdouts with bootstrap AUC confidence intervals.

    python -m uttarakhand.isro_region_holdout
    python -m uttarakhand.isro_region_holdout --bootstraps 200

(i) Train on ISRO 2014+2017, test on 2023 (drop test points within 250 m of train).
(ii) Leave-one-region-out over three district blocks (foothills, Garhwal, Kumaon).

Scores FR / RF / LR / XGB against no-fit slope and nearness-to-roads. Writes
``outputs_uttarakhand/isro_region_holdout/`` (CSV + JSON). The markdown report is
assembled separately under ``results/uttarakhand/isro_region_holdout.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from uttarakhand import paths
from uttarakhand.fr import auc
from uttarakhand.isro_trained import (
    DEDUP_M,
    Fit,
    SEED,
    background,
    drop_near,
    isro_points,
)

OUT = paths.OUT / "isro_region_holdout"
N_BOOT = 200
BOOT_SEED = 11
N_BG_AUC = 20000  # match validate_external; full 180 m lattice is too large for bootstrap CI

# Three geographic blocks covering all 13 districts (leave-one-region-out).
REGIONS: dict[str, list[str]] = {
    "foothills": ["Dehradun", "Hardwar", "Udham Singh Nagar", "Nainital"],
    "garhwal": ["Chamoli", "Rudraprayag", "Tehri Garhwal", "Uttarkashi", "Garhwal"],
    "kumaon": ["Almora", "Bageshwar", "Champawat", "Pithoragarh"],
}


def bootstrap_auc(pos: np.ndarray, neg: np.ndarray, rng: np.random.Generator,
                  n: int = N_BOOT) -> tuple[float, float, float]:
    """Point AUC plus percentile 2.5 / 97.5 CI (bootstrap positives and negatives)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    point = auc(pos, neg)
    if len(pos) < 5 or len(neg) < 5:
        return point, float("nan"), float("nan")
    samples = []
    for _ in range(n):
        p = pos[rng.integers(0, len(pos), len(pos))]
        q = neg[rng.integers(0, len(neg), len(neg))]
        samples.append(auc(p, q))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi)


def assign_region(xy: pd.DataFrame) -> pd.Series:
    """Region name for each (x, y) via a coarse raster of district polygons (fast for large lattices)."""
    import rasterio
    from rasterio import features as rf

    dist = gpd.read_file(paths.DISTRICTS_GPKG).to_crs(paths.CRS)
    dist["region"] = None
    for name, districts in REGIONS.items():
        dist.loc[dist["district"].isin(districts), "region"] = name
    missing = dist[dist["region"].isna()]["district"].tolist()
    if missing:
        raise SystemExit(f"districts not in REGIONS: {missing}")
    region_ids = {name: i + 1 for i, name in enumerate(REGIONS)}
    id_to_name = {v: k for k, v in region_ids.items()}
    dist["rid"] = dist["region"].map(region_ids)
    # ~500 m grid covering the state; nearest-region fill for rare miss hits
    with rasterio.open(paths.MASK_TIF) as m:
        tr = m.transform * m.transform.scale(16, 16)  # 480 m
        shape = (m.height // 16, m.width // 16)
    img = rf.rasterize(
        ((geom, int(rid)) for geom, rid in zip(dist.geometry, dist.rid) if rid == rid),
        out_shape=shape, transform=tr, fill=0, dtype="uint8",
    )
    # fill zeros with nearest non-zero so edge points still get a region
    from scipy.ndimage import distance_transform_edt
    mask = img == 0
    if mask.any():
        _, (iy, ix) = distance_transform_edt(mask, return_indices=True)
        img = img.copy()
        img[mask] = img[iy[mask], ix[mask]]
    # sample
    cols = ((xy.x.values - tr.c) / tr.a).astype(int)
    rows = ((xy.y.values - tr.f) / tr.e).astype(int)
    cols = np.clip(cols, 0, shape[1] - 1)
    rows = np.clip(rows, 0, shape[0] - 1)
    rids = img[rows, cols]
    out = pd.Series([id_to_name.get(int(r), list(REGIONS)[0]) for r in rids], index=xy.index)
    return out


def bg_sample(bg: pd.DataFrame, rng: np.random.Generator, n: int = N_BG_AUC) -> pd.DataFrame:
    """Fixed-size background for AUC / bootstrap (same n and idea as validate_external)."""
    if len(bg) <= n:
        return bg
    return bg.iloc[rng.choice(len(bg), n, replace=False)].reset_index(drop=True)


def score_fit(fit: Fit, pos: pd.DataFrame, bg: pd.DataFrame, rng, n_boot: int,
              **meta) -> list[dict]:
    bg_s = bg_sample(bg, rng)
    st, sb = fit.scores(pos), fit.scores(bg_s)
    rows = []
    for model, p in st.items():
        a, lo, hi = bootstrap_auc(p, sb[model], rng, n_boot)
        rows.append(dict(meta, model=model, n_test=len(pos), n_bg=len(bg_s),
                         auc=round(a, 3), auc_lo=round(lo, 3), auc_hi=round(hi, 3)))
    return rows


def main(n_boot: int) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    scheme = json.loads((paths.OUT / "class_scheme.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    boot_rng = np.random.default_rng(BOOT_SEED)
    bg = background()
    isro = isro_points()
    bg = bg.assign(region=assign_region(bg[["x", "y"]]))
    isro = isro.assign(region=assign_region(isro[["x", "y"]]))
    print("ISRO by region:", isro.groupby(["region", "year"]).size().to_dict())
    print("background cells by region:", bg.region.value_counts().to_dict())

    rows: list[dict] = []

    # --- (i) time holdout: 2014+2017 → 2023
    early, late = isro[isro.year < 2023], isro[isro.year == 2023]
    te = drop_near(late, early)
    print(f"time 2014+2017 -> 2023: train {len(early):,}, test {len(te):,} "
          f"({len(late) - len(te):,} within {DEDUP_M:.0f} m dropped)")
    fit = Fit(bg, early, scheme, rng)
    rows += score_fit(fit, te, bg, boot_rng, n_boot,
                      test="time", split="2014+2017 -> 2023", n_train=len(early))

    # --- (ii) leave-one-region-out
    for hold in REGIONS:
        tr = isro[isro.region != hold]
        te = drop_near(isro[isro.region == hold], tr)
        bg_te = bg[bg.region == hold]
        print(f"LORO hold {hold}: train {len(tr):,}, test {len(te):,}, "
              f"bg cells {len(bg_te):,}")
        if len(te) < 20:
            print(f"  skip {hold}: too few test landslides")
            continue
        fit = Fit(bg[bg.region != hold], tr, scheme, rng)
        rows += score_fit(fit, te, bg_te, boot_rng, n_boot,
                          test="region", split=f"hold out {hold}",
                          n_train=len(tr))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "region_holdout_auc.csv", index=False)
    # compact summary: mean over LORO folds + the time split
    loro = res[res.test == "region"]
    summ_rows = [r for _, r in res[res.test == "time"].iterrows()]
    if len(loro):
        for model, g in loro.groupby("model", sort=False):
            summ_rows.append(pd.Series(dict(
                test="region", split="leave-one-region-out (mean of 3)", model=model,
                n_train=int(g.n_train.mean()), n_test=int(g.n_test.sum()),
                auc=round(float(g.auc.mean()), 3),
                auc_lo=round(float(g.auc_lo.mean()), 3),
                auc_hi=round(float(g.auc_hi.mean()), 3),
                auc_sd=round(float(g.auc.std(ddof=0)), 3),
            )))
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(OUT / "region_holdout_summary.csv", index=False)
    meta = {
        "regions": REGIONS,
        "n_bootstraps": n_boot,
        "bootstrap_seed": BOOT_SEED,
        "fit_seed": SEED,
        "dedup_m": DEDUP_M,
        "n_isro_by_region_year": {
            f"{r}/{y}": int(n) for (r, y), n in isro.groupby(["region", "year"]).size().items()
        },
    }
    (OUT / "region_holdout_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summ.pivot_table(index="model", columns="split", values="auc", sort=False).round(3).to_string())
    print("wrote", OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstraps", type=int, default=N_BOOT)
    a = ap.parse_args()
    main(a.bootstraps)
