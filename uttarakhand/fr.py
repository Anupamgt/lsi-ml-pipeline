"""Frequency Ratio analysis for Uttarakhand (Aizawl schema), FR-LSI, zones and validation.

FR_ij = (N_ij / N) / (A_ij / A) from the *training* landslides (70 %); FRn = FR / max FR
within the factor. LSI = sum of FRn over the 17 factors (as the Aizawl 17-factor map).
Zones: Fisher-Jenks natural breaks (5) on the state LSI.

Validation
  * success rate   : AUC of LSI at training landslides vs all state cells
  * prediction rate: same with the held-out 30 % landslides
  * external       : AUC of LSI at 12,356 Google-Earth-mapped scars in Far-West Nepal vs
                     random cells of their mapping AOI (factors classified with the same
                     scheme; never used in training)

Primary inventory = NASA GLC points with location accuracy <= 5 km (``--all`` uses every
point, as a sensitivity run).
"""

from __future__ import annotations

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from uttarakhand import paths
from uttarakhand.classify import FACTORS, apply_scheme

PRIMARY_MAX_ACC_M = 5000.0
ZONES = ["Very low", "Low", "Moderate", "High", "Very high"]


# ----------------------------------------------------------------------------- helpers
def load_points(all_points: bool) -> gpd.GeoDataFrame:
    inv = gpd.read_file(paths.INVENTORY_GPKG)
    if not all_points:
        inv = inv[inv.accuracy_m <= PRIMARY_MAX_ACC_M]
    return inv.reset_index(drop=True)


def sample(tif, xs, ys) -> np.ndarray:
    with rasterio.open(tif) as s:
        return np.array([v[0] for v in s.sample(zip(xs, ys))])


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    r = ranks[: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fisher_jenks(values: np.ndarray, k: int = 5, n: int = 3000, seed: int = 42) -> list[float]:
    """Inner Jenks breaks on a random sample (exact DP on the sorted sample)."""
    rng = np.random.default_rng(seed)
    v = np.sort(rng.choice(values, min(n, values.size), replace=False))
    m = v.size
    cs, cs2 = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(v * v)]

    def ssd(i, j):  # variance cost of v[i:j]
        s, s2, c = cs[j] - cs[i], cs2[j] - cs2[i], j - i
        return s2 - s * s / c

    cost = np.full((k + 1, m + 1), np.inf)
    arg = np.zeros((k + 1, m + 1), int)
    cost[0, 0] = 0
    for c in range(1, k + 1):
        for j in range(c, m + 1):
            i = np.arange(c - 1, j)
            tot = cost[c - 1, i] + ssd(i, j)
            b = int(np.argmin(tot))
            cost[c, j], arg[c, j] = tot[b], i[b]
    cuts, j = [], m
    for c in range(k, 0, -1):
        j = arg[c, j]
        cuts.append(j)
    cuts = sorted(cuts)[1:]
    return [float((v[c - 1] + v[c]) / 2) for c in cuts]


# ----------------------------------------------------------------------------- main
# Factors that mostly encode where landslides get *reported* (towns, roads), not where they
# happen; the ablation drops them (Aizawl caveat C1).
REPORTING_FACTORS = ("roads_dist", "lulc")


def main(all_points: bool = False, physical_only: bool = False) -> None:
    tag = ("all" if all_points else "primary") + ("_phys" if physical_only else "")
    factors = [f for f in FACTORS if not (physical_only and f.key in REPORTING_FACTORS)]
    out = paths.OUT / f"fr_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    scheme = json.loads((paths.OUT / "class_scheme.json").read_text(encoding="utf-8"))
    pts = load_points(all_points)
    xs, ys = pts.geometry.x.values, pts.geometry.y.values
    train = (pts.split == "train").values
    n_tr, n_all = int(train.sum()), len(pts)
    print(f"[{tag}] landslides: {n_all} ({n_tr} train / {n_all - n_tr} test)")
    pts.to_file(out / "landslide_points.gpkg", driver="GPKG")  # consumed by the ML pipeline

    rows, fr_lut = [], {}
    cls_at_pts = {}
    for f in factors:
        tif = paths.CLASS_DIR / f.raster
        c = sample(tif, xs, ys)
        cls_at_pts[f.key] = c
        cells = {int(k): v for k, v in scheme[f.key]["class_cells"].items()}
        A = sum(cells.values())
        names = scheme[f.key].get("labels") or scheme[f.key].get("names") or {}
        frs = {}
        for k, a in sorted(cells.items()):
            n_i = int(((c == k) & train).sum())
            frs[k] = (n_i / n_tr) / (a / A) if n_tr else 0.0
            label = names[k - 1] if isinstance(names, list) else names.get(str(k), names.get(k, f"class {k}"))
            rows.append(dict(factor=f.key, factor_title=f.title, **{"class": k}, label=label, S_i=a,
                             area_pct=100 * a / A, N_i_train=n_i, N_i_all=int((c == k).sum()), FR=frs[k]))
        mx = max(frs.values()) or 1.0
        fr_lut[f.key] = {k: (v, v / mx) for k, v in frs.items()}
    tab = pd.DataFrame(rows)
    tab["FRn"] = [fr_lut[r.factor][r["class"]][1] for _, r in tab.iterrows()]
    tab["FR_gt_1"] = tab.FR > 1
    tab.to_csv(out / "fr_class_table_17factor.csv", index=False)
    lost = {k: int((v == 0).sum()) for k, v in cls_at_pts.items() if (v == 0).any()}
    if lost:
        print("WARNING points on class-0 (nodata) cells:", lost)

    # --- LSI = sum FRn, block-wise over the grid
    lsi_tif = out / "LSI_FRn_sum.tif"
    handles = [rasterio.open(paths.CLASS_DIR / f.raster) for f in factors]
    luts = []
    for f in factors:
        lut = np.zeros(256, "float32")
        for k, (_, frn) in fr_lut[f.key].items():
            lut[k] = frn
        luts.append(lut)
    prof = handles[0].profile | dict(dtype="float32", nodata=-9999.0, predictor=3)
    with rasterio.open(paths.MASK_TIF) as ms, rasterio.open(lsi_tif, "w", **prof) as dst:
        for r0 in range(0, ms.height, 1024):
            win = Window(0, r0, ms.width, min(1024, ms.height - r0))
            m = ms.read(1, window=win) == 1
            acc = np.zeros(m.shape, "float32")
            bad = ~m
            for h, lut in zip(handles, luts):
                c = h.read(1, window=win)
                bad |= c == 0
                acc += lut[c]
            acc[bad] = -9999.0
            dst.write(acc, 1, window=win)
    for h in handles:
        h.close()

    with rasterio.open(lsi_tif) as s:
        lsi = s.read(1)
    valid = lsi != -9999.0
    vals = lsi[valid]
    rng = np.random.default_rng(42)
    bg = rng.choice(vals, 1_000_000, replace=False)
    lsi_pts = sample(lsi_tif, xs, ys).astype(float)
    lsi_pts[lsi_pts == -9999.0] = np.nan

    breaks = fisher_jenks(vals)
    zones = np.zeros(lsi.shape, "uint8")
    zones[valid] = np.digitize(vals, breaks) + 1
    zprof = prof | dict(dtype="uint8", nodata=0, predictor=None)
    zprof.pop("predictor")
    with rasterio.open(out / "LSI_zones_5.tif", "w", **zprof) as d:
        d.write(zones, 1)
    zpts = np.digitize(lsi_pts, breaks) + 1
    zt = pd.DataFrame({"zone": ZONES,
                       "area_pct": [100 * np.mean(zones[valid] == z) for z in range(1, 6)],
                       "landslides_all": [int(np.sum(zpts == z)) for z in range(1, 6)],
                       "landslides_test": [int(np.sum((zpts == z) & ~train)) for z in range(1, 6)]})
    del zones, lsi

    res = {"inventory": tag, "factors": [f.key for f in factors], "n_landslides": n_all, "n_train": n_tr, "n_test": n_all - n_tr,
           "jenks_breaks": breaks,
           "auc_success_train": auc(lsi_pts[train], bg),
           "auc_prediction_test": auc(lsi_pts[~train], bg)}

    # --- external validation: Far-West Nepal mapped scars
    nep = paths.INV_DIR / "FarWestNepal_validation.gpkg"
    if nep.exists():
        ls = gpd.read_file(nep, layer="landslides")
        aoi = gpd.read_file(nep, layer="aoi").union_all()
        rnd = []
        minx, miny, maxx, maxy = aoi.bounds
        while len(rnd) < 20000:
            px = rng.uniform(minx, maxx, 40000)
            py = rng.uniform(miny, maxy, 40000)
            inside = gpd.GeoSeries(gpd.points_from_xy(px, py), crs=paths.CRS).within(aoi).values
            rnd.extend(zip(px[inside], py[inside]))
        rnd = np.array(rnd[:20000])

        def lsi_at(x, y):
            tot = np.zeros(len(x))
            for f in factors:
                v = sample(paths.CONT_DIR / f"{f.source}.tif", x, y).astype("float32")
                c = apply_scheme(f, v, scheme[f.key])
                tot += np.array([fr_lut[f.key].get(int(k), (0.0, 0.0))[1] for k in c])
            return tot
        lp = lsi_at(ls.geometry.x.values, ls.geometry.y.values)
        ln = lsi_at(rnd[:, 0], rnd[:, 1])
        res["auc_external_nepal"] = auc(lp, ln)
        res["n_nepal_landslides"] = len(ls)
        zn = np.digitize(lp, breaks) + 1
        zt["nepal_landslides_pct"] = [100 * np.mean(zn == z) for z in range(1, 6)]
        zt["nepal_aoi_area_pct"] = [100 * np.mean((np.digitize(ln, breaks) + 1) == z) for z in range(1, 6)]
    zt.to_csv(out / "zone_summary.csv", index=False)
    (out / "fr_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(zt.round(2).to_string(index=False))
    top = tab[tab.N_i_train > 0].sort_values("FR", ascending=False).head(10)
    print(top[["factor", "label", "area_pct", "N_i_train", "FR"]].round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="use every inventory point")
    ap.add_argument("--physical-only", action="store_true",
                    help=f"drop the reporting-bias factors {REPORTING_FACTORS}")
    a = ap.parse_args()
    main(a.all, a.physical_only)
