"""Scar-calibrated variant: learn FR weights (and RF/LR/XGB) from *mapped* landslide scars
in Far-West Nepal, then apply them to Uttarakhand.

Why: no open, mapped landslide inventory exists for Uttarakhand (GSI Bhukosh needs a login;
the NERC Bhagirathi-Bhilangna inventory is embargoed until 2028). The NASA GLC points used by
the primary run are news reports located to +-1-5 km, so they land on valley floors, towns
and roads; FR from them ranks gentle, built-up terrain highest and the map scores AUC < 0.5
on mapped scars across the border. The Far-West Nepal scars (Munoz-Torrero Manchado et al.
2020, Zenodo 10.5281/zenodo.4290100, CC BY 4.0) were mapped on Google Earth imagery in the
same Lesser/Higher Himalayan belt just east of the Kali river.

Design
  * Factors and classes: the same 17 rasters and the *Uttarakhand* class scheme.
  * FR: N_i / A_i counted inside the Nepal mapping AOI (90 m sampling of the AOI).
  * Within-Nepal validation: 5-fold CV on 5 km spatial blocks (FR and ML refit per fold).
  * Transfer test: AUC of the Uttarakhand map at the GLC points vs all state cells
    (primary <= 5 km points, and all points). The GLC points are biased (see above), so
    this is a weak check; zone capture is reported alongside.
  * ML: RF / LR / XGB on per-class FR features (the lsi_pipeline encoding), positives =
    scars, negatives = equal number of AOI cells >= 100 m from any scar.

Writes ``outputs_uttarakhand/scar_transfer/``.
"""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds
from scipy.ndimage import distance_transform_edt

from uttarakhand import paths
from uttarakhand.classify import FACTORS, apply_scheme
from uttarakhand.fr import ZONES, auc, fisher_jenks, load_points, sample

OUT = paths.OUT / "scar_transfer"
STRIDE = 3          # 90 m sampling of the Nepal AOI
BLOCK_M = 5000.0    # spatial CV blocks
N_FOLDS = 5
ML_STRIDE = 8       # 240 m prediction grid over Uttarakhand (as the ML maps)
SEED = 42


# ----------------------------------------------------------------------------- Nepal data
def nepal_samples(scheme: dict):
    """Classes of every 90 m AOI cell and of every scar, plus coordinates."""
    nep = paths.INV_DIR / "FarWestNepal_validation.gpkg"
    ls = gpd.read_file(nep, layer="landslides")
    aoi = gpd.read_file(nep, layer="aoi")
    with rasterio.open(paths.CONT_DIR / f"{FACTORS[0].source}.tif") as s:
        win = from_bounds(*aoi.total_bounds, transform=s.transform).round_offsets().round_lengths()
        win = Window(win.col_off, win.row_off, win.width - win.width % STRIDE,
                     win.height - win.height % STRIDE)
        wtr = s.window_transform(win)
    shape = (int(win.height) // STRIDE, int(win.width) // STRIDE)
    tr = wtr * wtr.scale(STRIDE, STRIDE)
    inside = rasterize(((g, 1) for g in aoi.geometry), out_shape=shape, transform=tr,
                       fill=0, dtype="uint8").astype(bool)
    # distance (m) from each cell to the nearest scar, to pick clean negatives
    scar_px = rasterize(((g, 1) for g in ls.geometry), out_shape=shape, transform=tr,
                        fill=0, dtype="uint8", all_touched=True)
    dist = distance_transform_edt(scar_px == 0) * paths.RES * STRIDE
    rows, cols = np.nonzero(inside)
    cx = tr.c + (cols + 0.5) * tr.a
    cy = tr.f + (rows + 0.5) * tr.e
    lx, ly = ls.geometry.x.values, ls.geometry.y.values
    cell_cls, scar_cls = {}, {}
    for f in FACTORS:
        with rasterio.open(paths.CONT_DIR / f"{f.source}.tif") as s:
            v = s.read(1, window=win, out_shape=shape,
                       resampling=rasterio.enums.Resampling.nearest).astype("float32")
            if s.nodata is not None:
                v[v == s.nodata] = np.nan
        cell_cls[f.key] = apply_scheme(f, v[inside], scheme[f.key])
        vs = sample(paths.CONT_DIR / f"{f.source}.tif", lx, ly).astype("float32")
        scar_cls[f.key] = apply_scheme(f, vs, scheme[f.key])
    cells = pd.DataFrame(cell_cls).assign(x=cx, y=cy, dscar=dist[inside])
    scars = pd.DataFrame(scar_cls).assign(x=lx, y=ly)
    ok_c = (cells[[f.key for f in FACTORS]] > 0).all(axis=1)
    ok_s = (scars[[f.key for f in FACTORS]] > 0).all(axis=1)
    print(f"Nepal AOI: {ok_c.sum():,} cells at {paths.RES * STRIDE:.0f} m "
          f"({(~ok_c).sum():,} with nodata dropped); scars {ok_s.sum():,}/{len(scars):,}")
    return cells[ok_c].reset_index(drop=True), scars[ok_s].reset_index(drop=True)


def fr_tables(cells: pd.DataFrame, scars: pd.DataFrame, scheme: dict) -> dict:
    """{factor: {class: FR}} with areas from AOI cells and counts from scars."""
    lut = {}
    for f in FACTORS:
        classes = sorted(int(k) for k in scheme[f.key]["class_cells"])
        a = cells[f.key].value_counts()
        n = scars[f.key].value_counts()
        A, N = len(cells), len(scars)
        lut[f.key] = {k: ((n.get(k, 0) / N) / (a.get(k, 0) / A) if a.get(k, 0) else 0.0)
                      for k in classes}
    return lut


def frn(lut: dict) -> dict:
    return {k: {c: v / (max(d.values()) or 1.0) for c, v in d.items()} for k, d in lut.items()}


def lsi_of(df: pd.DataFrame, lutn: dict) -> np.ndarray:
    return sum(df[f.key].map(lutn[f.key]).fillna(0.0).values for f in FACTORS)


def fr_features(df: pd.DataFrame, lut: dict) -> np.ndarray:
    return np.column_stack([df[f.key].map(lut[f.key]).fillna(0.0).values for f in FACTORS])


def models():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    return {
        "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                     random_state=SEED),
        "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "xgb": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                             n_jobs=-1, eval_metric="logloss"),
    }


# ----------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scheme = json.loads((paths.OUT / "class_scheme.json").read_text(encoding="utf-8"))
    cells, scars = nepal_samples(scheme)
    rng = np.random.default_rng(SEED)

    # spatial blocks -> folds (whole 5 km blocks go to one fold)
    bx_all = np.r_[np.floor(cells.x / BLOCK_M).astype(np.int64) * 100003 + np.floor(cells.y / BLOCK_M).astype(np.int64),
                   np.floor(scars.x / BLOCK_M).astype(np.int64) * 100003 + np.floor(scars.y / BLOCK_M).astype(np.int64)]
    ub = np.unique(bx_all)
    block_fold = dict(zip(ub, rng.permutation(len(ub)) % N_FOLDS))
    cf = np.array([block_fold[b] for b in bx_all[:len(cells)]])
    sf = np.array([block_fold[b] for b in bx_all[len(cells):]])

    # negatives for ML: AOI cells >= 100 m from a scar, one per scar
    neg_pool = np.nonzero(cells.dscar.values >= 100.0)[0]
    neg = cells.iloc[rng.choice(neg_pool, len(scars), replace=False)].reset_index(drop=True)
    nf = np.array(
        [block_fold[b] for b in (np.floor(neg.x / BLOCK_M).astype(np.int64) * 100003
                                 + np.floor(neg.y / BLOCK_M).astype(np.int64))])

    cv = {"fr": [], "rf": [], "lr": [], "xgb": []}
    for k in range(N_FOLDS):
        tr_c, te_c = cells[cf != k], cells[cf == k]
        tr_s, te_s = scars[sf != k], scars[sf == k]
        if len(te_s) < 20:
            continue
        lut = fr_tables(tr_c, tr_s, scheme)
        cv["fr"].append(auc(lsi_of(te_s, frn(lut)), lsi_of(te_c, frn(lut))))
        Xtr = np.r_[fr_features(tr_s, lut), fr_features(neg[nf != k], lut)]
        ytr = np.r_[np.ones(len(tr_s)), np.zeros((nf != k).sum())]
        Xte_s, Xte_c = fr_features(te_s, lut), fr_features(te_c, lut)
        for name, m in models().items():
            m.fit(Xtr, ytr)
            cv[name].append(auc(m.predict_proba(Xte_s)[:, 1], m.predict_proba(Xte_c)[:, 1]))
    cv_summary = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "folds": [float(x) for x in v]}
                  for k, v in cv.items()}
    print("Nepal 5-fold spatial-block CV AUC:",
          {k: round(v["mean"], 3) for k, v in cv_summary.items()})

    # --- final FR on all Nepal scars
    lut = fr_tables(cells, scars, scheme)
    lutn = frn(lut)
    rows = []
    for f in FACTORS:
        labels = scheme[f.key].get("labels") or scheme[f.key].get("names") or {}
        for c, v in lut[f.key].items():
            lab = labels[c - 1] if isinstance(labels, list) else labels.get(str(c), f"class {c}")
            rows.append(dict(factor=f.key, factor_title=f.title, **{"class": c}, label=lab,
                             area_pct=100 * float((cells[f.key] == c).mean()),
                             N_scars=int((scars[f.key] == c).sum()), FR=v, FRn=lutn[f.key][c]))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "fr_class_table_nepal_scars.csv", index=False)

    # --- apply to Uttarakhand (30 m FR-LSI, block-wise)
    handles = [rasterio.open(paths.CLASS_DIR / f.raster) for f in FACTORS]
    luts = []
    for f in FACTORS:
        a = np.zeros(256, "float32")
        for c, v in lutn[f.key].items():
            a[c] = v
        luts.append(a)
    prof = handles[0].profile | dict(dtype="float32", nodata=-9999.0, predictor=3)
    lsi_tif = OUT / "LSI_FRn_sum.tif"
    with rasterio.open(paths.MASK_TIF) as ms, rasterio.open(lsi_tif, "w", **prof) as dst:
        for r0 in range(0, ms.height, 1024):
            win = Window(0, r0, ms.width, min(1024, ms.height - r0))
            bad = ms.read(1, window=win) != 1
            acc = np.zeros(bad.shape, "float32")
            for h, lt in zip(handles, luts):
                c = h.read(1, window=win)
                bad |= c == 0
                acc += lt[c]
            acc[bad] = -9999.0
            dst.write(acc, 1, window=win)
    with rasterio.open(lsi_tif) as s:
        lsi = s.read(1)
    valid = lsi != -9999.0
    vals = lsi[valid]
    breaks = fisher_jenks(vals)
    zones = np.zeros(lsi.shape, "uint8")
    zones[valid] = np.digitize(vals, breaks) + 1
    zprof = {k: v for k, v in prof.items() if k != "predictor"} | dict(dtype="uint8", nodata=0)
    with rasterio.open(OUT / "LSI_zones_5.tif", "w", **zprof) as d:
        d.write(zones, 1)
    bg = rng.choice(vals, 1_000_000, replace=False)
    area_pct = [100 * float(np.mean(zones[valid] == z)) for z in range(1, 6)]
    del zones, lsi

    res = {"nepal_cv_auc": cv_summary, "n_scars": len(scars), "n_aoi_cells": len(cells),
           "jenks_breaks": breaks, "uk_glc": {}}
    zt = pd.DataFrame({"zone": ZONES, "area_pct": area_pct})
    for tag, allp in (("primary", False), ("all", True)):
        pts = load_points(allp)
        v = sample(lsi_tif, pts.geometry.x.values, pts.geometry.y.values).astype(float)
        v = v[v != -9999.0]
        res["uk_glc"][tag] = {"n": int(len(v)), "auc_fr": auc(v, bg)}
        zt[f"glc_{tag}_pct"] = [100 * float(np.mean((np.digitize(v, breaks) + 1) == z)) for z in range(1, 6)]
    # scars themselves (in-sample) for reference
    zt["nepal_scars_pct"] = [100 * float(np.mean((np.digitize(lsi_of(scars, lutn), breaks) + 1) == z))
                             for z in range(1, 6)]

    # --- ML: fit on all scars, predict a 240 m Uttarakhand grid
    X = np.r_[fr_features(scars, lut), fr_features(neg, lut)]
    y = np.r_[np.ones(len(scars)), np.zeros(len(neg))]
    h0 = handles[0]
    shp = (h0.height // ML_STRIDE, h0.width // ML_STRIDE)
    cls = {f.key: h.read(1, out_shape=shp, resampling=rasterio.enums.Resampling.nearest)
           for f, h in zip(FACTORS, handles)}
    ok = np.all([c > 0 for c in cls.values()], axis=0)
    grid_df = pd.DataFrame({k: c[ok] for k, c in cls.items()})
    Xg = fr_features(grid_df, lut)
    gtr = h0.transform * h0.transform.scale(h0.width / shp[1], h0.height / shp[0])
    for h in handles:
        h.close()
    mprof = dict(driver="GTiff", height=shp[0], width=shp[1], count=1, crs=paths.CRS,
                 transform=gtr, compress="deflate")
    res["ml"] = {}
    for name, m in models().items():
        m.fit(X, y)
        p = np.full(shp, -1.0, "float32")
        p[ok] = m.predict_proba(Xg)[:, 1]
        q = np.quantile(p[ok], [0.2, 0.4, 0.6, 0.8])
        z = np.zeros(shp, "uint8")
        z[ok] = np.digitize(p[ok], q) + 1
        with rasterio.open(OUT / f"{name}_prob_240m.tif", "w", **mprof, dtype="float32", nodata=-1.0) as d:
            d.write(p, 1)
        with rasterio.open(OUT / f"{name}_zones_240m.tif", "w", **mprof, dtype="uint8", nodata=0) as d:
            d.write(z, 1)
        res["ml"][name] = {}
        bgp = p[ok]
        for tag, allp in (("primary", False), ("all", True)):
            pts = load_points(allp)
            r, c = rasterio.transform.rowcol(gtr, pts.geometry.x.values, pts.geometry.y.values)
            r, c = np.asarray(r), np.asarray(c)
            inb = (r >= 0) & (r < shp[0]) & (c >= 0) & (c < shp[1])
            pv = p[r[inb], c[inb]]
            pv = pv[pv >= 0]
            res["ml"][name][tag] = {"n": int(len(pv)), "auc": auc(pv, bgp),
                                    "pct_in_high_vhigh": 100 * float(np.mean(pv >= q[2]))}
        if hasattr(m, "feature_importances_"):
            res["ml"][name]["importance"] = dict(zip([f.key for f in FACTORS],
                                                     map(float, m.feature_importances_)))
    zt.to_csv(OUT / "zone_summary.csv", index=False)
    (OUT / "scar_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "jenks_breaks"}, indent=1)[:3000])
    print(zt.round(1).to_string(index=False))
    top = tab[tab.N_scars >= 20].sort_values("FR", ascending=False).head(12)
    print(top[["factor", "label", "area_pct", "N_scars", "FR"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
