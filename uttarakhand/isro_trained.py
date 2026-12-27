"""ISRO-trained variant: learn FR weights and RF/LR/XGB from the ISRO NRSC landslide inventories
(2014, 2017, 2023; satellite-mapped polygons, centroids used), then map Uttarakhand.

Why: the primary maps are trained on NASA GLC news points, and on the ISRO landslides those
maps score no better than chance (outputs_uttarakhand/validation). The ISRO inventories are
the only open, mapped inventory inside the state.

Design
  * Factors and classes: the same 17 class rasters (sonker_17) as every other run.
  * Background: every state cell on a 180 m lattice (FR areas, AUC background, ML negatives).
  * Test 1, time: train on 2014 + 2017, test on 2023, and the reverse. Test landslides within
    250 m of a training landslide are dropped (the same slope remapped).
  * Test 2, space: 5-fold CV on 10 km blocks (FR and ML refit per fold).
  * Test 3, independent sets: GLC news points, Chamoli 1999 (IIT Roorkee), the Himalaya
    rainfall set, and the Far-West Nepal scars against their own mapping area.
  * ML: RF / LR / XGB on per-class FR features; negatives = state cells >= 500 m from any
    training landslide, one per landslide.
  * No-fit rules (slope, nearness to roads) are scored on the same tests for reference.

Writes ``outputs_uttarakhand/isro_trained/``. The Bhuvan files stay outside git.
"""

from __future__ import annotations

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.spatial import cKDTree

from uttarakhand import paths
from uttarakhand.classify import FACTORS
from uttarakhand.fr import ZONES, auc, fisher_jenks, load_points, sample
from uttarakhand import scar_transfer
from uttarakhand.scar_transfer import fr_features, frn, lsi_of, models, nepal_samples

OUT = paths.OUT / "isro_trained"
STRIDE = 6          # 180 m background lattice
BLOCK_M = 10000.0
N_FOLDS = 5
DEDUP_M = 250.0
NEG_MIN_M = 500.0
ML_STRIDE = 8       # 240 m ML maps (always written)
ML_RES = 240        # 30 -> also full-resolution ML maps (--ml-res 30)
SEED = 42
KEYS = [f.key for f in FACTORS]
# Continuous rasters behind the no-fit rules. Their column names must differ from every factor key:
# the factor columns hold class numbers, and a shared name would replace the classes with raw values.
NO_FIT_RASTERS = {"slope_deg": "slope_deg", "dist_roads": "dist_roads_m"}


# ----------------------------------------------------------------------------- data
def background():
    """Classes, slope in degrees and road distance of every 180 m state cell."""
    with rasterio.open(paths.MASK_TIF) as m:
        shp = (m.height // STRIDE, m.width // STRIDE)
        inside = m.read(1, out_shape=shp, resampling=Resampling.nearest) == 1
        tr = m.transform * m.transform.scale(m.width / shp[1], m.height / shp[0])
    rows, cols = np.nonzero(inside)
    d = {}
    for f in FACTORS:
        with rasterio.open(paths.CLASS_DIR / f.raster) as s:
            d[f.key] = s.read(1, out_shape=shp, resampling=Resampling.nearest)[inside]
    for k, src in NO_FIT_RASTERS.items():
        with rasterio.open(paths.CONT_DIR / f"{src}.tif") as s:
            d[k] = s.read(1, out_shape=shp, resampling=Resampling.nearest)[inside].astype(float)
    df = pd.DataFrame(d).assign(x=tr.c + (cols + 0.5) * tr.a, y=tr.f + (rows + 0.5) * tr.e)
    ok = (df[KEYS] > 0).all(axis=1)
    print(f"background: {ok.sum():,} state cells at {paths.RES * STRIDE:.0f} m")
    return df[ok].reset_index(drop=True)


def add_no_fit(df: pd.DataFrame) -> pd.DataFrame:
    """Attach slope (degrees) and road distance (m), used only by the no-fit rules."""
    clash = set(NO_FIT_RASTERS) & set(KEYS)
    if clash:
        raise ValueError(f"no-fit columns would overwrite factor classes: {sorted(clash)}")
    return df.assign(**{k: sample(paths.CONT_DIR / f"{src}.tif", df.x.values, df.y.values).astype(float)
                        for k, src in NO_FIT_RASTERS.items()})


def at_points(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    d = {f.key: sample(paths.CLASS_DIR / f.raster, x, y) for f in FACTORS}
    df = add_no_fit(pd.DataFrame(d).assign(x=x, y=y))
    return df[(df[KEYS] > 0).all(axis=1)].reset_index(drop=True)


def isro_points() -> pd.DataFrame:
    g = gpd.read_file(paths.INV_DIR / "external_inventories.gpkg", layer="landslides").to_crs(paths.CRS)
    g = g[g["set"].isin(["nrsc_2014", "nrsc_2017", "nrsc_2023"])]
    g = g.loc[~g.geometry.to_wkb().duplicated()]
    out = []
    for s, gg in g.groupby("set"):
        p = at_points(gg.geometry.x.values, gg.geometry.y.values).assign(year=int(s[-4:]))
        out.append(p)
    df = pd.concat(out, ignore_index=True)
    print("ISRO landslides with all 17 classes:", df.year.value_counts().sort_index().to_dict())
    return df


def ext_points() -> dict[str, pd.DataFrame]:
    g = gpd.read_file(paths.INV_DIR / "external_inventories.gpkg", layer="landslides").to_crs(paths.CRS)
    out = {}
    for s in ("chamoli_1999", "himalaya_rain"):
        gg = g[g["set"] == s]
        gg = gg.loc[~gg.geometry.to_wkb().duplicated()]
        out[s] = at_points(gg.geometry.x.values, gg.geometry.y.values)
    for tag, allp in (("glc_5km", False), ("glc_all", True)):
        p = load_points(allp)
        out[tag] = at_points(p.geometry.x.values, p.geometry.y.values)
    return out


# ----------------------------------------------------------------------------- fitting
def fr_lut(bg: pd.DataFrame, pos: pd.DataFrame, scheme: dict) -> dict:
    lut = {}
    for f in FACTORS:
        a, n = bg[f.key].value_counts(), pos[f.key].value_counts()
        A, N = len(bg), len(pos)
        lut[f.key] = {int(k): ((n.get(int(k), 0) / N) / (a.get(int(k), 0) / A) if a.get(int(k), 0) else 0.0)
                      for k in scheme[f.key]["class_cells"]}
    return lut


def negatives(bg: pd.DataFrame, pos: pd.DataFrame, rng) -> pd.DataFrame:
    d, _ = cKDTree(pos[["x", "y"]].values).query(bg[["x", "y"]].values)
    pool = np.nonzero(d >= NEG_MIN_M)[0]
    return bg.iloc[rng.choice(pool, min(len(pos), len(pool)), replace=False)]


class Fit:
    """FR table + the three ML models fitted on one set of landslides."""

    def __init__(self, bg, pos, scheme, rng):
        self.lut = fr_lut(bg, pos, scheme)
        self.lutn = frn(self.lut)
        neg = negatives(bg, pos, rng)
        X = np.r_[fr_features(pos, self.lut), fr_features(neg, self.lut)]
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.ml = {k: m.fit(X, y) for k, m in models().items()}

    def scores(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {"FR": lsi_of(df, self.lutn)}
        X = fr_features(df, self.lut)
        out |= {k.upper(): m.predict_proba(X)[:, 1] for k, m in self.ml.items()}
        out["No fit: slope"] = df["slope_deg"].values
        out["No fit: nearness to roads"] = -df["dist_roads"].values
        return out


def score_rows(fit: Fit, pos: pd.DataFrame, bg: pd.DataFrame, **meta) -> list[dict]:
    st, sb = fit.scores(pos), fit.scores(bg)
    return [dict(meta, model=k, n=len(pos), auc=round(auc(st[k], sb[k]), 3)) for k in st]


def drop_near(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    d, _ = cKDTree(train[["x", "y"]].values).query(test[["x", "y"]].values)
    return test[d > DEDUP_M]


# ----------------------------------------------------------------------------- maps
def write_maps(fit: Fit, bg_lsi: np.ndarray) -> dict:
    """30 m FR-LSI and zones, and 240 m ML probabilities and zones, for the whole state."""
    handles = [rasterio.open(paths.CLASS_DIR / f.raster) for f in FACTORS]
    luts = []
    for f in FACTORS:
        a = np.zeros(256, "float32")
        for c, v in fit.lutn[f.key].items():
            a[c] = v
        luts.append(a)
    prof = handles[0].profile | dict(dtype="float32", nodata=-9999.0, predictor=3)
    with rasterio.open(paths.MASK_TIF) as ms, rasterio.open(OUT / "LSI_FRn_sum.tif", "w", **prof) as dst:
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
    breaks = fisher_jenks(bg_lsi)
    zprof = {k: v for k, v in prof.items() if k != "predictor"} | dict(dtype="uint8", nodata=0)
    with rasterio.open(OUT / "LSI_FRn_sum.tif") as s, rasterio.open(OUT / "LSI_zones_5.tif", "w", **zprof) as d:
        for _, win in s.block_windows(1):
            v = s.read(1, window=win)
            z = np.where(v == -9999.0, 0, np.digitize(v, breaks) + 1).astype("uint8")
            d.write(z, 1, window=win)

    h0 = handles[0]
    shp = (h0.height // ML_STRIDE, h0.width // ML_STRIDE)
    cls = {f.key: h.read(1, out_shape=shp, resampling=Resampling.nearest) for f, h in zip(FACTORS, handles)}
    for h in handles:
        h.close()
    ok = np.all([c > 0 for c in cls.values()], axis=0)
    Xg = fr_features(pd.DataFrame({k: c[ok] for k, c in cls.items()}), fit.lut)
    gtr = h0.transform * h0.transform.scale(h0.width / shp[1], h0.height / shp[0])
    mprof = dict(driver="GTiff", height=shp[0], width=shp[1], count=1, crs=paths.CRS,
                 transform=gtr, compress="deflate")
    qs = {}
    for name, m in fit.ml.items():
        p = np.full(shp, -1.0, "float32")
        p[ok] = m.predict_proba(Xg)[:, 1]
        q = np.quantile(p[ok], [0.2, 0.4, 0.6, 0.8])
        z = np.zeros(shp, "uint8")
        z[ok] = np.digitize(p[ok], q) + 1
        with rasterio.open(OUT / f"{name}_prob_240m.tif", "w", **mprof, dtype="float32", nodata=-1.0) as d:
            d.write(p, 1)
        with rasterio.open(OUT / f"{name}_zones_240m.tif", "w", **mprof, dtype="uint8", nodata=0) as d:
            d.write(z, 1)
        qs[name] = [float(x) for x in q]
    return {"fr_jenks": [float(b) for b in breaks], "ml_quintiles": qs}


def write_ml_30m(fit: Fit, bg: pd.DataFrame, rows: int = 1024) -> dict:
    """Full-resolution (30 m) ML probability and zone maps, written strip by strip.

    Each strip's cells are reduced to their unique class combinations before prediction
    (neighbouring cells usually share every class), then mapped back. Zone breaks are the
    quintiles of each model's probability over the 180 m background cells, so the zones
    cover equal state areas as in the 240 m maps.
    """
    import time

    from uttarakhand.terrain import run

    Xb = fr_features(bg, fit.lut)
    qs = {k: np.quantile(m.predict_proba(Xb)[:, 1], [0.2, 0.4, 0.6, 0.8]) for k, m in fit.ml.items()}
    handles = [rasterio.open(paths.CLASS_DIR / f.raster) for f in FACTORS]
    with rasterio.open(paths.MASK_TIF) as ms:
        base = dict(driver="GTiff", height=ms.height, width=ms.width, count=1, crs=ms.crs,
                    transform=ms.transform, compress="deflate", tiled=True, BIGTIFF="YES")
        outs = {}
        for k in fit.ml:
            outs[k] = (rasterio.open(OUT / f"{k}_prob_30m.tif", "w", **base, dtype="float32",
                                     nodata=-1.0, predictor=3),
                       rasterio.open(OUT / f"{k}_zones_30m.tif", "w", **base, dtype="uint8", nodata=0))
        t0, n_cells, n_uniq = time.time(), 0, 0
        try:
            for r0 in range(0, ms.height, rows):
                win = Window(0, r0, ms.width, min(rows, ms.height - r0))
                cls = np.stack([h.read(1, window=win) for h in handles], axis=-1)   # (r, c, k) uint8
                ok = (ms.read(1, window=win) == 1) & (cls > 0).all(axis=-1)
                prob = {k: np.full(ok.shape, -1.0, "float32") for k in fit.ml}
                if ok.any():
                    a = np.ascontiguousarray(cls[ok])
                    uniq, inv = np.unique(a.view(np.dtype((np.void, a.shape[1]))).ravel(),
                                          return_inverse=True)
                    u = pd.DataFrame(uniq.view(np.uint8).reshape(-1, a.shape[1]), columns=KEYS)
                    Xu = fr_features(u, fit.lut)
                    for k, m in fit.ml.items():
                        prob[k][ok] = m.predict_proba(Xu)[:, 1][inv.ravel()]
                    n_cells, n_uniq = n_cells + len(a), n_uniq + len(uniq)
                for k, (dp, dz) in outs.items():
                    p = prob[k]
                    z = np.where(p < 0, 0, np.digitize(p, qs[k]) + 1).astype("uint8")
                    dp.write(p, 1, window=win)
                    dz.write(z, 1, window=win)
                print(f"  30 m ML rows {r0 + win.height:,}/{ms.height:,}  "
                      f"cells {n_cells:,}  unique {n_uniq:,}  {time.time() - t0:.0f} s", flush=True)
        finally:
            for h in handles:
                h.close()
            for dp, dz in outs.values():
                dp.close()
                dz.close()
    for k in fit.ml:
        for kind, rs in (("prob", "average"), ("zones", "nearest")):
            run([paths.gdal_exe("gdaladdo"), "-r", rs, "--config", "COMPRESS_OVERVIEW", "DEFLATE",
                 str(OUT / f"{k}_{kind}_30m.tif"), "2", "4", "8", "16", "32"])
    return {"ml_quintiles_30m": {k: [float(x) for x in q] for k, q in qs.items()},
            "ml_30m_cells": n_cells, "ml_30m_unique_combinations": n_uniq}


def zone_capture(sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of each landslide set in the High + Very high zones, 240 m vs 30 m ML maps."""
    rows = []
    for k in ("rf", "lr", "xgb"):
        for res in ("240m", "30m"):
            tif = OUT / f"{k}_zones_{res}.tif"
            if not tif.exists():
                continue
            for s, df in sets.items():
                z = sample(tif, df.x.values, df.y.values)
                z = z[z > 0]
                rows.append(dict(model=k.upper(), res=res, set=s, n=len(z),
                                 high_vhigh_pct=round(100 * float(np.isin(z, (4, 5)).mean()), 1),
                                 very_high_pct=round(100 * float((z == 5).mean()), 1)))
    return pd.DataFrame(rows)


def isro_polygons() -> gpd.GeoDataFrame:
    from uttarakhand.validate_external import SOURCES

    out = []
    for s in ("nrsc_2014", "nrsc_2017", "nrsc_2023"):
        g = gpd.read_file(SOURCES[s]["file"]).to_crs(paths.CRS)[["geometry"]]
        out.append(g.assign(year=int(s[-4:])))
    g = pd.concat(out, ignore_index=True)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    return gpd.GeoDataFrame(g.loc[~g.geometry.to_wkb().duplicated()], crs=paths.CRS)


def polygon_capture(polys: gpd.GeoDataFrame) -> pd.DataFrame:
    """How much of each ISRO landslide polygon the High + Very high zones cover, 240 m vs 30 m.

    Each polygon is burnt onto the zone grid (cells whose centre falls inside; polygons smaller
    than one cell fall back to every cell they touch). Reported per model and resolution:
      * area_in_hvh_pct: share of all landslide cells that lie in High or Very high;
      * polys_majority_hvh_pct: share of polygons with most of their cells in High or Very high;
      * mean_cells_per_polygon: how many map cells describe one landslide.
    """
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds

    rows = []
    for k in ("rf", "lr", "xgb"):
        for res in ("240m", "30m"):
            tif = OUT / f"{k}_zones_{res}.tif"
            if not tif.exists():
                continue
            with rasterio.open(tif) as s:
                for yr_label, sub in (("isro_2014+2017", polys[polys.year < 2023]),
                                      ("isro_2023", polys[polys.year == 2023])):
                    hits = tot = maj = n = 0
                    for geom in sub.geometry.values:
                        w = from_bounds(*geom.bounds, transform=s.transform)
                        c0, r0 = int(np.floor(w.col_off)), int(np.floor(w.row_off))
                        w = Window(c0, r0, int(np.ceil(w.col_off + w.width)) - c0 + 1,
                                   int(np.ceil(w.row_off + w.height)) - r0 + 1)
                        z = s.read(1, window=w, boundless=True, fill_value=0)
                        tr = s.window_transform(w)
                        m = rasterize([(geom, 1)], out_shape=z.shape, transform=tr, fill=0, dtype="uint8")
                        if not m.any():
                            m = rasterize([(geom, 1)], out_shape=z.shape, transform=tr, fill=0,
                                          dtype="uint8", all_touched=True)
                        v = z[(m == 1) & (z > 0)]
                        if v.size == 0:
                            continue
                        h = int(np.isin(v, (4, 5)).sum())
                        hits, tot, n = hits + h, tot + v.size, n + 1
                        maj += h * 2 > v.size
                    rows.append(dict(model=k.upper(), res=res, set=yr_label, polygons=n,
                                     mean_cells_per_polygon=round(tot / max(n, 1), 1),
                                     area_in_hvh_pct=round(100 * hits / max(tot, 1), 1),
                                     polys_majority_hvh_pct=round(100 * maj / max(n, 1), 1)))
            print(f"  polygon capture {k} {res} done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def drop_factors(keys: list[str]) -> None:
    """Leave factors out of every step (FR sum, ML features, maps); outputs go to a sibling folder."""
    global FACTORS, KEYS, OUT
    bad = set(keys) - set(KEYS)
    if bad:
        raise SystemExit(f"unknown factor(s): {sorted(bad)}; choose from {KEYS}")
    FACTORS = [f for f in FACTORS if f.key not in keys]
    KEYS = [f.key for f in FACTORS]
    scar_transfer.FACTORS = FACTORS  # fr_features / lsi_of / nepal_samples read this
    OUT = OUT.with_name(OUT.name + "_no_" + "_".join(sorted(keys)))
    print(f"dropped {sorted(keys)}: {len(FACTORS)} factors, writing {OUT}")


def add_factors(keys: list[str]) -> None:
    """Bring candidate factors from ``extra_factors`` into every step; outputs go to a sibling folder."""
    global FACTORS, KEYS, OUT
    from uttarakhand.extra_factors import EXTRA_FACTORS

    extra = {f.key: f for f in EXTRA_FACTORS}
    bad = set(keys) - set(extra)
    if bad:
        raise SystemExit(f"unknown extra factor(s): {sorted(bad)}; choose from {sorted(extra)}")
    FACTORS = FACTORS + [extra[k] for k in keys if k not in KEYS]
    KEYS = [f.key for f in FACTORS]
    scar_transfer.FACTORS = FACTORS
    OUT = OUT.with_name(OUT.name + "_plus_" + "_".join(keys))
    print(f"added {keys}: {len(FACTORS)} factors, writing {OUT}")


def load_scheme() -> dict:
    scheme = json.loads((paths.OUT / "class_scheme.json").read_text(encoding="utf-8"))
    extra = paths.OUT / "class_scheme_extra.json"
    if extra.exists():
        scheme |= json.loads(extra.read_text(encoding="utf-8"))
    return scheme


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scheme = load_scheme()
    rng = np.random.default_rng(SEED)
    bg = background()
    isro = isro_points()
    rows = []

    # --- test 1: time
    early, late = isro[isro.year < 2023], isro[isro.year == 2023]
    for name, tr, te in (("2014+2017 -> 2023", early, late), ("2023 -> 2014+2017", late, early)):
        te2 = drop_near(te, tr)
        print(f"{name}: train {len(tr):,}, test {len(te2):,} ({len(te) - len(te2):,} within {DEDUP_M:.0f} m dropped)")
        rows += score_rows(Fit(bg, tr, scheme, rng), te2, bg, test="time", split=name)

    # --- test 2: space (10 km blocks)
    def block(df):
        return np.floor(df.x / BLOCK_M).astype(np.int64) * 100003 + np.floor(df.y / BLOCK_M).astype(np.int64)
    ub = np.unique(np.r_[block(bg), block(isro)])
    fold_of = dict(zip(ub, rng.permutation(len(ub)) % N_FOLDS))
    bf, pf = block(bg).map(fold_of).values, block(isro).map(fold_of).values
    for k in range(N_FOLDS):
        fit = Fit(bg[bf != k], isro[pf != k], scheme, rng)
        rows += score_rows(fit, isro[pf == k], bg[bf == k], test="space", split=f"fold {k + 1}")

    # --- final fit on every ISRO landslide; test 3: independent sets
    fit = Fit(bg, isro, scheme, rng)
    for s, df in ext_points().items():
        rows += score_rows(fit, df, bg, test="independent", split=s)
    nep_cells, nep_scars = (add_no_fit(d) for d in nepal_samples(scheme))
    rows += score_rows(fit, nep_scars, nep_cells, test="independent", split="nepal_scars (vs Nepal AOI)")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "isro_auc_all.csv", index=False)
    summ = (res.assign(split=np.where(res.test == "space", "10 km block CV (mean of 5)", res.split))
               .groupby(["test", "split", "model"], sort=False)
               .agg(n=("n", "sum"), auc=("auc", "mean"), auc_sd=("auc", "std")).round(3).reset_index())
    summ.to_csv(OUT / "isro_auc.csv", index=False)
    print(summ.pivot_table(index="model", columns="split", values="auc", sort=False).round(3).to_string())

    # --- FR table, maps, zone capture
    tab = []
    for f in FACTORS:
        lab = scheme[f.key].get("labels") or []
        for c, v in fit.lut[f.key].items():
            tab.append(dict(factor=f.key, factor_title=f.title, **{"class": c},
                            label=lab[c - 1] if c - 1 < len(lab) else f"class {c}",
                            area_pct=round(100 * float((bg[f.key] == c).mean()), 2),
                            n_isro=int((isro[f.key] == c).sum()), FR=round(v, 3), FRn=round(fit.lutn[f.key][c], 3)))
    pd.DataFrame(tab).to_csv(OUT / "fr_class_table_isro.csv", index=False)
    bg_lsi = lsi_of(bg, fit.lutn)
    meta = write_maps(fit, bg_lsi)
    if ML_RES == 30:
        meta |= write_ml_30m(fit, bg)
        cap = zone_capture({"isro_2014+2017": isro[isro.year < 2023], "isro_2023": isro[isro.year == 2023],
                            **ext_points()})
        cap.to_csv(OUT / "zone_capture_240m_vs_30m.csv", index=False)
        print(cap.pivot_table(index=["set", "model"], columns="res", values="high_vhigh_pct",
                              sort=False).to_string())
        pcap = polygon_capture(isro_polygons())
        pcap.to_csv(OUT / "polygon_capture_240m_vs_30m.csv", index=False)
        print(pcap.to_string(index=False))
    zt = pd.DataFrame({"zone": ZONES})
    zt["area_pct"] = [100 * float(np.mean(np.digitize(bg_lsi, meta["fr_jenks"]) + 1 == z)) for z in range(1, 6)]
    for s, df in {"isro_in_sample": isro, **ext_points()}.items():
        zz = np.digitize(lsi_of(df, fit.lutn), meta["fr_jenks"]) + 1
        zt[f"{s}_pct"] = [100 * float(np.mean(zz == z)) for z in range(1, 6)]
    zt.round(1).to_csv(OUT / "zone_summary.csv", index=False)
    print(zt.round(1).to_string(index=False))
    imp = {k: dict(zip(KEYS, map(float, m.feature_importances_)))
           for k, m in fit.ml.items() if hasattr(m, "feature_importances_")}
    (OUT / "isro_results.json").write_text(json.dumps(
        {"n_isro": isro.year.value_counts().sort_index().to_dict(), "n_background": len(bg),
         "importance": imp, **meta}, indent=2, default=int), encoding="utf-8")
    top = pd.DataFrame(tab).query("n_isro >= 50").sort_values("FR", ascending=False).head(12)
    print(top[["factor", "label", "area_pct", "n_isro", "FR"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", nargs="+", default=[], help="factor keys to leave out, e.g. faults_dist")
    ap.add_argument("--add", nargs="+", default=[],
                    help="candidate factors from extra_factors, e.g. aspect plan_curv rx1day")
    ap.add_argument("--ml-res", type=int, choices=[240, 30], default=240,
                    help="30 also writes full-resolution ML maps (slower) and a zone-capture check")
    a = ap.parse_args()
    ML_RES = a.ml_res
    if a.drop:
        drop_factors(a.drop)
    if a.add:
        add_factors(a.add)
    main()
