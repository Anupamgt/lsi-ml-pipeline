"""Post-process the lsi_pipeline run: maps for RF / LR / XGB and independent checks.

``run_pipeline.py`` maps only the RF model. Here every saved model scores the same 240 m
grid; zones use the pipeline's convention (5 quantile classes of probability). Extra checks:

  * capture: share of inventory landslides in High + Very high zones per model
  * external: AUC on the 12,356 Far-West Nepal mapped scars vs random AOI cells (features
    built from the continuous rasters with the Uttarakhand class scheme + FR table)

Writes ``results/uttarakhand_<tag>/metrics_summary.json`` and ``<model>_zones_240m.tif``.
"""

from __future__ import annotations

import argparse
import json
import re

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin, rowcol

import lsi_pipeline.config as cfg
import lsi_pipeline.feature_registry as reg
from uttarakhand import paths
from uttarakhand.classify import FACTORS, apply_scheme
from uttarakhand.fr import auc, sample

MODELS = {"rf": "rf_model.pkl", "lr": "lr_model.pkl", "xgb": "xgb_model.pkl"}
ZONES = ["Very low", "Low", "Moderate", "High", "Very high"]
STEP = 240.0


def fr_lookup(tab: pd.DataFrame) -> dict[str, dict[int, float]]:
    return {f: dict(zip(g["class"].astype(int), g.FR.astype(float))) for f, g in tab.groupby("factor")}


def features_from_classes(cls: dict[str, np.ndarray], fr: dict) -> np.ndarray:
    cols = []
    for spec in reg.FEATURE_SPECS:
        c = cls[spec.fr_table_key]
        cols.append(np.array([fr[spec.fr_table_key].get(int(k), np.nan) for k in c]))
    return np.column_stack(cols)


def classes_from_continuous(x, y, scheme) -> dict[str, np.ndarray]:
    out = {}
    for f in FACTORS:
        v = sample(paths.CONT_DIR / f"{f.source}.tif", x, y).astype("float32")
        nd = -9999.0
        v[v == nd] = np.nan
        out[f.key] = apply_scheme(f, v, scheme[f.key])
    return out


def classes_from_rasters(x, y) -> dict[str, np.ndarray]:
    return {f.key: sample(paths.CLASS_DIR / f.raster, x, y) for f in FACTORS}


def parse_report(txt: str) -> dict[str, dict[str, float]]:
    out, cur = {}, None
    for line in txt.splitlines():
        if "RANDOM FOREST" in line:
            cur = "rf"
        elif "LOGISTIC REGRESSION" in line:
            cur = "lr"
        elif "XGBOOST" in line:
            cur = "xgb"
        m = re.search(r"LOOCV AUC.*?:\s*([0-9.]+)", line)
        if cur and m:
            out.setdefault(cur, {})["loocv_auc"] = float(m.group(1))
        m = re.search(r"5-Fold CV AUC.*?:\s*([0-9.]+)\s*±\s*([0-9.]+)", line)
        if cur and m:
            out.setdefault(cur, {}).update(kfold_auc=float(m.group(1)), kfold_sd=float(m.group(2)))
    return out


def main(tag: str) -> None:
    res_dir = paths.REPO / "results" / f"uttarakhand_{tag}"
    fr_dir = paths.OUT / f"fr_{tag}"
    tab = pd.read_csv(fr_dir / "fr_class_table_17factor.csv")
    fr = fr_lookup(tab)
    scheme = json.loads((paths.OUT / "class_scheme.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(paths.OUT / f"ml_{tag}" / "uttarakhand_grid.csv")
    feat_cols = list(cfg.FEATURE_COLUMNS)
    scaler = joblib.load(res_dir / "scaler.pkl")
    summary = parse_report((res_dir / "model_metrics_report.txt").read_text(encoding="utf-8"))

    pts = gpd.read_file(fr_dir / "landslide_points.gpkg")
    px, py = pts.geometry.x.values, pts.geometry.y.values
    Xp = features_from_classes(classes_from_rasters(px, py), fr)
    test = (pts.split == "test").values

    nep = paths.INV_DIR / "FarWestNepal_validation.gpkg"
    have_nep = nep.exists()
    if have_nep:
        ls = gpd.read_file(nep, layer="landslides")
        aoi = gpd.read_file(nep, layer="aoi").union_all()
        rng = np.random.default_rng(7)
        minx, miny, maxx, maxy = aoi.bounds
        rnd = []
        while len(rnd) < 20000:
            ax_, ay_ = rng.uniform(minx, maxx, 40000), rng.uniform(miny, maxy, 40000)
            ok = gpd.GeoSeries(gpd.points_from_xy(ax_, ay_), crs=paths.CRS).within(aoi).values
            rnd.extend(zip(ax_[ok], ay_[ok]))
        rnd = np.array(rnd[:20000])
        Xn_pos = features_from_classes(classes_from_continuous(ls.geometry.x.values, ls.geometry.y.values, scheme), fr)
        Xn_neg = features_from_classes(classes_from_continuous(rnd[:, 0], rnd[:, 1], scheme), fr)

    L, B, R, T = paths.BOUNDS
    w, h = int((R - L) / STEP), int((T - B) / STEP)
    rr, cc = rowcol(from_origin(L, T, STEP, STEP), grid.x.values, grid.y.values)
    rr, cc = np.asarray(rr), np.asarray(cc)
    Xg = scaler.transform(grid[feat_cols].values)
    for key, fn in MODELS.items():
        mp = res_dir / fn
        if not mp.exists():
            continue
        model = joblib.load(mp)
        pg = model.predict_proba(Xg)[:, 1]
        edges = np.quantile(pg, [0.2, 0.4, 0.6, 0.8])
        zg = np.digitize(pg, edges) + 1
        arr = np.zeros((h, w), "uint8")
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        arr[rr[ok], cc[ok]] = zg[ok]
        with rasterio.open(res_dir.parent.parent / "outputs_uttarakhand" / f"ml_{tag}" / f"{key}_zones_240m.tif",
                           "w", driver="GTiff", dtype="uint8", count=1, width=w, height=h,
                           crs=paths.CRS, transform=from_origin(L, T, STEP, STEP), nodata=0,
                           compress="deflate") as d:
            d.write(arr, 1)
        okp = np.isfinite(Xp).all(1)
        pp = np.full(len(Xp), np.nan)
        pp[okp] = model.predict_proba(scaler.transform(Xp[okp]))[:, 1]
        zp = np.digitize(pp, edges) + 1
        s = summary.setdefault(key, {})
        s["zone_capture_all"] = {z: int(np.sum(zp == i + 1)) for i, z in enumerate(ZONES)}
        s["high_vhigh_pct_all"] = float(100 * np.mean(zp[okp] >= 4))
        s["high_vhigh_pct_test"] = float(100 * np.mean(zp[okp & test] >= 4))
        s["auc_test_vs_grid"] = auc(pp[test & okp], pg[np.random.default_rng(1).choice(len(pg), 200000)])
        if have_nep:
            def prob(X):
                o = np.isfinite(X).all(1)
                p = np.full(len(X), np.nan)
                p[o] = model.predict_proba(scaler.transform(X[o]))[:, 1]
                return p
            pn, pr = prob(Xn_pos), prob(Xn_neg)
            s["auc_external_nepal"] = auc(pn, pr)
            s["nepal_high_vhigh_pct"] = float(100 * np.nanmean(np.digitize(pn[np.isfinite(pn)], edges) + 1 >= 4))
        print(key, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
    (res_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="primary")
    main(ap.parse_args().tag)
