"""Compare our susceptibility maps with GSI's National Landslide Susceptibility Map (NLSM).

The NLSM (1:50,000, classes Low / Moderate / High) is shown on GSI Bhusanket and can be
downloaded from GSI Bhukosh after a free sign-in. Put the downloaded file (polygons or a
raster) anywhere and pass it:

    python -m uttarakhand.validate_gsi <nlsm file> [--field <class field>]

Polygons: the class field is read as text or number (Low/Moderate/High or 1/2/3).
Rasters: values 1/2/3 = Low/Moderate/High.

Outputs (``outputs_uttarakhand/validation/gsi/``), for each of our maps:
  * agreement table: our 5 zones vs GSI's 3 classes (share of area);
  * AUC of our continuous score at GSI "High" cells vs the rest, and Spearman rho;
  * share of the ISRO-mapped landslides in each GSI class (how good GSI's map is on them).
GSI data stay outside git (GSI terms); only these summary tables are written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from scipy.stats import spearmanr

from uttarakhand import paths
from uttarakhand.fr import ZONES, auc, sample

STRIDE = 6  # compare on a 180 m lattice
OUT = paths.OUT / "validation" / "gsi"
NAMES = {"low": 1, "moderate": 2, "medium": 2, "high": 3, "1": 1, "2": 2, "3": 3}
MAPS = {
    "FR, GLC ≤ 5 km": ("fr_primary/LSI_FRn_sum.tif", "fr_primary/LSI_zones_5.tif"),
    "FR, Nepal-scar-trained": ("scar_transfer/LSI_FRn_sum.tif", "scar_transfer/LSI_zones_5.tif"),
    "FR, ISRO-trained": ("isro_trained/LSI_FRn_sum.tif", "isro_trained/LSI_zones_5.tif"),
    "XGB, ISRO-trained": ("isro_trained/xgb_prob_240m.tif", "isro_trained/xgb_zones_240m.tif"),
    "XGB, GLC ≤ 5 km": ("ml_primary/xgb_prob_240m.tif", "ml_primary/xgb_zones_240m.tif"),
}


def lattice():
    with rasterio.open(paths.MASK_TIF) as m:
        shp = (m.height // STRIDE, m.width // STRIDE)
        inside = m.read(1, out_shape=shp, resampling=Resampling.nearest) == 1
        tr = m.transform * m.transform.scale(m.width / shp[1], m.height / shp[0])
    return shp, tr, inside


def gsi_classes(src: Path, field: str | None, shp, tr) -> np.ndarray:
    if src.suffix.lower() in (".tif", ".tiff", ".img"):
        out = np.zeros(shp, "uint8")
        with rasterio.open(src) as s:
            reproject(rasterio.band(s, 1), out, dst_transform=tr, dst_crs=paths.CRS,
                      resampling=Resampling.nearest)
        out[(out < 1) | (out > 3)] = 0
        return out
    g = gpd.read_file(src).to_crs(paths.CRS)
    if field is None:
        field = next(c for c in g.columns if any(k in c.lower() for k in ("class", "zone", "suscep", "lsz")))
    cls = g[field].astype(str).str.strip().str.lower().map(lambda v: next(
        (n for k, n in NAMES.items() if v.startswith(k)), 0))
    print(f"GSI field '{field}':", g[field].value_counts().to_dict())
    return rasterize(((geom, int(c)) for geom, c in zip(g.geometry, cls) if c), out_shape=shp,
                     transform=tr, fill=0, dtype="uint8")


def read_on(tif: Path, shp, tr) -> np.ndarray:
    out = np.full(shp, np.nan, "float32")
    with rasterio.open(tif) as s:
        reproject(rasterio.band(s, 1), out, src_nodata=s.nodata, dst_nodata=np.nan,
                  dst_transform=tr, dst_crs=paths.CRS, resampling=Resampling.nearest)
    return out


def main(src: Path, field: str | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shp, tr, inside = lattice()
    gsi = gsi_classes(src, field, shp, tr)
    cov = inside & (gsi > 0)
    print(f"GSI covers {100 * cov.sum() / inside.sum():.1f}% of the state")
    rows, tabs = [], []
    for name, (score_f, zone_f) in MAPS.items():
        sf, zf = paths.OUT / score_f, paths.OUT / zone_f
        if not (sf.exists() and zf.exists()):
            continue
        sc, zn = read_on(sf, shp, tr), read_on(zf, shp, tr)
        ok = cov & np.isfinite(sc) & (sc > -9998) & (zn >= 1) & (zn <= 5)
        g, s, z = gsi[ok], sc[ok], zn[ok].astype(int)
        rho = spearmanr(s, g).statistic
        rows.append({"map": name, "cells": int(ok.sum()), "spearman_rho": round(float(rho), 3),
                     "auc_gsi_high_vs_rest": round(auc(s[g == 3], s[g < 3]), 3),
                     "our_vhigh_in_gsi_high_pct": round(100 * float(np.mean(g[z == 5] == 3)), 1),
                     "gsi_high_in_our_high_vhigh_pct": round(100 * float(np.mean(z[g == 3] >= 4)), 1)})
        t = pd.crosstab(pd.Categorical(z, range(1, 6)).rename_categories(ZONES),
                        pd.Categorical(g, [1, 2, 3]).rename_categories(["GSI Low", "GSI Moderate", "GSI High"]),
                        normalize=True, dropna=False) * 100
        tabs.append(t.round(2).assign(map=name))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "gsi_agreement.csv", index=False)
    pd.concat(tabs).to_csv(OUT / "gsi_crosstab_pct_area.csv")
    print(res.to_string(index=False))

    # how GSI's own map does on the ISRO-mapped landslides
    ext = gpd.read_file(paths.INV_DIR / "external_inventories.gpkg", layer="landslides").to_crs(paths.CRS)
    ext = ext[ext["set"].str.startswith("nrsc_")]
    ext = ext.loc[~ext.geometry.to_wkb().duplicated()]
    r, c = rasterio.transform.rowcol(tr, ext.geometry.x.values, ext.geometry.y.values)
    r, c = np.asarray(r), np.asarray(c)
    okp = (r >= 0) & (r < shp[0]) & (c >= 0) & (c < shp[1])
    gp = gsi[r[okp], c[okp]]
    gp = gp[gp > 0]
    area = np.bincount(gsi[cov], minlength=4)[1:] / cov.sum()
    pts = np.bincount(gp, minlength=4)[1:] / max(len(gp), 1)
    isro = pd.DataFrame({"gsi_class": ["Low", "Moderate", "High"], "area_pct": 100 * area,
                         "isro_landslides_pct": 100 * pts, "FR": pts / area}).round(2)
    isro.to_csv(OUT / "gsi_on_isro_landslides.csv", index=False)
    print(f"ISRO landslides inside GSI coverage: {len(gp):,}")
    print(isro.to_string(index=False))
    (OUT / "summary.json").write_text(json.dumps(
        {"source": str(src), "coverage_pct_of_state": round(100 * cov.sum() / inside.sum(), 1)},
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--field")
    a = ap.parse_args()
    main(a.src, a.field)
