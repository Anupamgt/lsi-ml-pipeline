"""Numbers and derived layers for the supervisor-dashboard QGIS maps (project Python).

    python -m uttarakhand.dashboard_prep

Reads the existing rasters, inventories and result tables, and writes to
``outputs_uttarakhand/dashboard_maps/`` (gitignored): ``stats.json`` (zone areas, share of each
inventory per zone, class area and FR), ``zone_shift.tif`` (ISRO-trained minus news-trained FR
zone) and ``regions.gpkg`` (the three hold-out regions). Nothing existing is changed.
Then render with ``uttarakhand/qgis_dashboard_maps.py``.
"""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from uttarakhand import paths
from uttarakhand.isro_region_holdout import REGIONS

OUT = paths.OUT / "dashboard_maps"
X21 = paths.OUT / "isro_trained_plus_aspect_plan_curv_profile_curv_local_relief"
ZONES = {
    "fr_news17": paths.OUT / "fr_primary" / "LSI_zones_5.tif",
    "fr_isro17": paths.OUT / "isro_trained" / "LSI_zones_5.tif",
    "fr_isro21": X21 / "LSI_zones_5.tif",
    "xgb_isro21": X21 / "xgb_zones_30m.tif",
    "rf_isro21": X21 / "rf_zones_30m.tif",
    "aizawl_fr17": paths.REPO / "final_maps" / "sonker_17" / "LSI_FR17_zones_30m.tif",
}


def shares(v) -> list[float]:
    n = np.bincount(np.asarray(v, dtype=int), minlength=6)[1:6]
    return [round(100 * float(x) / n.sum(), 2) for x in n]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ext = gpd.read_file(paths.OUT / "inventory" / "external_inventories.gpkg", layer="landslides")
    ext["geometry"] = ext.geometry.representative_point()
    pts = {
        "isro_all": ext[ext["set"].str.startswith("nrsc")],
        "gsi": ext[ext["set"] == "gsi_field"],
        "glc79": gpd.read_file(paths.OUT / "fr_primary" / "landslide_points.gpkg").to_crs(paths.CRS),
    }
    stats = {"zones": {}, "n": {k: len(v) for k, v in pts.items()}}
    keep = {}
    for key, tif in ZONES.items():
        with rasterio.open(tif) as s:
            a = s.read(1)
            valid = (a >= 1) & (a <= 5)
            z = {"area_pct": shares(a[valid]), "km2": round(float(valid.sum()) * abs(s.res[0] * s.res[1]) / 1e6)}
            use = pts if key != "aizawl_fr17" else {
                "glc22": gpd.read_file(paths.REPO / "final_maps" / "Aizawl_Points_UTM.gpkg").to_crs(s.crs)}
            for name, g in use.items():
                v = np.array([x[0] for x in s.sample([(p.x, p.y) for p in g.geometry])])
                ok = (v >= 1) & (v <= 5)
                z[name] = {"n_on_map": int(ok.sum()), "pct": shares(v[ok])}
            stats["zones"][key] = z
            if key in ("fr_news17", "fr_isro17"):
                keep[key] = (np.where(valid, a, 0).astype("int8"), s.profile)
    a, prof = keep["fr_news17"]
    b, prof_b = keep["fr_isro17"]
    assert prof["transform"] == prof_b["transform"] and a.shape == b.shape
    both = (a > 0) & (b > 0)
    d = np.where(both, np.clip(b - a, -2, 2) + 3, 0).astype("uint8")
    stats["zone_shift_area_pct"] = shares(d[both])
    prof.update(dtype="uint8", nodata=0, count=1, compress="deflate")
    with rasterio.open(OUT / "zone_shift.tif", "w", **prof) as dst:
        dst.write(d, 1)

    dist = gpd.read_file(paths.DISTRICTS_GPKG)
    lut = {name: r for r, names in REGIONS.items() for name in names}
    dist["region"] = dist.district.map(lut)
    assert dist.region.notna().all(), dist[dist.region.isna()].district.tolist()
    dist.dissolve("region").reset_index()[["region", "geometry"]].to_file(OUT / "regions.gpkg", driver="GPKG")

    fr = pd.read_csv(X21 / "fr_class_table_isro.csv")
    stats["fr"] = {f: {int(r["class"]): [r.area_pct, r.n_isro, r.FR] for _, r in g.iterrows()}
                   for f, g in fr.groupby("factor")}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "fr"}, indent=1))


if __name__ == "__main__":
    main()
