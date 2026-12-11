"""Open landslide inventory for Uttarakhand.

Sources (all open, no login):
  * NASA Global Landslide Catalog export (already in the repo), points inside the state
    outline. News-reported; ``location_accuracy`` 1-50 km.
  * OpenStreetMap features tagged ``natural=landslide`` / ``hazard=landslide`` from the
    Geofabrik India northern-zone extract (ODbL). Mapped on imagery, usually < 100 m error.

NASA COOLR feature services were unreachable on 2026-12-07; add them here if they return.

Points closer than ``DEDUP_M`` are merged, keeping the most precise record.
Output: ``Uttarakhand_Points_UTM.gpkg`` (EPSG:32644), one point per landslide, with
source, accuracy_m, date, trigger and a ``split`` column (70 % train / 30 % test,
stratified by source, seed 42) used by the FR analysis.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from uttarakhand import paths

GLC_CSV = paths.REPO / "final_maps" / "Global_Landslide_Catalog_Export_rows.csv"
DEDUP_M = 250.0
TEST_FRACTION = 0.30
SEED = 42

ACCURACY_M = {"exact": 0.0, "1km": 1000.0, "5km": 5000.0, "10km": 10000.0,
              "25km": 25000.0, "50km": 50000.0, "100km": 100000.0}


def load_glc(state: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    df = pd.read_csv(GLC_CSV)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
    gdf = gdf.to_crs(paths.CRS)
    # Only points inside the outline: two records tagged "Uttarakhand" sit just over the
    # border in Uttar Pradesh, where every factor raster is masked (class 0).
    gdf = gdf[gdf.within(state.union_all())].copy()
    out = gpd.GeoDataFrame({
        "source": "nasa_glc",
        "source_id": gdf.event_id.astype(str),
        "date": pd.to_datetime(gdf.event_date, errors="coerce", format="mixed").dt.date.astype(str),
        "trigger": gdf.landslide_trigger.astype(str),
        "accuracy_m": gdf.location_accuracy.map(ACCURACY_M).fillna(np.nan),
        "title": gdf.event_title.astype(str),
    }, geometry=gdf.geometry, crs=paths.CRS)
    return out


def _ogr_extract(layer: str, where: str, dest: Path) -> gpd.GeoDataFrame | None:
    """Pull one OSM layer from the PBF with QGIS's ogr2ogr (SQLite dialect filter)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    w, s, e, n = 77.4, 28.6, 81.2, 31.6
    for i, pbf in enumerate(p for p in paths.OSM_PBFS if p.is_file()):
        cmd = [paths.gdal_exe("ogr2ogr"), "-f", "GPKG", *(["-append"] if i else []), str(dest),
               str(pbf), layer, "-spat", str(w), str(s), str(e), str(n), "-where", where,
               "-nln", layer]
        r = subprocess.run(cmd, capture_output=True, text=True, env=paths.tool_env())
        if r.returncode:
            raise RuntimeError(f"ogr2ogr {layer} failed:\n{r.stderr[-2000:]}")
    if not dest.exists():
        return None
    g = gpd.read_file(dest)
    return g if len(g) else None


def load_osm(state: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not any(p.is_file() for p in paths.OSM_PBFS):
        print("OSM extracts missing; skipping OSM landslides")
        return gpd.GeoDataFrame(columns=["source", "geometry"], geometry="geometry", crs=paths.CRS)
    # GDAL's osmconf.ini promotes ``natural`` to a column on multipolygons only;
    # elsewhere it stays inside other_tags.
    tag_where = ("other_tags LIKE '%\"natural\"=>\"landslide\"%' "
                 "OR other_tags LIKE '%\"hazard\"=>\"landslide\"%' "
                 "OR other_tags LIKE '%\"landslide\"=>%'")
    wheres = {"points": tag_where, "lines": tag_where,
              "multipolygons": f"natural = 'landslide' OR {tag_where}"}
    parts = []
    for layer, where in wheres.items():
        g = _ogr_extract(layer, where, paths.WORK / f"osm_landslides_{layer}.gpkg")
        if g is None:
            continue
        g = g.to_crs(paths.CRS)
        # polygons/lines -> a point on the feature (the scar), not the bbox centre
        g["geometry"] = g.geometry.representative_point()
        idcol = "osm_id" if "osm_id" in g else ("osm_way_id" if "osm_way_id" in g else None)
        parts.append(gpd.GeoDataFrame({
            "source": f"osm_{layer}",
            "source_id": g[idcol].astype(str) if idcol else "",
            "date": "",
            "trigger": "",
            "accuracy_m": 100.0,
            "title": g.get("name", pd.Series([""] * len(g))).astype(str),
        }, geometry=g.geometry, crs=paths.CRS))
    if not parts:
        return gpd.GeoDataFrame(columns=["source", "geometry"], geometry="geometry", crs=paths.CRS)
    osm = pd.concat(parts, ignore_index=True)
    return osm[osm.within(state.union_all())].copy()


def dedup(gdf: gpd.GeoDataFrame, radius: float = DEDUP_M) -> gpd.GeoDataFrame:
    """Greedy merge: keep the most precise point, drop others within ``radius``."""
    gdf = gdf.sort_values("accuracy_m", na_position="last").reset_index(drop=True)
    xy = np.c_[gdf.geometry.x, gdf.geometry.y]
    keep = np.ones(len(gdf), bool)
    for i in range(len(gdf)):
        if not keep[i]:
            continue
        d = np.hypot(*(xy[i + 1:] - xy[i]).T)
        keep[i + 1:][d < radius] = False
    return gdf[keep].reset_index(drop=True)


NEPAL_DIR = (Path.home() / ".cache" / "lsi_vlm" / "inventories" / "far_western_nepal"
             / "LandslideInventory_FarWesternNepal")
NEPAL_GPKG = paths.INV_DIR / "FarWestNepal_validation.gpkg"


def export_nepal_validation() -> None:
    """External test set: Muñoz-Torrero Manchado et al. 2020 (Zenodo 10.5281/zenodo.4290100,
    CC BY 4.0), Google-Earth-mapped scars just east of the Kali river, clipped to the grid.
    Never used for training; scores how well Uttarakhand-trained maps transfer to mapped scars."""
    from shapely.geometry import box

    pts_shp = NEPAL_DIR / "LandslideInventory_FarWesternNepal_Points.shp"
    if not pts_shp.is_file():
        print(f"Far-West Nepal inventory not cached ({pts_shp}); skipping external validation")
        return
    L, B, R, T = paths.BOUNDS
    inner = box(L + 3000, B + 3000, R - 3000, T - 3000)
    pts = gpd.read_file(pts_shp).to_crs(paths.CRS)
    pts = pts[pts.within(inner)][["OBJECTID", "area_sqm", "geometry"]]
    aoi = gpd.read_file(NEPAL_DIR / "LandslideInventory_FarWesternNepal_AOI.shp").to_crs(paths.CRS)
    aoi = gpd.GeoDataFrame(geometry=[aoi.union_all().intersection(inner)], crs=paths.CRS)
    pts.to_file(NEPAL_GPKG, layer="landslides", driver="GPKG")
    aoi.to_file(NEPAL_GPKG, layer="aoi", driver="GPKG")
    print(f"Far-West Nepal validation: {len(pts):,} mapped landslides, "
          f"AOI {aoi.area.sum() / 1e6:,.0f} km2 inside the grid")


def main() -> None:
    paths.ensure_dirs()
    state = gpd.read_file(paths.BOUNDARY_GPKG)
    glc = load_glc(state)
    osm = load_osm(state)
    allpts = pd.concat([glc, osm], ignore_index=True)
    allpts = gpd.GeoDataFrame(allpts, geometry="geometry", crs=paths.CRS)
    n_raw = len(allpts)
    inv = dedup(allpts)
    rng = np.random.default_rng(SEED)
    inv["split"] = "train"
    for _, idx in inv.groupby("source").groups.items():
        idx = np.array(list(idx))
        n_test = int(round(TEST_FRACTION * len(idx)))
        inv.loc[rng.choice(idx, n_test, replace=False), "split"] = "test"
    inv["ls_id"] = np.arange(1, len(inv) + 1)
    inv.to_file(paths.INVENTORY_GPKG, driver="GPKG")
    print(f"raw {n_raw} -> {len(inv)} after {DEDUP_M:.0f} m dedup")
    print(inv.groupby(["source", "split"]).size().unstack(fill_value=0))
    print("GLC accuracy:", glc.accuracy_m.value_counts(dropna=False).sort_index().to_dict())
    export_nepal_validation()


if __name__ == "__main__":
    main()
