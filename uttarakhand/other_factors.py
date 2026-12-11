"""Non-terrain factors on the 30 m grid (``outputs_uttarakhand/continuous``).

| factor        | source                                              | how                                  |
|---------------|-----------------------------------------------------|--------------------------------------|
| rainfall_mm   | CHIRPS v2.0 annual 1991-2020 (B4 builder, 90 m)     | bilinear to 30 m                     |
| eq_idw_mag    | USGS FDSN catalogue, M >= 4, 1970-2025              | IDW (p=2) of magnitude, 900 m -> 30 m|
| dist_faults_m | GEM Global Active Faults (B4, 90 m)                 | bilinear to 30 m                     |
| bouguer_mgal  | GGMplus gravity disturbance (Hirt et al. 2013)      | dg - 0.1119 * h (simple Bouguer)     |
| dist_roads_m  | OSM highways, Geofabrik northern-zone extract       | rasterise + Euclidean distance       |
| lulc_class    | ESA WorldCover 2021 fractions (B4, 90 m)            | dominant class; residual = snow/ice  |
| ndvi          | Sentinel-2 L2A dry-season median (B4, 90 m)         | bilinear to 30 m                     |
| soil_texture  | ISRIC SoilGrids 250 m clay/sand/silt (B4, 90 m)     | USDA texture -> 5 groups             |
| geology_glim  | GLiM (Hartmann & Moosdorf 2012), 5 deg tiles        | rasterise first-level lithology code |
"""

from __future__ import annotations

import os
import json
import subprocess
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from uttarakhand import paths
from uttarakhand.terrain import distance_to_mask

B4 = paths.DATA / "b4"
C = paths.CONT_DIR

LULC_CLASSES = {1: "Water / wetland", 2: "Snow / ice", 3: "Built-up", 4: "Barren / sparse",
                5: "Agriculture", 6: "Forest", 7: "Shrub / grassland"}
SOIL_CLASSES = {1: "Coarse loam (sand >= 45%)", 2: "Medium loam", 3: "Fine loam (clay 25-40%)", 4: "Clayey (clay >= 40%)", 5: "Rock / ice (no soil)"}
GLIM_CODES = {"su": 1, "ss": 2, "sm": 3, "sc": 4, "pa": 5, "pi": 6, "pb": 7, "va": 8,
              "vi": 9, "vb": 10, "mt": 11, "ig": 12, "py": 13, "ev": 14, "wb": 15, "nd": 16}
GLIM_NAMES = {1: "Unconsolidated sediments", 2: "Siliciclastic sedimentary", 3: "Mixed sedimentary",
              4: "Carbonate sedimentary", 5: "Acid plutonic", 6: "Intermediate plutonic",
              7: "Basic plutonic", 8: "Acid volcanic", 9: "Intermediate volcanic",
              10: "Basic volcanic", 11: "Metamorphic", 12: "Ice and glaciers", 13: "Pyroclastics",
              14: "Evaporites", 15: "Water bodies", 16: "No data"}
ROAD_TYPES = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
              "residential", "service", "motorway_link", "trunk_link", "primary_link",
              "secondary_link", "tertiary_link", "living_street", "road")


# ----------------------------------------------------------------------------- io helpers
def profile(dtype="float32", nodata=-9999.0) -> dict:
    g = paths.grid()
    return dict(driver="GTiff", dtype=dtype, count=1, width=g.width, height=g.height, crs=g.crs,
                transform=g.transform, nodata=nodata, compress="deflate", tiled=True,
                BIGTIFF="YES", **({"predictor": 3} if dtype == "float32" else {}))


def write(name: str, arr: np.ndarray, dtype="float32", nodata=-9999.0) -> Path:
    out = C / f"{name}.tif"
    a = np.where(np.isfinite(arr), arr, nodata) if dtype == "float32" else arr
    with rasterio.open(out, "w", **profile(dtype, nodata)) as dst:
        dst.write(a.astype(dtype), 1)
    return out


def to_grid(src: str | Path, band: int = 1, resampling=Resampling.bilinear) -> np.ndarray:
    g = paths.grid()
    with rasterio.open(src) as s:
        with WarpedVRT(s, crs=g.crs, transform=g.transform, width=g.width, height=g.height,
                       resampling=resampling, src_nodata=s.nodata, nodata=np.nan,
                       dtype="float32") as vrt:
            return vrt.read(band)


def b4_band(builder: str, name: str, resampling=Resampling.bilinear) -> np.ndarray:
    tif = B4 / f"b4_{builder}_90m.tif"
    with rasterio.open(tif) as s:
        idx = list(s.descriptions).index(name) + 1
    return to_grid(tif, idx, resampling)


# ----------------------------------------------------------------------------- factors
def rainfall_faults_ndvi() -> None:
    for builder, band, out in (("rainfall", "rainfall_mm", "rainfall_mm"),
                               ("faults", "dist_faults_m", "dist_faults_m")):
        if not (C / f"{out}.tif").exists() and (B4 / f"b4_{builder}_90m.tif").exists():
            write(out, b4_band(builder, band))
            print("wrote", out)


NDVI_NONVEG_ELEV_M = 4500.0


def ndvi() -> None:
    """Sentinel-2 median NDVI with its gaps filled (Nov-Feb, or ``LSI_NDVI_SEASON``).

    The dry-season window used for Aizawl falls in the Himalayan winter here: the L2A scene
    classification masks snow and the long terrain shadows, leaving ~37 % of the state
    without a valid pixel (91 % above 4,000 m, 22 % of forest). Gaps on snow/ice or barren
    land cover, or above 4,500 m, are non-vegetated and get NDVI 0; other gaps (shadow,
    cloud) take the nearest valid pixel. ``work/ndvi_fill_90m.tif`` records which cells were
    filled (1 = non-vegetated rule, 2 = nearest valid).
    """
    out = C / "ndvi.tif"
    season = os.environ.get("LSI_NDVI_SEASON", "")
    if season:
        # ndvi_season.py: per-tile full-scene median for another window (e.g. premonsoon)
        src = paths.WORK / f"ndvi_median_90m_{season}.tif"
        if not src.exists():
            raise SystemExit(f"LSI_NDVI_SEASON={season} but {src} is missing; run uttarakhand.ndvi_season")
    else:
        # ndvi_patch.py's median adds full scenes for tiles the builder only saw as slivers
        src = paths.WORK / "ndvi_median_90m.tif"
        if not src.exists():
            src = B4 / "b4_ndvi_90m.tif"
    lulc90 = paths.WORK / "lulc_90m.tif"
    if out.exists() or not src.exists() or not lulc90.exists():
        return
    from scipy.ndimage import distance_transform_edt

    with rasterio.open(src) as s:
        band = list(s.descriptions).index("ndvi") + 1 if "ndvi" in s.descriptions else 1
        a = s.read(band).astype("float32")
        prof = s.profile | dict(count=1, dtype="float32", nodata=np.nan, compress="deflate")
        shape, tr = a.shape, s.transform
    with rasterio.open(lulc90) as s:
        lu = s.read(1, out_shape=shape, resampling=Resampling.nearest)
    with rasterio.open(C / "elevation_m.tif") as s:
        el = s.read(1, out_shape=shape, resampling=Resampling.average).astype("float32")
    gap = ~np.isfinite(a)
    nonveg = gap & (np.isin(lu, [2, 4]) | (el > NDVI_NONVEG_ELEV_M))
    rest = gap & ~nonveg
    if rest.any() and (~gap).any():
        # copy only from observed pixels, never from the zeros set below
        idx = distance_transform_edt(gap, return_distances=False, return_indices=True)
        a[rest] = a[tuple(i[rest] for i in idx)]
    a[nonveg] = 0.0
    fill = np.zeros(shape, "uint8")
    fill[nonveg] = 1
    fill[rest] = 2
    with rasterio.open(paths.WORK / "ndvi_fill_90m.tif", "w", **(prof | dict(dtype="uint8", nodata=255))) as d:
        d.write(fill, 1)
    filled = paths.WORK / "ndvi_filled_90m.tif"
    with rasterio.open(filled, "w", **prof) as d:
        d.write(a, 1)
    write("ndvi", to_grid(filled))
    print(f"wrote ndvi: {gap.mean():.1%} of the grid was a gap; {nonveg.mean():.1%} set to 0 "
          f"(snow/ice, barren or > {NDVI_NONVEG_ELEV_M:.0f} m), {rest.mean():.1%} nearest-filled")


def earthquakes() -> None:
    out = C / "eq_idw_mag.tif"
    if out.exists():
        return
    cache = paths.RAW / "usgs_m4_1970_2025.geojson"
    if not cache.exists():
        r = httpx.get("https://earthquake.usgs.gov/fdsnws/event/1/query", timeout=180, params=dict(
            format="geojson", starttime="1970-01-01", endtime="2025-12-31", minmagnitude=4.0,
            minlongitude=74.5, maxlongitude=84.0, minlatitude=26.5, maxlatitude=33.5))
        r.raise_for_status()
        cache.write_text(r.text, encoding="utf-8")
    feats = json.loads(cache.read_text(encoding="utf-8"))["features"]
    ev = gpd.GeoDataFrame({"mag": [f["properties"]["mag"] for f in feats]},
                          geometry=gpd.points_from_xy([f["geometry"]["coordinates"][0] for f in feats],
                                                      [f["geometry"]["coordinates"][1] for f in feats]),
                          crs=4326).to_crs(paths.CRS)
    ev = ev[ev.mag.notna()]
    L, B, R, T = paths.BOUNDS
    step = 900.0
    xs = np.arange(L + step / 2, R, step)
    ys = np.arange(T - step / 2, B, -step)
    X, Y = np.meshgrid(xs, ys)
    ex, ey, em = ev.geometry.x.values, ev.geometry.y.values, ev.mag.values
    num = np.zeros(X.shape)
    den = np.zeros(X.shape)
    for x0, y0, m in zip(ex, ey, em):
        w = 1.0 / np.maximum((X - x0) ** 2 + (Y - y0) ** 2, 1e6)  # >= 1 km to avoid spikes
        num += w * m
        den += w
    coarse = (num / den).astype("float32")
    tmp = paths.WORK / "eq_idw_900m.tif"
    with rasterio.open(tmp, "w", driver="GTiff", dtype="float32", count=1, width=len(xs),
                       height=len(ys), crs=paths.CRS, transform=from_origin(L, T, step, step)) as d:
        d.write(coarse, 1)
    write("eq_idw_mag", to_grid(tmp))
    print(f"wrote eq_idw_mag from {len(ev)} USGS M>=4 events ({em.min():.1f}-{em.max():.1f})")


def read_ggmplus(tile: Path) -> tuple[np.ndarray, rasterio.Affine]:
    """GGMplus 5x5 deg tile: 2500x2500 big-endian int16, 0.1 mGal, rows from the north,
    file named by its SW corner (e.g. N25E075 -> 25-30 N, 75-80 E)."""
    a = np.frombuffer(tile.read_bytes(), dtype=">i2").reshape(2500, 2500).astype("float32") * 0.1
    lat0, lon0 = int(tile.stem[1:3]), int(tile.stem[4:7])
    return a, from_origin(lon0, lat0 + 5, 0.002, 0.002)


def gravity() -> None:
    out = C / "bouguer_mgal.tif"
    if out.exists():
        return
    tiles = sorted((paths.RAW / "ggmplus").glob("*.dg"))
    mos = np.full((5000, 5000), np.nan, dtype="float32")  # 25-35 N, 75-85 E
    for t in tiles:
        a, tr = read_ggmplus(t)
        r0 = int(round((35 - tr.f) / 0.002))
        c0 = int(round((tr.c - 75) / 0.002))
        mos[r0:r0 + 2500, c0:c0 + 2500] = a
    tmp = paths.WORK / "ggmplus_dg_mosaic.tif"
    with rasterio.open(tmp, "w", driver="GTiff", dtype="float32", count=1, width=5000, height=5000,
                       crs="EPSG:4326", transform=from_origin(75, 35, 0.002, 0.002),
                       nodata=np.nan, compress="deflate") as d:
        d.write(mos, 1)
    dg = to_grid(tmp)
    with rasterio.open(C / "elevation_m.tif") as s:
        h = s.read(1).astype("float32")
        h[h == s.nodata] = np.nan
    # sanity check on tile orientation: free-air dg must correlate with topography
    ok = np.isfinite(dg) & np.isfinite(h)
    r = np.corrcoef(dg[ok][::97], h[ok][::97])[0, 1]
    print(f"GGMplus dg vs elevation r = {r:.2f} (expect clearly positive)")
    if r < 0.2:
        raise SystemExit("GGMplus orientation check failed")
    write("bouguer_mgal", dg - 0.1119 * h)
    print("wrote bouguer_mgal")


def roads() -> None:
    out = C / "dist_roads_m.tif"
    if out.exists():
        return
    gpkg = paths.WORK / "osm_roads.gpkg"
    if not gpkg.exists():
        # Uttarakhand sits in Geofabrik's *central* zone, its western edge in the northern zone;
        # the Nepal extract covers the far-west Nepal validation area east of the Kali.
        where = "highway IN (" + ",".join(f"'{t}'" for t in ROAD_TYPES) + ")"
        missing = [p.name for p in paths.ROAD_PBFS if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"OSM extracts missing: {missing}")
        for i, pbf in enumerate(paths.ROAD_PBFS):
            cmd = [paths.gdal_exe("ogr2ogr"), "-f", "GPKG", *(["-append"] if i else []), str(gpkg),
                   str(pbf), "-spat", "76.4", "28.2", "82.0", "32.0",
                   "-sql", f"SELECT highway FROM lines WHERE {where}",
                   "-t_srs", paths.CRS, "-nln", "roads"]
            subprocess.run(cmd, check=True, env=paths.tool_env())
    rd = gpd.read_file(gpkg)
    g = paths.grid()
    m = rasterize(((geom, 1) for geom in rd.geometry if geom is not None), out_shape=g.shape,
                  transform=g.transform, fill=0, dtype="uint8", all_touched=True)
    tmp = paths.WORK / "roads_mask.tif"
    with rasterio.open(tmp, "w", **profile("uint8", 0)) as d:
        d.write(m, 1)
    distance_to_mask(tmp, out)
    print(f"wrote dist_roads_m from {len(rd):,} OSM road segments; "
          f"{rd.highway.value_counts().head(6).to_dict()}")


def lulc() -> None:
    out = C / "lulc_class.tif"
    if out.exists() or not (B4 / "b4_landcover_90m.tif").exists():
        return
    names = ["tree", "shrub", "grass", "crop", "built", "bare", "water", "wetland"]
    with rasterio.open(B4 / "b4_landcover_90m.tif") as s:
        fr = {n: s.read(list(s.descriptions).index(f"lulc_frac_{n}") + 1) for n in names}
        tr, crs = s.transform, s.crs
    groups = {1: fr["water"] + fr["wetland"], 3: fr["built"], 4: fr["bare"], 5: fr["crop"],
              6: fr["tree"], 7: fr["shrub"] + fr["grass"]}
    stack = np.stack([np.nan_to_num(v, nan=0.0) for v in groups.values()])
    keys = np.array(list(groups))
    total = stack.sum(0)
    snow = 1.0 - total  # WorldCover snow/ice (and moss) are not in the B4 fractions
    cls = keys[np.argmax(stack, 0)].astype("uint8")
    cls[snow > stack.max(0)] = 2
    valid = np.isfinite(fr["tree"])
    cls[~valid] = 0
    tmp = paths.WORK / "lulc_90m.tif"
    with rasterio.open(tmp, "w", driver="GTiff", dtype="uint8", count=1, width=cls.shape[1],
                       height=cls.shape[0], crs=crs, transform=tr, nodata=0) as d:
        d.write(cls, 1)
    a = to_grid(tmp, resampling=Resampling.nearest)
    write("lulc_class", np.nan_to_num(a, nan=0).astype("uint8"), "uint8", 0)
    print("wrote lulc_class")


def usda_texture(clay: np.ndarray, sand: np.ndarray, silt: np.ndarray) -> np.ndarray:
    """Texture groups for a loam-dominated area (SoilGrids is 88 % USDA 'loam' here).

    1 coarse loam (sand >= 45 %), 2 medium loam, 3 fine loam (clay 25-40 %),
    4 clayey (clay >= 40 %), 5 no soil (rock / ice, SoilGrids nodata).
    """
    out = np.full(clay.shape, 5, dtype="uint8")
    ok = np.isfinite(clay) & np.isfinite(sand) & np.isfinite(silt) & ((clay + sand + silt) > 50)
    c, s = clay[ok], sand[ok]
    g = np.full(c.shape, 2, dtype="uint8")
    g[s >= 45] = 1
    g[c >= 25] = 3
    g[c >= 40] = 4
    out[ok] = g
    return out


def soil() -> None:
    out = C / "soil_texture.tif"
    if out.exists() or not (B4 / "b4_soil_90m.tif").exists():
        return
    with rasterio.open(B4 / "b4_soil_90m.tif") as s:
        d = {n: s.read(list(s.descriptions).index(f"soil_{n}_pct") + 1) for n in ("clay", "sand", "silt")}
        tr, crs = s.transform, s.crs
    cls = usda_texture(d["clay"], d["sand"], d["silt"])
    tmp = paths.WORK / "soil_90m.tif"
    with rasterio.open(tmp, "w", driver="GTiff", dtype="uint8", count=1, width=cls.shape[1],
                       height=cls.shape[0], crs=crs, transform=tr, nodata=0) as dd:
        dd.write(cls, 1)
    a = to_grid(tmp, resampling=Resampling.nearest)
    write("soil_texture", np.nan_to_num(a, nan=0).astype("uint8"), "uint8", 0)
    print("wrote soil_texture")


def geology() -> None:
    out = C / "geology_glim.tif"
    if out.exists():
        return
    gl = gpd.read_file(paths.RAW / "glim" / "glim_uk.gpkg").to_crs(paths.CRS)
    gl["code"] = gl.xx.map(GLIM_CODES).fillna(16).astype(int)
    g = paths.grid()
    arr = rasterize(((geom, c) for geom, c in zip(gl.geometry, gl.code)), out_shape=g.shape,
                    transform=g.transform, fill=0, dtype="uint8")
    write("geology_glim", arr, "uint8", 0)
    print("wrote geology_glim", pd.Series(arr[arr > 0]).value_counts().head(8).to_dict())


def main() -> None:
    paths.ensure_dirs()
    for step in (rainfall_faults_ndvi, earthquakes, gravity, roads, lulc, ndvi, soil, geology):
        step()
    print("continuous layers:", sorted(p.name for p in C.glob("*.tif")))


if __name__ == "__main__":
    main()
