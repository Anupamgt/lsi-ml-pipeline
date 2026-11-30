#!/usr/bin/env python3
"""Rebuild the distance-to-roads factor in metres and reclassify it (Sonker 2022 breaks).

The original raster was computed in pixel units (GDAL proximity default) and then
classified with metre breaks, so every cell fell into class 1. See
results/roads_diagnosis.md.

Steps:
  1. Motorable OSM roads (same road classes as the project's network; tracks, paths,
     steps, footways excluded) within 10 km of the district, in EPSG:32646.
  2. Rasterise at 30 m on the 16-factor grid padded by 10 km, Euclidean distance
     transform in metres, crop to the 16-factor grid, -9999 outside the district mask.
  3. Reclassify with Sonker et al. (2022) road classes:
     1: 0-1000 m, 2: 1000-2000, 3: 2000-3000, 4: 3000-4000, 5: >4000 m.

    python rebuild_roads_distance.py --osm <gis_osm_roads_free_1.shp>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent
SONKER = ROOT / "final_maps" / "sonker_17"
CLASSES = SONKER / "S17_15_Distance_roads_classes.tif"
CLASSES_OLD = SONKER / "S17_15_Distance_roads_classes_OLD.tif"
DIST_M = SONKER / "S17_15_Distance_roads_m.tif"
NETWORK_OUT = ROOT / "final_maps" / "sonker_roads_aizawl_network_buf10km.gpkg"
DISTRICT = ROOT / "final_maps" / "AIZWAL.shp"
CRS = "EPSG:32646"
NODATA = -9999
BUFFER_M = 10_000.0
# Non-motorable OSM classes, excluded as in the project's original network.
EXCLUDE = {"track", "track_grade1", "track_grade2", "track_grade3", "track_grade4",
           "track_grade5", "path", "steps", "footway", "pedestrian", "bridleway",
           "cycleway", "unknown"}
# Sonker et al. (2022) distance-to-roads classes (upper bounds, metres; class 5 is open).
SONKER_BREAKS_M = (1000.0, 2000.0, 3000.0, 4000.0)
BANDS_M = ((0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, None))


def load_roads(osm_path: Path, district: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    aoi = district.to_crs(CRS).buffer(BUFFER_M).union_all()
    bbox = gpd.GeoSeries([aoi], crs=CRS).to_crs("EPSG:4326").total_bounds
    roads = gpd.read_file(osm_path, bbox=tuple(bbox))
    roads = roads[~roads["fclass"].isin(EXCLUDE)].to_crs(CRS)
    return gpd.clip(roads, aoi)


def distance_metres(roads: gpd.GeoDataFrame, ref: rasterio.DatasetReader) -> np.ndarray:
    res = ref.res[0]
    pad = int(np.ceil(BUFFER_M / res))
    t = ref.transform
    big_t = Affine(t.a, t.b, t.c - pad * res, t.d, t.e, t.f + pad * res)
    shape = (ref.height + 2 * pad, ref.width + 2 * pad)
    burn = rasterize(((g, 1) for g in roads.geometry), out_shape=shape, transform=big_t,
                     all_touched=True, dtype="uint8")
    d = distance_transform_edt(burn == 0, sampling=res).astype(np.float32)
    return d[pad:pad + ref.height, pad:pad + ref.width]


def classify(d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    cls = (np.digitize(d, SONKER_BREAKS_M, right=False) + 1).astype(np.int16)
    return np.where(mask, cls, np.int16(NODATA))


def report(d: np.ndarray, cls: np.ndarray, mask: np.ndarray) -> None:
    v = d[mask]
    print(f"distance (m) over {v.size:,} district cells: min {v.min():.1f} max {v.max():.1f} "
          f"mean {v.mean():.1f} median {np.median(v):.1f}")
    for lo, hi in BANDS_M:
        sel = (v >= lo) & (v < hi) if hi is not None else v >= lo
        label = f"{lo}-{hi} m" if hi is not None else f">{lo} m"
        print(f"  {label:>12s}: {100 * sel.mean():6.2f}%")
    c = cls[mask]
    for k in range(1, 6):
        print(f"  class {k}: {100 * (c == k).mean():6.2f}%  ({int((c == k).sum()):,} cells)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--osm", required=True, type=Path, help="Geofabrik gis_osm_roads_free_1.shp")
    p.add_argument("--dry-run", action="store_true", help="print stats only, write nothing")
    args = p.parse_args()

    district = gpd.read_file(DISTRICT)
    src_classes = CLASSES_OLD if CLASSES_OLD.exists() else CLASSES
    with rasterio.open(src_classes) as ref:
        mask = ref.read(1) != ref.nodata  # district mask shared by all 16 other factors
        profile = ref.profile
        roads = load_roads(args.osm, district)
        print(f"roads within {BUFFER_M / 1000:.0f} km of the district: {len(roads):,} features, "
              f"{roads.length.sum() / 1000:,.0f} km; classes {sorted(roads['fclass'].unique())}")
        d = distance_metres(roads, ref)
    cls = classify(d, mask)
    report(d, cls, mask)
    if args.dry_run:
        return 0

    if not CLASSES_OLD.exists():
        CLASSES.rename(CLASSES_OLD)  # keep the original as _OLD
    roads.to_file(NETWORK_OUT, layer="roads_aizawl_network_buf10km", driver="GPKG")
    dist_profile = dict(profile, dtype="float32", nodata=NODATA, compress="deflate")
    with rasterio.open(DIST_M, "w", **dist_profile) as dst:
        dst.write(np.where(mask, d, np.float32(NODATA)), 1)
        dst.update_tags(units="metres", method="EDT on 30 m rasterised OSM motorable roads "
                        "(10 km buffer)", source="Geofabrik OSM gis_osm_roads_free_1")
    cls_profile = dict(profile, dtype="int16", nodata=NODATA, compress="deflate")
    with rasterio.open(CLASSES, "w", **cls_profile) as dst:
        dst.write(cls, 1)
        dst.update_tags(breaks_m="0-1000,1000-2000,2000-3000,3000-4000,>4000",
                        scheme="Sonker et al. (2022) distance to roads", source=DIST_M.name)
    print(f"wrote {DIST_M.name}, {CLASSES.name}; kept {CLASSES_OLD.name}; network {NETWORK_OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
