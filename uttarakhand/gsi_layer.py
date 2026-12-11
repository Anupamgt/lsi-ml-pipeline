"""GSI Bhusanket landslide inventory -> GeoPackage with every Excel field, for QGIS.

    python -m uttarakhand.gsi_layer

Reads the public "Download Excel" export (4 title rows, then the header) from
``DATA/ext_inventories/gsi/``, keeps all 11 GSI columns as they are, and adds what each
point sits on in our rasters: elevation, slope, distance to road, and the zone
(1 Very low .. 5 Very high) of the main maps. Writes
``outputs_uttarakhand/inventory/gsi_landslides.gpkg`` (layer ``gsi_landslides``, EPSG:32644).
outputs_uttarakhand/ is gitignored: GSI data is not redistributed.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from . import paths

SRC = paths.DATA / "ext_inventories" / "gsi" / "GSI_Landslide_Inventory_2026-12-11.xlsx"
OUT = paths.INV_DIR / "gsi_landslides.gpkg"
ZONE = {1: "Very low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very high"}

# GSI's own columns -> GeoPackage field names (the alias keeps the GSI header)
FIELDS = {
    "SLIDE NO": "slide_no", "STATE": "state", "DISTRICT": "district",
    "TOPOSHEET NO": "toposheet", "SLIDE NAME": "slide_name", "NH/SH LOCATION": "road_location",
    "LATITUDE": "latitude", "LONGITUDE": "longitude", "MATERIAL INVOLVED": "material",
    "MOVEMENT TYPE": "movement", "HISTORY": "history",
}
SAMPLED = {
    "elev_m": paths.CONT_DIR / "elevation_m.tif",
    "slope_deg": paths.CONT_DIR / "slope_deg.tif",
    "road_dist_m": paths.CONT_DIR / "dist_roads_m.tif",
    "zone_fr_glc": paths.OUT / "fr_primary" / "LSI_zones_5.tif",
    "zone_rf_glc": paths.OUT / "ml_primary" / "rf_zones_240m.tif",
    "zone_fr_isro": paths.OUT / "isro_trained" / "LSI_zones_5.tif",
    "zone_xgb_isro": paths.OUT / "isro_trained" / "xgb_zones_240m.tif",
    "zone_fr_scar": paths.OUT / "scar_transfer" / "LSI_zones_5.tif",
}


GROUPS = (("Slide", ("slide", "slump", "rotational", "translational", "planar", "composite")),
          ("Fall / topple", ("fall", "topple")),
          ("Flow / spread", ("flow", "spread")),
          ("Subsidence / creep", ("subsidence", "creep", "sinking")))


def movement_group(text) -> str:
    """GSI's free-text MOVEMENT TYPE (48 spellings) -> 4 groups, 'Mixed' or 'Not recorded'."""
    if pd.isna(text) or not str(text).strip():
        return "Not recorded"
    t = str(text).lower()
    hits = [name for name, keys in GROUPS if any(k in t for k in keys)]
    if "complex" in t or len(hits) > 1:
        return "Mixed"
    return hits[0] if hits else "Other"


def sample(tif: Path, x, y) -> np.ndarray:
    with rasterio.open(tif) as r:
        v = np.array([s[0] for s in r.sample(zip(x, y))], dtype=float)
        if r.nodata is not None:
            v[v == r.nodata] = np.nan
    return v


def build() -> gpd.GeoDataFrame:
    d = pd.read_excel(SRC, header=4)
    d = d[list(FIELDS)].rename(columns=FIELDS)
    d = d[d.latitude.between(28, 32) & d.longitude.between(77, 82)].reset_index(drop=True)
    d.insert(0, "fid_gsi", np.arange(1, len(d) + 1))
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].astype("string").str.strip()
    d.insert(d.columns.get_loc("movement") + 1, "movement_group", d.movement.map(movement_group))
    g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.longitude, d.latitude), crs="EPSG:4326")
    g = g.to_crs(paths.CRS)
    x, y = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
    for col, tif in SAMPLED.items():
        if not tif.exists():
            print("skip", col, "(missing", tif.name + ")")
            continue
        v = sample(tif, x, y)
        if col.startswith("zone_"):
            g[col] = pd.Series(v).map(ZONE).astype("string")
        else:
            g[col] = np.round(v, 1)
    # a few duplicates share a slide number and point; flag rather than drop
    g["duplicate_xy"] = g.duplicated(subset=["latitude", "longitude"], keep="first")
    return g


def main() -> None:
    g = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    g.to_file(OUT, layer="gsi_landslides", driver="GPKG")
    print(f"wrote {OUT} ({len(g)} points, {len(g.columns) - 1} fields)")


if __name__ == "__main__":
    main()
