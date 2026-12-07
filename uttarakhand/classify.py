"""17 Sonker-style class rasters for Uttarakhand (uint8, 0 = nodata, masked to the state).

File names match the Aizawl registry (``lsi_pipeline/feature_registry.py``) so the
pipeline runs unchanged with ``rasters_dir: outputs_uttarakhand/sonker_17``.

Class schemes follow Aizawl / Sonker where the breaks still discriminate in Uttarakhand,
and are widened where they would collapse (Aizawl lost altitude, roads and geology to a
single class). Quantile breaks are computed over the state area. ``class_scheme.json``
records every break and label so points outside the state (the Nepal validation set)
can be classified identically from the continuous rasters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import rasterio

from uttarakhand import paths
from uttarakhand.other_factors import GLIM_NAMES, LULC_CLASSES, SOIL_CLASSES

GEOMORPHON_GROUPS = {  # r.geomorphon forms -> 6 landform groups
    1: 1,            # flat
    2: 2, 3: 2,      # peak/summit, ridge
    4: 3, 5: 3,      # shoulder, spur
    6: 4,            # slope
    7: 5, 8: 5,      # hollow, footslope
    9: 6, 10: 6,     # valley, pit
}
GEOMORPHON_NAMES = {1: "Flat", 2: "Peak / ridge", 3: "Shoulder / spur", 4: "Slope",
                    5: "Hollow / footslope", 6: "Valley / pit"}


@dataclass
class Factor:
    key: str            # FR table key (lsi_pipeline registry)
    title: str
    source: str         # continuous raster stem in outputs_uttarakhand/continuous
    raster: str         # class raster filename (registry)
    kind: str           # "breaks" | "quantile" | "categorical"
    breaks: list[float] = field(default_factory=list)   # inner breaks for "breaks"
    labels: list[str] = field(default_factory=list)
    unit: str = ""
    cat_map: dict[int, int] | None = None                # categorical remap
    cat_names: dict[int, str] | None = None


FACTORS: list[Factor] = [
    Factor("rainfall", "Rainfall (CHIRPS 1991-2020 mean annual)", "rainfall_mm",
           "P2_03_Rainfall_quantile5.tif", "quantile", unit="mm"),
    Factor("earthquake", "Earthquake magnitude (IDW, USGS M>=4)", "eq_idw_mag",
           "S17_02_Earthquake_classes.tif", "quantile", unit="M"),
    Factor("slope", "Slope", "slope_deg", "S17_03_Slope_classes.tif", "breaks",
           [15, 25, 35, 45], ["0-15 deg", "15-25 deg", "25-35 deg", "35-45 deg", ">45 deg"]),
    Factor("altitude", "Altitude", "elevation_m", "S17_04_Altitude_classes.tif", "breaks",
           [1000, 2000, 3000, 4500],
           ["<1,000 m", "1,000-2,000 m", "2,000-3,000 m", "3,000-4,500 m", ">4,500 m"]),
    Factor("drainage_dist", "Distance to drainages", "dist_drainage_m",
           "S17_05_Distance_drainages_classes.tif", "breaks", [100, 200, 300, 400],
           ["0-100 m", "100-200 m", "200-300 m", "300-400 m", ">400 m"]),
    Factor("tri", "Terrain ruggedness index (TRI)", "tri_m", "S17_06_TRI_classes.tif",
           "quantile", unit="m"),
    Factor("geomorphology", "Geomorphology (geomorphons)", "geomorphons",
           "S17_07_Geomorphology_classes.tif", "categorical", cat_map=GEOMORPHON_GROUPS,
           cat_names=GEOMORPHON_NAMES),
    Factor("geology", "Geology (GLiM lithology)", "geology_glim", "S17_08_Geology_classes.tif",
           "categorical", cat_names=GLIM_NAMES),
    Factor("soil", "Soil texture (SoilGrids)", "soil_texture", "S17_09_Soil_India_classes.tif",
           "categorical", cat_names=SOIL_CLASSES),
    Factor("gravity", "Simple Bouguer gravity anomaly", "bouguer_mgal",
           "P2_04_Gravity_quantile5.tif", "quantile", unit="mGal"),
    Factor("faults_dist", "Distance to faults (GEM)", "dist_faults_m",
           "S17_11_Distance_faults_classes.tif", "breaks", [2000, 5000, 10000, 20000],
           ["0-2 km", "2-5 km", "5-10 km", "10-20 km", ">20 km"]),
    Factor("sti", "Sediment transport index (STI)", "sti", "S17_12_STI_classes.tif", "quantile"),
    Factor("twi", "Topographic wetness index (TWI)", "twi", "S17_13_TWI_classes.tif", "quantile"),
    Factor("spi", "Stream power index (SPI)", "spi", "S17_14_SPI_classes.tif", "quantile"),
    Factor("roads_dist", "Distance to roads (OSM)", "dist_roads_m",
           "S17_15_Distance_roads_classes.tif", "breaks", [250, 500, 1000, 2000],
           ["0-250 m", "250-500 m", "500-1,000 m", "1-2 km", ">2 km"]),
    Factor("lulc", "Land use / land cover (WorldCover)", "lulc_class",
           "S17_16_LULC_classes.tif", "categorical", cat_names=LULC_CLASSES),
    Factor("ndvi", "NDVI (Sentinel-2 dry season)", "ndvi", "S17_17_NDVI_classes.tif", "breaks",
           [-0.18, 0.02, 0.22, 0.42],
           ["< -0.18", "-0.18 to 0.02", "0.02-0.22", "0.22-0.42", ">= 0.42"]),
]


def read_cont(stem: str) -> np.ndarray:
    with rasterio.open(paths.CONT_DIR / f"{stem}.tif") as s:
        a = s.read(1).astype("float32")
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
    return a


def apply_scheme(f: Factor, values: np.ndarray, scheme: dict) -> np.ndarray:
    """Classify an array of continuous (or categorical) values with a stored scheme."""
    out = np.zeros(values.shape, dtype="uint8")
    ok = np.isfinite(values)
    if f.kind == "categorical":
        if f.key == "soil" or f.key == "geology" or f.key == "lulc":
            ok &= values > 0
        v = values[ok].astype(int)
        if f.cat_map:
            lut = np.zeros(max(max(f.cat_map), int(v.max(initial=0))) + 1, dtype="uint8")
            for k, c in f.cat_map.items():
                lut[k] = c
            out[ok] = lut[v]
        else:
            out[ok] = v.astype("uint8")
        return out
    out[ok] = (np.digitize(values[ok], scheme["breaks"]) + 1).astype("uint8")
    return out


def main() -> None:
    paths.ensure_dirs()
    with rasterio.open(paths.MASK_TIF) as s:
        mask = s.read(1) == 1
        prof = s.profile | dict(dtype="uint8", nodata=0)
    schemes = {}
    for f in FACTORS:
        vals = read_cont(f.source)
        scheme: dict = {"title": f.title, "source": f.source, "kind": f.kind, "unit": f.unit}
        if f.kind == "quantile":
            v = vals[mask & np.isfinite(vals)]
            br = np.quantile(v[:: max(1, v.size // 2_000_000)], [0.2, 0.4, 0.6, 0.8]).tolist()
            scheme["breaks"] = br
            edges = [float(np.nanmin(v)), *br, float(np.nanmax(v))]
            scheme["labels"] = [f"Q{i + 1} [{edges[i]:.3g} to {edges[i + 1]:.3g}{' ' + f.unit if f.unit else ''}]"
                                for i in range(5)]
        elif f.kind == "breaks":
            scheme["breaks"], scheme["labels"] = f.breaks, f.labels
        else:
            scheme["cat_map"] = f.cat_map
            scheme["names"] = f.cat_names
        cls = apply_scheme(f, vals, scheme)
        cls[~mask] = 0
        with rasterio.open(paths.CLASS_DIR / f.raster, "w", **prof) as d:
            d.write(cls, 1)
        present = np.bincount(cls[mask], minlength=1)
        scheme["class_cells"] = {int(k): int(n) for k, n in enumerate(present) if k > 0 and n > 0}
        scheme["nodata_in_state"] = int(present[0]) if present.size else 0
        schemes[f.key] = scheme
        print(f"{f.key:14s} classes {sorted(scheme['class_cells'])}  "
              f"nodata-in-state {scheme['nodata_in_state']:,}")
    (paths.OUT / "class_scheme.json").write_text(json.dumps(schemes, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
