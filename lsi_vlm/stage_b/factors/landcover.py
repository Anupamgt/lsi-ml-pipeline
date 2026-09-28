"""Land cover, vegetation, geology and soil factors from global sources.

OWNER: Cursor agent "landcover".

Land-cover fractions: for each ESA WorldCover class, a binary mask (1 = class,
0 = other valid class, nodata = 0) is warped with *average* resampling straight
onto the target ~30 m grid. That average is the fraction of 10 m pixels in the
class. Snow (70), mangroves (95) and moss (100) map to 0 so they are not
counted in any declared band but stay in the denominator. One STAC item and
one class are processed at a time; the full 10 m grid is never materialised.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT

from lsi_vlm.stage_b.chips import SCL_VALID, contributing_take
from lsi_vlm.stage_b.factors.base import (
    BandSpec,
    FactorBuilder,
    FactorResult,
    SourceUnavailable,
    register,
)
from lsi_vlm.stage_b.factors.grid import Grid, warp_to_grid
from lsi_vlm.tiles import STAC_BACKOFF_S, STAC_MAX_ATTEMPTS

logger = logging.getLogger(__name__)

WC = "ESA WorldCover 10 m v200 (esa-worldcover, Planetary Computer)"
LULC_CLASSES = {
    "tree": 10, "shrub": 20, "grass": 30, "crop": 40, "built": 50,
    "bare": 60, "water": 80, "wetland": 90,
}
# All WorldCover map codes (declared + undeclared). Undeclared → 0 in the LUT.
WC_ALL_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
WC_NODATA = 0
WC_LUT_NODATA = -9999.0
WC_VERSION = "2.0.0"
WC_YEAR = "2021"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
USER_AGENT = "lsi-vlm-b4/0.1 (landslide susceptibility research)"

NDVI_WINDOW_DEFAULT = "2020-11-01/2021-02-28"
NDVI_PER_TILE = 6
S2_OFFSET_BASELINE = 4.0

# Hartmann & Moosdorf 2012 xx codes → integer (1-16). Recorded in meta.
GLIM_XX = (
    "su", "ss", "sm", "py", "sc", "ev", "mt", "pa",
    "pi", "pb", "va", "vi", "vb", "ig", "wb", "nd",
)
GLIM_CODE = {k: i + 1 for i, k in enumerate(GLIM_XX)}
GLIM_NAME = {i + 1: k for i, k in enumerate(GLIM_XX)}
GLIM_ENV = "LSI_GLIM_PATH"
# PANGAEA 788537 is CC-BY-3.0 but only the 0.5° ASCII grid (~55 km), not LiMW GIS.
GLIM_UNAVAILABLE = (
    "GLiM vector (LiMW GIS, Hartmann & Moosdorf 2012) is not available "
    "programmatically: Uni Hamburg download page is gone, and PANGAEA "
    "doi:10.1594/PANGAEA.788537 (CC-BY-3.0) only ships glim_wgs84_0point5deg "
    "(0.5°, too coarse for a 30 m stack). Download the LiMW GIS geodatabase/"
    "shapefile from the authors / Uni Hamburg GLiM page and set "
    f"{GLIM_ENV} to the .shp/.gpkg/.gdb (or a clipped raster)."
)

SOIL_PROPS = ("clay", "sand", "silt")
SOIL_GKG_TO_PCT = 10.0  # SoilGrids mapped units g/kg → %
SOIL_WCS = (
    "https://maps.isric.org/mapserv?map=/map/{prop}.map"
    "&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
    "&COVERAGEID={prop}_5-15cm_mean&FORMAT=image/tiff"
    "&SUBSET=Long({west},{east})&SUBSET=Lat({south},{north})"
    "&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326"
    "&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326"
)


def grid_token(grid: Grid) -> str:
    b = grid.bounds
    raw = f"{grid.crs}|{grid.width}|{grid.height}|{grid.res:.6f}|{b[0]:.3f}|{b[1]:.3f}|{b[2]:.3f}|{b[3]:.3f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _retry(fn, what: str):
    last: Exception | None = None
    for attempt in range(STAC_MAX_ATTEMPTS):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if attempt + 1 < STAC_MAX_ATTEMPTS:
                delay = STAC_BACKOFF_S * (2 ** attempt)
                logger.info("%s failed (%s); retrying in %.0fs", what, exc, delay)
                time.sleep(delay)
    raise SourceUnavailable(f"{what} failed after {STAC_MAX_ATTEMPTS} attempts: {last}") from last


def maybe_sign(href: str) -> str:
    if not str(href).startswith("http"):
        return href
    import planetary_computer as pc
    return pc.sign(href)


def refine_factor(grid: Grid, src_m: float = 10.0) -> int:
    return max(1, int(round(grid.res / src_m)))


def lulc_fractions_from_classes(cls10: np.ndarray, factor: int = 3) -> dict[str, np.ndarray]:
    """3x3 (or ``factor``) block fractions of a 10 m class map onto the coarse grid.

    Kept for unit tests of the fraction math. Production uses
    ``warp_class_fraction`` (average of a binary mask onto the 30 m grid).
    ``cls10`` must be (H*factor, W*factor). Nodata (0) is excluded from the
    denominator; WorldCover classes outside ``LULC_CLASSES`` stay in the
    denominator so they are 'not counted' in any declared band.
    """
    h, w = cls10.shape
    h_c, w_c = h // factor, w // factor
    clipped = np.asarray(cls10[: h_c * factor, : w_c * factor])
    blocks = clipped.reshape(h_c, factor, w_c, factor)
    valid = (clipped != WC_NODATA) & np.isfinite(clipped)
    n_valid = valid.reshape(h_c, factor, w_c, factor).sum(axis=(1, 3)).astype(np.float32)
    ok = n_valid > 0
    out: dict[str, np.ndarray] = {}
    for name, code in LULC_CLASSES.items():
        cnt = (blocks == code).sum(axis=(1, 3)).astype(np.float32)
        frac = np.full((h_c, w_c), np.nan, dtype=np.float32)
        frac[ok] = cnt[ok] / n_valid[ok]
        out[f"lulc_frac_{name}"] = frac
    return out


def _binary_class_vrt_xml(href: str, width: int, height: int, code: int,
                          crs_wkt: str, transform: Any) -> bytes:
    """VRT that remaps WorldCover codes to 1 (target), 0 (other), nodata (0)."""
    lut_parts = [f"{WC_NODATA}:{int(WC_LUT_NODATA)}"]
    for c in WC_ALL_CODES:
        lut_parts.append(f"{c}:{'1' if c == code else '0'}")
    lut = ",".join(lut_parts)
    safe = str(href).replace("&", "&amp;")
    # GDAL GeoTransform order: originX, pixW, rot, originY, rot, pixH
    gt = ",".join(str(float(v)) for v in transform.to_gdal())
    xml = f"""<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS>{crs_wkt}</SRS>
  <GeoTransform>{gt}</GeoTransform>
  <VRTRasterBand dataType="Float32" band="1">
    <NoDataValue>{WC_LUT_NODATA}</NoDataValue>
    <ComplexSource>
      <SourceFilename relativeToVRT="0">{safe}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SourceProperties RasterXSize="{width}" RasterYSize="{height}" DataType="Byte"/>
      <LUT>{lut}</LUT>
      <NODATA>{WC_NODATA}</NODATA>
    </ComplexSource>
  </VRTRasterBand>
</VRTDataset>
"""
    return xml.encode("utf-8")


def warp_class_fraction(href: str, grid: Grid, code: int) -> np.ndarray:
    """Average of binary (pixel == code) onto ``grid``; NaN where source is nodata."""
    path = maybe_sign(href)
    with rasterio.Env(
        GDAL_HTTP_MAX_RETRY=str(STAC_MAX_ATTEMPTS),
        GDAL_HTTP_RETRY_DELAY=str(int(STAC_BACKOFF_S)),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.vrt",
    ):
        with rasterio.open(path) as src:
            crs_wkt = src.crs.to_wkt() if src.crs else "EPSG:4326"
            xml = _binary_class_vrt_xml(path, src.width, src.height, code, crs_wkt, src.transform)
            with MemoryFile(xml) as mem:
                with mem.open() as bin_src:
                    with WarpedVRT(
                        bin_src, crs=grid.crs, transform=grid.transform,
                        width=grid.width, height=grid.height,
                        resampling=Resampling.average,
                        src_nodata=WC_LUT_NODATA, nodata=np.nan, dtype="float32",
                    ) as vrt:
                        arr = vrt.read(1).astype(np.float32)
    return arr


def ndvi_from_dn(b08: np.ndarray, b04: np.ndarray, offset_dn: float = 0.0) -> np.ndarray:
    """NDVI from L2A DNs, subtracting the processing-baseline BOA offset when set."""
    nir = np.asarray(b08, dtype=np.float32) - float(offset_dn)
    red = np.asarray(b04, dtype=np.float32) - float(offset_dn)
    den = nir + red
    out = np.full(nir.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(den) & (den != 0)
    out[ok] = (nir[ok] - red[ok]) / den[ok]
    return np.clip(out, -1.0, 1.0)


def s2_boa_offset_dn(item: Any) -> float:
    """+1000 DN from processing baseline >= 04.00 unless the asset already subtracted it."""
    props = getattr(item, "properties", None) or {}
    if props.get("earthsearch:boa_offset_applied"):
        return 0.0
    raw = str(props.get("s2:processing_baseline", "0")).strip()
    try:
        ver = float(raw)
    except ValueError:
        ver = 0.0
    return 1000.0 if ver >= S2_OFFSET_BASELINE else 0.0


def scl_contributes(scl: np.ndarray) -> bool:
    """False for empty-orbit slivers (SCL all nodata / not in 4,5,6,7)."""
    filled = np.zeros(np.asarray(scl).shape, dtype=bool)
    return bool(contributing_take(np.asarray(scl), filled, valid=SCL_VALID).any())


def gkg_to_percent(gkg: np.ndarray) -> np.ndarray:
    """SoilGrids clay/sand/silt: mapped g/kg ÷ 10 → %."""
    arr = np.asarray(gkg, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        return arr / np.float32(SOIL_GKG_TO_PCT)


# ---------------------------------------------------------------------------
# Network fetchers (monkeypatched in tests)
# ---------------------------------------------------------------------------

def search_worldcover_hrefs(grid: Grid) -> list[tuple[str, str]]:
    """Return (item_id, signed-or-local map href) for WorldCover v200 over the grid."""
    import planetary_computer as pc
    from pystac_client import Client

    bbox = grid.bounds_wgs84()

    def _search():
        cat = Client.open(STAC_URL, modifier=pc.sign_inplace)
        return list(
            cat.search(
                collections=["esa-worldcover"],
                bbox=bbox,
                datetime=f"{WC_YEAR}-01-01/{WC_YEAR}-12-31",
                max_items=50,
            ).items()
        )

    items = _retry(_search, "WorldCover STAC search")
    out: list[tuple[str, str]] = []
    for item in items:
        ver = str(item.properties.get("esa_worldcover:product_version", ""))
        if not ver.startswith("2"):
            continue
        asset = item.assets.get("map")
        if asset is None:
            continue
        out.append((item.id, maybe_sign(asset.href)))
    return out


def search_s2_items(grid: Grid, window: str) -> list[Any]:
    import planetary_computer as pc
    from pystac_client import Client

    bbox = grid.bounds_wgs84()

    def _search():
        cat = Client.open(STAC_URL, modifier=pc.sign_inplace)
        return list(
            cat.search(
                collections=["sentinel-2-l2a"],
                bbox=bbox,
                datetime=window,
                max_items=500,
            ).items()
        )

    items = _retry(_search, "Sentinel-2 STAC search")
    usable = []
    for item in items:
        assets = getattr(item, "assets", {})
        if not all(k in assets for k in ("B04", "B08", "SCL")):
            continue
        usable.append(item)
    usable.sort(
        key=lambda i: (
            float(i.properties.get("eo:cloud_cover", 100.0)),
            getattr(i, "id", ""),
        )
    )
    return usable


def read_s2_asset(item: Any, key: str, grid: Grid, resampling: Resampling) -> np.ndarray:
    href = maybe_sign(item.assets[key].href)
    return warp_to_grid(href, grid, resampling, src_nodata=0)


def resolve_glim_path(cache_dir: Path) -> Path | None:
    """User-supplied LiMW GIS/raster, or None if it cannot be obtained."""
    raw = os.environ.get(GLIM_ENV, "").strip()
    if raw:
        path = Path(raw)
        if path.exists():
            return path
        raise SourceUnavailable(f"{GLIM_ENV}={path} does not exist")
    cached = Path(cache_dir) / "glim"
    if cached.exists():
        for pat in ("*.shp", "*.gpkg", "*.gdb", "*.tif", "*.tiff"):
            found = list(cached.rglob(pat))
            if found:
                return found[0]
    return None


def fetch_soilgrids_coverage(prop: str, grid: Grid, cache_dir: Path) -> Path:
    """WCS GetCoverage for ``prop_5-15cm_mean`` clipped to the grid bbox (EPSG:4326)."""
    import httpx

    west, south, east, north = grid.bounds_wgs84(pad_deg=0.02)
    token = grid_token(grid)
    dest = Path(cache_dir) / "soilgrids" / f"{prop}_{token}.tif"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = SOIL_WCS.format(prop=prop, west=west, south=south, east=east, north=north)
    tmp = dest.with_suffix(".tif.part")

    def _get():
        with httpx.Client(
            timeout=180.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        ) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(256 * 1024):
                        fh.write(chunk)
        data = tmp.read_bytes()[:16]
        if data[:2] not in (b"II", b"MM") or "xml" in ctype:
            snippet = tmp.read_text(encoding="utf-8", errors="replace")[:300]
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SoilGrids WCS did not return GeoTIFF ({ctype}): {snippet}")
        tmp.replace(dest)
        return dest

    return _retry(_get, f"SoilGrids WCS {prop}_5-15cm_mean")


# ---------------------------------------------------------------------------
# Per-source math on a grid
# ---------------------------------------------------------------------------

def aggregate_worldcover(hrefs: Sequence[tuple[str, str]], grid: Grid) -> dict[str, np.ndarray]:
    """Mosaic WorldCover: one class at a time, average-warp of binary masks to the grid."""
    used: list[str] = []
    bands: dict[str, np.ndarray] = {}

    for name, code in LULC_CLASSES.items():
        acc = np.full(grid.shape, np.nan, dtype=np.float32)
        filled = np.zeros(grid.shape, dtype=bool)
        for item_id, href in hrefs:
            try:
                frac = warp_class_fraction(href, grid, code)
            except Exception as exc:
                logger.warning("WorldCover %s class %s failed: %s", item_id, name, exc)
                gc.collect()
                continue
            take = np.isfinite(frac) & ~filled
            if take.any():
                acc[take] = frac[take]
                filled[take] = True
                if item_id not in used:
                    used.append(item_id)
            del frac, take
            gc.collect()
        bands[f"lulc_frac_{name}"] = acc
        logger.info("WorldCover class %s: %.1f%% coverage", name, 100 * filled.mean())
        del filled
        gc.collect()

    if not used or not any(np.isfinite(a).any() for k, a in bands.items()):
        raise SourceUnavailable("ESA WorldCover v200 has no coverage for this grid")
    bands["_used_ids"] = np.array(used)
    return bands


def nanmedian_from_paths(paths: Sequence[Path], shape: tuple[int, int]) -> np.ndarray:
    """Per-pixel nanmedian; streams row blocks and never keeps all scenes mapped."""
    if not paths:
        return np.full(shape, np.nan, dtype=np.float32)
    if len(paths) == 1:
        return np.load(paths[0]).astype(np.float32, copy=False)
    out = np.empty(shape, dtype=np.float32)
    # Small row chunks: n_scenes * step * width * 4 bytes must stay lean.
    step = max(16, min(64, 2_000_000 // max(1, len(paths) * shape[1])))
    h = shape[0]
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        rows: list[np.ndarray] = []
        for p in paths:
            arr = np.load(p, mmap_mode="r")
            rows.append(np.asarray(arr[y0:y1], dtype=np.float32).copy())
            del arr
        stack = np.stack(rows, axis=0)
        del rows
        with np.errstate(all="ignore"):
            out[y0:y1] = np.nanmedian(stack, axis=0)
        del stack
        if (y0 // step) % 8 == 0:
            gc.collect()
    gc.collect()
    return out


def mgrs_tile_from_scene_id(scene_id: str) -> str:
    for part in str(scene_id).split("_"):
        if len(part) == 6 and part[0] == "T" and part[1].isdigit():
            return part[1:]
    return "unknown"


def paths_from_scene_cache(scene_dir: Path, per_tile: int) -> tuple[list[Path], dict[str, int], list[str]]:
    """Resume NDVI from on-disk scene .npy files (up to ``per_tile`` per MGRS tile)."""
    contributed: dict[str, int] = {}
    paths: list[Path] = []
    used: list[str] = []
    for p in sorted(scene_dir.glob("*.npy")):
        tile = mgrs_tile_from_scene_id(p.stem)
        if contributed.get(tile, 0) >= per_tile:
            continue
        paths.append(p)
        used.append(p.stem)
        contributed[tile] = contributed.get(tile, 0) + 1
    return paths, contributed, used


def rasterize_glim(path: Path, grid: Grid) -> tuple[np.ndarray, dict[str, Any]]:
    """Integer GLiM xx code on ``grid``; NaN outside polygons / nodata."""
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff", ".vrt", ".asc"}:
        arr = warp_to_grid(str(path), grid, Resampling.nearest)
        arr = np.where(arr == 0, np.nan, arr).astype(np.float32)
        return arr, {"glim_path": str(path), "mode": "raster", "code_table": GLIM_NAME}

    import geopandas as gpd
    from rasterio.features import rasterize as rio_rasterize
    from rasterio.warp import transform_bounds

    from pyproj import CRS as _CRS

    peek = gpd.read_file(path, rows=1)
    file_crs = peek.crs or "EPSG:4326"
    w, s, e, n = transform_bounds(grid.crs, file_crs, *grid.bounds, densify_pts=21)
    pad = 5_000 if _CRS.from_user_input(file_crs).is_projected else 0.05
    gdf = gpd.read_file(path, bbox=(w - pad, s - pad, e + pad, n + pad))
    if gdf.empty:
        raise SourceUnavailable(f"GLiM has no features in the grid bbox ({path})")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs(grid.crs)
    codes = _glim_code_column(gdf)
    shapes = (
        (geom, int(code))
        for geom, code in zip(gdf.geometry, codes)
        if geom is not None and geom.is_empty is False and code > 0
    )
    raw = rio_rasterize(
        shapes,
        out_shape=grid.shape,
        transform=grid.transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    arr = np.where(raw == 0, np.nan, raw).astype(np.float32)
    if not np.isfinite(arr).any():
        raise SourceUnavailable("GLiM rasterised to all-nodata on this grid")
    meta = {
        "glim_path": str(path),
        "mode": "vector",
        "n_features": int(len(gdf)),
        "code_table": GLIM_NAME,
        "licence": "CC-BY-3.0 (Hartmann & Moosdorf 2012, PANGAEA 788537 / LiMW GIS)",
    }
    return arr, meta


def _glim_code_column(gdf) -> np.ndarray:
    cols = {c.lower(): c for c in gdf.columns}
    for key in ("xx", "glim", "litho", "lithology", "xx_desc"):
        if key not in cols:
            continue
        col = gdf[cols[key]]
        if key == "xx_desc":
            continue
        if col.dtype.kind in "iu":
            return col.to_numpy()
        out = np.zeros(len(gdf), dtype=np.int16)
        for i, val in enumerate(col.astype(str)):
            token = val.strip().lower()[:2]
            out[i] = GLIM_CODE.get(token, GLIM_CODE["nd"])
        return out
    raise SourceUnavailable(
        f"GLiM file has no xx/lithology column; columns={list(gdf.columns)}"
    )


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

@register
class LandCoverBuilder(FactorBuilder):
    name = "landcover"
    BANDS = tuple(
        BandSpec(f"lulc_frac_{k}", "fraction", "0-1", WC, group="settlement",
                 description=f"WorldCover class {v}")
        for k, v in LULC_CLASSES.items()
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        cache_dir = Path(cache_dir)
        npz_path = cache_dir / "worldcover" / f"{grid_token(grid)}.npz"
        json_path = npz_path.with_suffix(".json")
        if npz_path.exists() and json_path.exists():
            data = np.load(npz_path)
            bands = {f"lulc_frac_{k}": data[f"lulc_frac_{k}"].astype(np.float32) for k in LULC_CLASSES}
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            return FactorResult(bands, meta)

        hrefs = search_worldcover_hrefs(grid)
        if not hrefs:
            raise SourceUnavailable("no ESA WorldCover v200 items for this grid")
        packed = aggregate_worldcover(hrefs, grid)
        used = packed.pop("_used_ids").tolist()
        bands = packed
        shares = {
            k: float(np.nanmean(bands[f"lulc_frac_{k}"]))
            if np.isfinite(bands[f"lulc_frac_{k}"]).any() else 0.0
            for k in LULC_CLASSES
        }
        meta = {
            "source": WC,
            "collection": "esa-worldcover",
            "product_version": WC_VERSION,
            "year": WC_YEAR,
            "asset": "map",
            "aggregation": (
                "per-class binary mask (1=class, 0=other valid, nodata=0) "
                "warped with average resampling to the target grid; "
                "one item and one class at a time"
            ),
            "refine_factor": refine_factor(grid),
            "items": used,
            "class_shares_mean_frac": shares,
            "licence": "CC-BY-4.0 (ESA WorldCover)",
        }
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_path, **bands)
        json_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return FactorResult(bands, meta)


@register
class NdviBuilder(FactorBuilder):
    name = "ndvi"
    BANDS = (
        BandSpec("ndvi", "continuous", "-1..1",
                 "Sentinel-2 L2A dry-season median NDVI (window in meta)"),
    )

    def __init__(self, window: str = NDVI_WINDOW_DEFAULT, per_tile: int = NDVI_PER_TILE):
        self.window = window
        self.per_tile = per_tile

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        cache_dir = Path(cache_dir)
        token = f"{grid_token(grid)}_{self.window.replace('/', '-')}"
        out_npy = cache_dir / "ndvi" / f"{token}.npy"
        out_json = out_npy.with_suffix(".json")
        if out_npy.exists() and out_json.exists():
            arr = np.load(out_npy).astype(np.float32, copy=False)
            meta = json.loads(out_json.read_text(encoding="utf-8"))
            return FactorResult({"ndvi": arr}, meta)

        scene_dir = cache_dir / "ndvi" / "scenes" / token
        scene_dir.mkdir(parents=True, exist_ok=True)

        # Resume from a previous partial run without another STAC crawl when we
        # already have enough contributing scenes on disk (memory-safe path).
        paths, contributed, used = paths_from_scene_cache(scene_dir, self.per_tile)
        skipped_empty: list[str] = [p.stem for p in scene_dir.glob("*.empty")]
        offsets: dict[str, float] = {}
        if len(paths) >= max(3, self.per_tile):
            logger.info(
                "NDVI: assembling median from %d cached scenes (%d tiles), skipping STAC",
                len(paths), len(contributed),
            )
        else:
            items = search_s2_items(grid, self.window)
            if not items and not paths:
                raise SourceUnavailable(f"no Sentinel-2 L2A items in {self.window} for this grid")
            for idx, item in enumerate(items or []):
                tile = str(item.properties.get("s2:mgrs_tile") or "unknown")
                if not any(
                    contributed.get(str(x.properties.get("s2:mgrs_tile") or "unknown"), 0) < self.per_tile
                    for x in items[idx:]
                ):
                    break
                if contributed.get(tile, 0) >= self.per_tile:
                    continue
                sid = getattr(item, "id", "scene")
                npy = scene_dir / f"{sid}.npy"
                empty = scene_dir / f"{sid}.empty"
                if empty.exists():
                    if sid not in skipped_empty:
                        skipped_empty.append(sid)
                    continue
                if npy.exists():
                    if npy not in paths:
                        paths.append(npy)
                        used.append(sid)
                        contributed[tile] = contributed.get(tile, 0) + 1
                    continue
                try:
                    scl = _retry(
                        lambda it=item: read_s2_asset(it, "SCL", grid, Resampling.nearest),
                        f"SCL {sid}",
                    )
                except SourceUnavailable as exc:
                    logger.warning("skip %s: %s", sid, exc)
                    gc.collect()
                    continue
                if not scl_contributes(scl):
                    empty.write_text("", encoding="utf-8")
                    skipped_empty.append(sid)
                    logger.info("%s: 0 SCL-valid px (orbit sliver), not counted", sid)
                    del scl
                    gc.collect()
                    continue
                try:
                    b04 = _retry(
                        lambda it=item: read_s2_asset(it, "B04", grid, Resampling.average),
                        f"B04 {sid}",
                    )
                    b08 = _retry(
                        lambda it=item: read_s2_asset(it, "B08", grid, Resampling.average),
                        f"B08 {sid}",
                    )
                except SourceUnavailable as exc:
                    logger.warning("skip %s bands: %s", sid, exc)
                    del scl
                    gc.collect()
                    continue
                offset = s2_boa_offset_dn(item)
                offsets[sid] = offset
                take = contributing_take(scl, np.zeros(grid.shape, dtype=bool), valid=SCL_VALID)
                del scl
                ndvi = ndvi_from_dn(b08, b04, offset)
                del b04, b08
                ndvi = np.where(take, ndvi, np.nan).astype(np.float32)
                del take
                np.save(npy, ndvi)
                del ndvi
                gc.collect()
                paths.append(npy)
                used.append(sid)
                contributed[tile] = contributed.get(tile, 0) + 1
                logger.info("%s: contributing (%s %d/%d)", sid, tile, contributed[tile], self.per_tile)

        if not paths:
            raise SourceUnavailable(
                f"no contributing Sentinel-2 scenes in {self.window} "
                f"(skipped empty SCL: {len(skipped_empty)})"
            )
        arr = nanmedian_from_paths(paths, grid.shape)
        meta = {
            "source": "sentinel-2-l2a (Planetary Computer)",
            "window": self.window,
            "per_tile_contributing": self.per_tile,
            "scl_valid": list(SCL_VALID),
            "resampling": "B04/B08 average ~30 m, SCL nearest",
            "composite": "per-pixel nanmedian of contributing scenes",
            "boa_offset": "subtract 1000 DN if s2:processing_baseline >= 04.00 "
                          "and earthsearch:boa_offset_applied is not set",
            "offsets_dn": offsets,
            "scenes": used,
            "skipped_empty": skipped_empty,
            "contributed_per_tile": contributed,
            "licence": "Copernicus Sentinel data (open, ESA)",
        }
        out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_npy, arr)
        out_json.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return FactorResult({"ndvi": arr}, meta)


@register
class GeologyBuilder(FactorBuilder):
    name = "geology"
    BANDS = (
        BandSpec("geology_glim_class", "categorical", "GLiM xx code (int)",
                 "GLiM (Hartmann & Moosdorf 2012); code table in meta"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        cache_dir = Path(cache_dir)
        path = resolve_glim_path(cache_dir)
        if path is None:
            raise SourceUnavailable(GLIM_UNAVAILABLE)
        arr, extra = rasterize_glim(path, grid)
        meta = {
            "source": "GLiM / LiMW (Hartmann & Moosdorf 2012)",
            "code_table": GLIM_NAME,
            "xx": list(GLIM_XX),
            **extra,
        }
        return FactorResult({"geology_glim_class": arr}, meta)


@register
class SoilBuilder(FactorBuilder):
    name = "soil"
    BANDS = (
        BandSpec("soil_clay_pct", "continuous", "%", "ISRIC SoilGrids 250 m v2.0, 5-15 cm"),
        BandSpec("soil_sand_pct", "continuous", "%", "ISRIC SoilGrids 250 m v2.0, 5-15 cm"),
        BandSpec("soil_silt_pct", "continuous", "%", "ISRIC SoilGrids 250 m v2.0, 5-15 cm"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        cache_dir = Path(cache_dir)
        bands: dict[str, np.ndarray] = {}
        urls: dict[str, str] = {}
        for prop in SOIL_PROPS:
            tif = fetch_soilgrids_coverage(prop, grid, cache_dir)
            # WCS int16, 0 is nodata (holes / sea); mapped units are g/kg.
            gkg = warp_to_grid(str(tif), grid, Resampling.bilinear, src_nodata=0)
            bands[f"soil_{prop}_pct"] = gkg_to_percent(gkg)
            west, south, east, north = grid.bounds_wgs84(pad_deg=0.02)
            urls[prop] = SOIL_WCS.format(
                prop=prop, west=west, south=south, east=east, north=north
            )
        if not any(np.isfinite(a).any() for a in bands.values()):
            raise SourceUnavailable("SoilGrids WCS returned no valid 5-15 cm texture for this grid")
        meta = {
            "source": "ISRIC SoilGrids v2.0 WCS",
            "coverage": {p: f"{p}_5-15cm_mean" for p in SOIL_PROPS},
            "depth_cm": "5-15",
            "statistic": "mean",
            "mapped_units": "g/kg",
            "conversion_factor": SOIL_GKG_TO_PCT,
            "conventional_units": "% (g/100g)",
            "resampling": "bilinear to grid",
            "wcs_urls": urls,
            "licence": "CC-BY (ISRIC SoilGrids; Poggio et al. 2021)",
        }
        return FactorResult(bands, meta)
