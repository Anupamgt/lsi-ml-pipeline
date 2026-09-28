"""Terrain factors from Copernicus DEM GLO-30 (Planetary Computer ``cop-dem-glo-30``).

OWNER: Cursor agent "terrain". Implement ``TerrainBuilder.build``; keep ``BANDS``.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy.ndimage import correlate, distance_transform_edt

from lsi_vlm.stage_b.factors.base import (
    BandSpec,
    FactorBuilder,
    FactorResult,
    SourceUnavailable,
    register,
)
from lsi_vlm.stage_b.factors.grid import Grid, warp_to_grid

try:
    from lsi_vlm.tiles import STAC_BACKOFF_S, STAC_MAX_ATTEMPTS
except ImportError:  # pragma: no cover
    STAC_MAX_ATTEMPTS = 6
    STAC_BACKOFF_S = 5.0

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*_a, **_k):  # type: ignore[misc]
        def _wrap(fn):
            return fn
        if _a and callable(_a[0]) and not _k:
            return _a[0]
        return _wrap

logger = logging.getLogger(__name__)

SRC = "Copernicus DEM GLO-30 (cop-dem-glo-30, Planetary Computer)"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "cop-dem-glo-30"
LICENCE = (
    "Copernicus WorldDEM-30 (produced using Copernicus WorldDEM-30 "
    "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018; "
    "provided under COPERNICUS by the European Union and ESA). "
    "Accessed via Microsoft Planetary Computer (no API key)."
)
DEFAULT_PAD_M = 3000.0
DEFAULT_CHANNEL_M2 = 1_000_000.0  # 1 km²
TAN_BETA_EPS = 1e-6
FILL_EPS = 1e-4
FLAT_SLOPE_DEG = 1e-6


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
    raise SourceUnavailable(f"{what} failed after {STAC_MAX_ATTEMPTS} attempts: {last}")


def expand_grid(grid: Grid, pad_px: int) -> Grid:
    """Return ``grid`` grown by ``pad_px`` cells on every side (same res/CRS)."""
    if pad_px <= 0:
        return grid
    pad_m = pad_px * grid.res
    left, _bottom, _right, top = grid.bounds
    return Grid(
        crs=grid.crs,
        transform=from_origin(left - pad_m, top + pad_m, grid.res, grid.res),
        width=grid.width + 2 * pad_px,
        height=grid.height + 2 * pad_px,
    )


def crop_pad(arr: np.ndarray, pad_px: int) -> np.ndarray:
    if pad_px <= 0:
        return arr
    return arr[pad_px:-pad_px, pad_px:-pad_px]


def _grid_token(grid: Grid) -> str:
    t = grid.transform
    crs = str(grid.crs).replace(":", "").replace("/", "_")
    return f"{crs}_{grid.width}x{grid.height}_{t.c:.2f}_{t.f:.2f}_{grid.res:.2f}"


def _asset_href(item: Any) -> str:
    for key in ("data", "elevation"):
        if key in item.assets:
            return item.assets[key].href
    if not item.assets:
        raise SourceUnavailable(f"{item.id}: no STAC assets")
    return next(iter(item.assets.values())).href


def search_cop_dem_items(bbox_wgs84: tuple[float, float, float, float]) -> list[Any]:
    """STAC search for ``cop-dem-glo-30``; signed in-place. Retried on throttle."""
    import planetary_computer as pc
    from pystac_client import Client

    def _search():
        cat = Client.open(STAC_URL, modifier=pc.sign_inplace)
        items = list(cat.search(collections=[COLLECTION], bbox=list(bbox_wgs84)).items())
        return items

    items = _retry(_search, "cop-dem-glo-30 STAC search")
    items.sort(key=lambda it: it.id)
    return items


def fetch_copernicus_dem(grid: Grid, cache_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Mosaic COP-DEM GLO-30 onto ``grid`` (bilinear). Caches warped tiles + mosaic."""
    cache = Path(cache_dir) / COLLECTION
    cache.mkdir(parents=True, exist_ok=True)
    token = _grid_token(grid)
    mosaic_path = cache / f"mosaic_{token}.npy"
    meta_path = cache / f"mosaic_{token}.json"
    if mosaic_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return np.load(mosaic_path, allow_pickle=False), meta

    bbox = grid.bounds_wgs84(pad_deg=0.02)
    items = search_cop_dem_items(bbox)
    if not items:
        raise SourceUnavailable(f"no {COLLECTION} coverage for bbox {bbox}")

    mosaic = grid.empty()
    item_ids: list[str] = []
    datetimes: list[str] = []
    for item in items:
        tile_path = cache / f"{item.id}_{token}.npy"
        if tile_path.is_file():
            arr = np.load(tile_path, allow_pickle=False)
        else:
            href = _asset_href(item)
            arr = _retry(
                lambda h=href: warp_to_grid(h, grid, Resampling.bilinear),
                f"warp {item.id}",
            )
            np.save(tile_path, arr)
        mosaic = np.where(np.isfinite(mosaic), mosaic, arr)
        item_ids.append(item.id)
        dt = item.properties.get("datetime") or item.properties.get("start_datetime")
        datetimes.append(str(dt) if dt is not None else "")

    if not np.isfinite(mosaic).any():
        raise SourceUnavailable(f"{COLLECTION} tiles {item_ids} warped to all-NaN")

    meta = {
        "collection": COLLECTION,
        "stac_url": STAC_URL,
        "item_ids": item_ids,
        "item_datetimes": datetimes,
        "bbox_wgs84": list(bbox),
        "licence": LICENCE,
        "resampling": "bilinear",
    }
    np.save(mosaic_path, mosaic)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return mosaic, meta


def horn_slope_aspect(dem: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horn (1981) slope (deg) and aspect sin/cos (0 on flats). ``res`` in metres."""
    z = dem.astype(np.float64, copy=False)
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / (8.0 * res)
    ky = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / (8.0 * res)
    dz_dx = correlate(z, kx, mode="nearest")
    dz_dy = correlate(z, ky, mode="nearest")  # +y = north
    slope_ratio = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy)
    slope_deg = np.degrees(np.arctan(slope_ratio)).astype(np.float32)
    # Downhill aspect: 0 = north, π/2 = east (GIS).
    aspect = np.arctan2(-dz_dx, -dz_dy)
    aspect_sin = np.sin(aspect).astype(np.float32)
    aspect_cos = np.cos(aspect).astype(np.float32)
    flat = (~np.isfinite(dem)) | (slope_deg < FLAT_SLOPE_DEG)
    aspect_sin[flat] = 0.0
    aspect_cos[flat] = 0.0
    slope_deg[~np.isfinite(dem)] = np.nan
    return slope_deg, aspect_sin, aspect_cos


def riley_tri(dem: np.ndarray) -> np.ndarray:
    """Riley et al. (1999) TRI: sqrt of sum of squared 8-neighbour residuals."""
    z = dem.astype(np.float64, copy=False)
    h, w = z.shape
    p = np.pad(z, 1, mode="edge")
    acc = np.zeros((h, w), dtype=np.float64)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            acc += (p[1 + di:1 + di + h, 1 + dj:1 + dj + w] - z) ** 2
    tri = np.sqrt(acc).astype(np.float32)
    tri[~np.isfinite(dem)] = np.nan
    return tri


@njit(cache=True)
def _priority_flood(dem, valid, eps):
    """Barnes-style priority-flood with epsilon so every cell drains (D8)."""
    h, w = dem.shape
    filled = dem.copy()
    closed = np.zeros((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            if not valid[i, j]:
                closed[i, j] = 1
    # Dummy entry so Numba can type the list as list((float64, int64)).
    heap = [(0.0, 0)]
    heap.pop()
    for i in range(h):
        for j in (0, w - 1):
            if valid[i, j] and closed[i, j] == 0:
                heapq.heappush(heap, (filled[i, j], i * w + j))
                closed[i, j] = 1
    for j in range(1, w - 1):
        for i in (0, h - 1):
            if valid[i, j] and closed[i, j] == 0:
                heapq.heappush(heap, (filled[i, j], i * w + j))
                closed[i, j] = 1
    if valid.size != valid.sum():
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if closed[i, j]:
                    continue
                edge = False
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        if not valid[i + di, j + dj]:
                            edge = True
                            break
                    if edge:
                        break
                if edge:
                    heapq.heappush(heap, (filled[i, j], i * w + j))
                    closed[i, j] = 1
    di8 = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
    dj8 = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)
    while heap:
        val, idx = heapq.heappop(heap)
        i = idx // w
        j = idx - i * w
        for k in range(8):
            ni = i + di8[k]
            nj = j + dj8[k]
            if ni < 0 or ni >= h or nj < 0 or nj >= w:
                continue
            if closed[ni, nj]:
                continue
            closed[ni, nj] = 1
            z = filled[ni, nj]
            if z < val + eps:
                z = val + eps
                filled[ni, nj] = z
            heapq.heappush(heap, (z, ni * w + nj))
    return filled


@njit(cache=True)
def _d8_flow_acc(filled, valid, res, cell_area):
    """D8 steepest descent, then contributing area (m²) high-to-low."""
    h, w = filled.shape
    dest = np.empty(h * w, dtype=np.int32)
    for i in range(h * w):
        dest[i] = i
    sqrt2 = math.sqrt(2.0)
    di8 = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
    dj8 = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)
    dist = np.array([1.0, sqrt2, 1.0, sqrt2, 1.0, sqrt2, 1.0, sqrt2])
    for i in range(h):
        for j in range(w):
            if not valid[i, j]:
                continue
            z = filled[i, j]
            best = 0.0
            found = False
            best_t = i * w + j
            for k in range(8):
                ni = i + di8[k]
                nj = j + dj8[k]
                if ni < 0 or ni >= h or nj < 0 or nj >= w:
                    continue
                if not valid[ni, nj]:
                    continue
                drop = (z - filled[ni, nj]) / (dist[k] * res)
                if drop > best or (not found and drop > 0.0):
                    if drop > 0.0:
                        best = drop
                        best_t = ni * w + nj
                        found = True
            if found:
                dest[i * w + j] = best_t
    acc = np.zeros(h * w, dtype=np.float64)
    n = h * w
    valid_r = valid.ravel()
    for i in range(n):
        if valid_r[i]:
            acc[i] = cell_area
    order = np.argsort(-filled.ravel())
    for t in range(n):
        k = order[t]
        if not valid_r[k]:
            continue
        d = dest[k]
        if d != k:
            acc[d] += acc[k]
    return acc.reshape(h, w)


def _fill_and_accumulate(dem: np.ndarray, res: float, fill_eps: float) -> np.ndarray:
    valid = np.isfinite(dem)
    if not valid.any():
        return np.full(dem.shape, np.nan, dtype=np.float64)
    dem64 = np.where(valid, dem.astype(np.float64), np.inf).astype(np.float64)
    valid_u8 = valid.astype(np.uint8)
    filled = _priority_flood(dem64, valid_u8, fill_eps)
    cell_area = float(res) * float(res)
    acc = _d8_flow_acc(filled, valid_u8, float(res), cell_area)
    acc[~valid] = np.nan
    return acc


def derive_terrain(
    dem: np.ndarray,
    res: float,
    *,
    channel_threshold_m2: float = DEFAULT_CHANNEL_M2,
    tan_beta_eps: float = TAN_BETA_EPS,
    fill_eps: float = FILL_EPS,
) -> dict[str, np.ndarray]:
    """All terrain bands from an elevation array on a projected metre grid."""
    slope_deg, aspect_sin, aspect_cos = horn_slope_aspect(dem, res)
    tri = riley_tri(dem)
    acc_m2 = _fill_and_accumulate(dem, res, fill_eps)
    beta = np.radians(slope_deg.astype(np.float64))
    tanb = np.maximum(np.tan(beta), tan_beta_eps)
    a = acc_m2 / res  # specific catchment area (m² / m)
    with np.errstate(divide="ignore", invalid="ignore"):
        twi = np.log(a / tanb)
        spi = np.log(a * tanb + 1.0)
        sinb = np.sin(beta)
        sti = (a / 22.13) ** 0.6 * (sinb / 0.0896) ** 1.3
        flow_log = np.log10(np.maximum(acc_m2, 1.0))
    valid = np.isfinite(dem)
    channels = valid & np.isfinite(acc_m2) & (acc_m2 >= channel_threshold_m2)
    dist = np.full(dem.shape, np.nan, dtype=np.float32)
    if channels.any():
        inv = np.ones(dem.shape, dtype=np.uint8)
        inv[channels] = 0
        dist = (distance_transform_edt(inv) * res).astype(np.float32)
        dist[~valid] = np.nan

    def _f32(x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float32)
        out[~valid] = np.nan
        return out

    return {
        "elevation_m": _f32(dem),
        "slope_deg": _f32(slope_deg),
        "aspect_sin": _f32(aspect_sin),
        "aspect_cos": _f32(aspect_cos),
        "tri": _f32(tri),
        "twi": _f32(twi),
        "spi": _f32(spi),
        "sti": _f32(sti),
        "flow_acc_log10_m2": _f32(flow_log),
        "dist_drainage_m": dist,
    }


@register
class TerrainBuilder(FactorBuilder):
    name = "terrain"
    BANDS = (
        BandSpec("elevation_m", "continuous", "m", SRC),
        BandSpec("slope_deg", "continuous", "deg", SRC),
        BandSpec("aspect_sin", "continuous", "-", SRC, description="sin(aspect); flat = 0"),
        BandSpec("aspect_cos", "continuous", "-", SRC, description="cos(aspect); flat = 0"),
        BandSpec("tri", "continuous", "m", SRC, description="Riley terrain ruggedness index"),
        BandSpec("twi", "continuous", "-", SRC, description="ln(a / tan beta)"),
        BandSpec("spi", "continuous", "-", SRC, description="ln(a * tan beta + 1)"),
        BandSpec("sti", "continuous", "-", SRC, description="(a/22.13)^0.6 (sin beta/0.0896)^1.3"),
        BandSpec("flow_acc_log10_m2", "continuous", "log10 m2", SRC),
        BandSpec("dist_drainage_m", "continuous", "m", SRC,
                 description="distance to DEM-derived channels (flow-acc threshold in meta)"),
    )

    def __init__(
        self,
        pad_m: float = DEFAULT_PAD_M,
        channel_threshold_m2: float = DEFAULT_CHANNEL_M2,
        tan_beta_eps: float = TAN_BETA_EPS,
        fill_eps: float = FILL_EPS,
    ) -> None:
        self.pad_m = float(pad_m)
        self.channel_threshold_m2 = float(channel_threshold_m2)
        self.tan_beta_eps = float(tan_beta_eps)
        self.fill_eps = float(fill_eps)

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        pad_px = int(math.ceil(self.pad_m / grid.res)) if grid.res > 0 else 0
        pgrid = expand_grid(grid, pad_px)
        t0 = time.perf_counter()
        dem, src_meta = fetch_copernicus_dem(pgrid, cache_dir)
        fetch_s = time.perf_counter() - t0
        if dem.shape != pgrid.shape:
            raise SourceUnavailable(
                f"DEM shape {dem.shape} != padded grid {pgrid.shape}"
            )
        t1 = time.perf_counter()
        bands = derive_terrain(
            dem,
            pgrid.res,
            channel_threshold_m2=self.channel_threshold_m2,
            tan_beta_eps=self.tan_beta_eps,
            fill_eps=self.fill_eps,
        )
        derive_s = time.perf_counter() - t1
        cropped = {name: crop_pad(arr, pad_px) for name, arr in bands.items()}
        meta = {
            **src_meta,
            "pad_m": self.pad_m,
            "pad_px": pad_px,
            "channel_threshold_m2": self.channel_threshold_m2,
            "tan_beta_eps": self.tan_beta_eps,
            "fill_eps": self.fill_eps,
            "slope_method": "Horn 1981",
            "tri_method": "Riley et al. 1999",
            "flow": "priority-flood (epsilon) + D8; contributing area m2",
            "twi": "ln(a / tan beta), a = acc_m2 / cell_width, tan beta >= tan_beta_eps",
            "spi": "ln(a * tan beta + 1)",
            "sti": "(a/22.13)^0.6 * (sin beta / 0.0896)^1.3",
            "dist_drainage": "euclidean to cells with flow_acc >= channel_threshold_m2",
            "fetch_seconds": round(fetch_s, 2),
            "derive_seconds": round(derive_s, 2),
            "licence": src_meta.get("licence", LICENCE),
        }
        return FactorResult(cropped, meta)
