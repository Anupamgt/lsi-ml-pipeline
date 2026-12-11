"""Climate, seismic, tectonic and road factors from global sources.

OWNER: Cursor agent "hazards". Four builders; ``BANDS`` are the public contract.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlencode

import geopandas as gpd
import httpx
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds as window_from_bounds
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, box

from lsi_vlm.stage_b.factors.base import BandSpec, FactorBuilder, FactorResult, SourceUnavailable, register
from lsi_vlm.stage_b.factors.grid import Grid, warp_to_grid

try:
    from lsi_vlm.tiles import STAC_BACKOFF_S, STAC_MAX_ATTEMPTS
except ImportError:  # pragma: no cover
    STAC_MAX_ATTEMPTS = 6
    STAC_BACKOFF_S = 5.0

logger = logging.getLogger(__name__)

USER_AGENT = "lsi-vlm-b4-hazards/1.0 (research; IIT Patna landslide susceptibility)"
HEADERS = {"User-Agent": USER_AGENT}

CHIRPS_ANNUAL_URL = (
    "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.{year}.tif"
)
USGS_FDSN = "https://earthquake.usgs.gov/fdsnws/event/1/query"
USGS_COUNT = "https://earthquake.usgs.gov/fdsnws/event/1/count"
GEM_FAULTS_URL = (
    "https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/"
    "master/geojson/gem_active_faults_harmonized.geojson"
)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# Public mirrors tried in order when the primary returns 429/5xx (tile cache is
# keyed by the query, so a success on any mirror is reused).
OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
)

# OSM highways kept as "roads". Footway/path/steps (and similar) are excluded.
HIGHWAY_TYPES: tuple[str, ...] = (
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential",
    "living_street", "service", "track",
)

USGS_PAGE_LIMIT = 20_000
EDT_MAX_CELLS = 2_500_000
DENSITY_MAX_CELLS = 80_000
OVERPASS_TILE_DEG = 0.25
OVERPASS_TILE_OVERLAP_DEG = 0.01
OVERPASS_MIN_TILE_DEG = 0.015
OVERPASS_TILE_PAUSE_S = 2.0

# 2D Epanechnikov (Silverman): K(u)=(2/π)(1-u²) for u=d/h≤1, integrates to 1 over the unit disk.
KERNEL_NAME = "epanechnikov_2d"


def _retry(fn, what: str, attempts: int = STAC_MAX_ATTEMPTS):
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except httpx.HTTPStatusError as exc:
            last = exc
            code = exc.response.status_code if exc.response is not None else 0
            if code == 404:
                raise
            if code not in (429, 500, 502, 503, 504) or attempt + 1 >= attempts:
                raise
            delay = STAC_BACKOFF_S * (2 ** attempt)
            logger.info("%s HTTP %s; retrying in %.0fs", what, code, delay)
            time.sleep(delay)
        except Exception as exc:  # network / GDAL / JSON
            last = exc
            if attempt + 1 >= attempts:
                break
            delay = STAC_BACKOFF_S * (2 ** attempt)
            logger.info("%s failed (%s); retrying in %.0fs", what, exc, delay)
            time.sleep(delay)
    raise RuntimeError(f"{what} failed after {attempts} attempts: {last}") from last


def _client(**kw) -> httpx.Client:
    timeout = httpx.Timeout(180.0, connect=30.0)
    return httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True, **kw)


def _download_file(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest`` (skipped if the file already exists)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    def _do() -> None:
        with _client() as client, client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_bytes(1024 * 1024):
                    f.write(chunk)
        tmp.replace(dest)

    _retry(_do, f"GET {url}")
    return dest


def _http_get(url: str, params: dict[str, Any] | None = None) -> httpx.Response:
    def _do() -> httpx.Response:
        with _client() as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp

    return _retry(_do, f"GET {url}")


def _http_post(url: str, content: str, extra_headers: dict[str, str] | None = None,
               attempts: int = STAC_MAX_ATTEMPTS) -> httpx.Response:
    def _do() -> httpx.Response:
        headers = dict(HEADERS)
        if extra_headers:
            headers.update(extra_headers)
        with _client() as client:
            resp = client.post(url, content=content.encode("utf-8"), headers=headers)
            resp.raise_for_status()
            return resp

    return _retry(_do, f"POST {url}", attempts=attempts)


def _cache_key(*parts: Any) -> str:
    blob = "|".join(str(p) for p in parts)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _pad_wgs84(grid: Grid, pad_m: float) -> tuple[float, float, float, float]:
    w, s, e, n = grid.bounds_wgs84()
    lat_c = 0.5 * (s + n)
    pad_lat = pad_m / 111_320.0
    pad_lon = pad_m / (111_320.0 * max(np.cos(np.radians(lat_c)), 0.15))
    return (w - pad_lon, s - pad_lat, e + pad_lon, n + pad_lat)


def _round_bbox(bounds: tuple[float, float, float, float], step: float = 0.05,
                pad: float = 0.1) -> tuple[float, float, float, float]:
    w, s, e, n = bounds
    w = float(np.floor((w - pad) / step) * step)
    s = float(np.floor((s - pad) / step) * step)
    e = float(np.ceil((e + pad) / step) * step)
    n = float(np.ceil((n + pad) / step) * step)
    return w, s, e, n


def _gdal_env() -> rasterio.Env:
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_HTTP_UNSAFESSL="NO",
        GDAL_HTTP_USERAGENT=USER_AGENT,
    )


def _open_raster(path_or_url: str):
    """Open a local path or HTTP GeoTIFF (vsicurl)."""
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        return rasterio.open(f"/vsicurl/{path_or_url}")
    return rasterio.open(path_or_url)


def _window_read_to_cache(src_path: str, bounds_wgs84: tuple[float, float, float, float],
                          dest: Path) -> Path:
    """Read ``bounds`` (WGS84) from a GeoTIFF and write a tiny cached window."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _gdal_env():
        with _open_raster(src_path) as src:
            src_crs = src.crs
            src_epsg = src_crs.to_epsg() if src_crs is not None else 4326
            if src_crs is not None and src_epsg not in (4326, None):
                from rasterio.warp import transform_bounds
                rb = transform_bounds("EPSG:4326", src_crs, *bounds_wgs84, densify_pts=21)
            else:
                rb = bounds_wgs84
            win = window_from_bounds(*rb, transform=src.transform)
            win = Window(win.col_off - 2, win.row_off - 2, win.width + 4, win.height + 4)
            full = Window(0, 0, src.width, src.height)
            win = win.intersection(full)
            if win.width <= 0 or win.height <= 0:
                raise SourceUnavailable(f"no coverage in {src_path} for {bounds_wgs84}")
            win = win.round_offsets().round_lengths()
            data = src.read(1, window=win).astype(np.float32)
            transform = src.window_transform(win)
            nodata = src.nodata
            profile = src.profile.copy()
    if nodata is not None:
        data = np.where(data == nodata, np.nan, data).astype(np.float32)
    for k in ("blockxsize", "blockysize", "tiled", "photometric", "overviews"):
        profile.pop(k, None)
    if profile.get("crs") is None:
        profile["crs"] = "EPSG:4326"
    profile.update(
        driver="GTiff", height=int(win.height), width=int(win.width), count=1,
        dtype="float32", transform=transform, nodata=np.nan, compress="deflate",
    )
    tmp = dest.with_name(dest.name + ".part")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data, 1)
    tmp.replace(dest)
    return dest


def fetch_chirps_year(year: int, cache_dir: Path,
                      bounds_wgs84: tuple[float, float, float, float]) -> Path:
    """Local windowed GeoTIFF of one CHIRPS v2.0 annual total (cached)."""
    w, s, e, n = _round_bbox(bounds_wgs84)
    cache = cache_dir / "chirps" / f"chirps-v2.0.{year}_{w:.3f}_{s:.3f}_{e:.3f}_{n:.3f}.tif"
    if cache.exists() and cache.stat().st_size > 0:
        return cache
    url = CHIRPS_ANNUAL_URL.format(year=year)
    full = cache_dir / "chirps" / f"chirps-v2.0.{year}.tif"

    def _from_url() -> Path:
        return _window_read_to_cache(url, (w, s, e, n), cache)

    try:
        return _retry(_from_url, f"CHIRPS {year} window", attempts=3)
    except httpx.HTTPStatusError:
        raise
    except Exception as exc:
        logger.info("CHIRPS %s windowed HTTP read failed (%s); caching the full tif", year, exc)

    if not full.exists():
        try:
            _download_file(url, full)
        except httpx.HTTPStatusError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                raise FileNotFoundError(url) from exc
            raise
    return _window_read_to_cache(str(full), (w, s, e, n), cache)


def fetch_usgs_events(
    bbox_wgs84: tuple[float, float, float, float],
    min_magnitude: float,
    start: str,
    end: str,
    cache_dir: Path,
) -> list[tuple[float, float]]:
    """USGS FDSN epicentres as (lon, lat). Paginated if the hit count exceeds 20 000."""
    w, s, e, n = bbox_wgs84
    key = _cache_key("usgs", w, s, e, n, min_magnitude, start, end)
    cache = cache_dir / "usgs" / f"eq_{key}.json"
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return [(float(a), float(b)) for a, b in raw]

    def _count(t0: str, t1: str) -> int:
        params = {
            "starttime": t0,
            "endtime": t1,
            "minmagnitude": min_magnitude,
            "minlongitude": w,
            "minlatitude": s,
            "maxlongitude": e,
            "maxlatitude": n,
        }
        text = _http_get(USGS_COUNT, params).text.strip()
        return int(float(text))

    def _page(t0: str, t1: str) -> list[tuple[float, float]]:
        n_hits = _count(t0, t1)
        if n_hits == 0:
            return []
        if n_hits > USGS_PAGE_LIMIT:
            t0d = datetime.fromisoformat(t0.replace("Z", "+00:00"))
            t1d = datetime.fromisoformat(t1.replace("Z", "+00:00"))
            if t1d <= t0d:
                raise SourceUnavailable(f"USGS: {n_hits} events in an unsplittable window {t0}–{t1}")
            mid = t0d + (t1d - t0d) / 2
            mid_s = mid.strftime("%Y-%m-%dT%H:%M:%S")
            return _page(t0, mid_s) + _page(mid_s, t1)
        params = {
            "format": "geojson",
            "starttime": t0,
            "endtime": t1,
            "minmagnitude": min_magnitude,
            "minlongitude": w,
            "minlatitude": s,
            "maxlongitude": e,
            "maxlatitude": n,
            "limit": USGS_PAGE_LIMIT,
            "orderby": "time-asc",
        }
        data = _http_get(USGS_FDSN, params).json()
        out: list[tuple[float, float]] = []
        for feat in data.get("features", []):
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if len(coords) >= 2:
                out.append((float(coords[0]), float(coords[1])))
        return out

    try:
        events = _page(start, end)
    except SourceUnavailable:
        raise
    except Exception as exc:
        raise SourceUnavailable(f"USGS FDSN unreachable: {exc}") from exc

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(events), encoding="utf-8")
    return events


def fetch_gem_faults(cache_dir: Path) -> Path:
    """Local copy of the GEM Global Active Faults harmonized GeoJSON."""
    dest = cache_dir / "gem" / "gem_active_faults_harmonized.geojson"
    try:
        return _download_file(GEM_FAULTS_URL, dest)
    except Exception as exc:
        if dest.exists() and dest.stat().st_size > 0:
            logger.warning("GEM download failed (%s); using cached copy", exc)
            return dest
        raise SourceUnavailable(f"GEM Global Active Faults unreachable: {exc}") from exc


def fetch_osm_highways(
    bbox_wgs84: tuple[float, float, float, float],
    cache_dir: Path,
    highway_types: Sequence[str] = HIGHWAY_TYPES,
    overpass_url: str = OVERPASS_URL,
) -> list[list[tuple[float, float]]]:
    """OSM highway ways as lon/lat polylines, tiled Overpass requests, cached."""
    w, s, e, n = (float(x) for x in bbox_wgs84)
    # Aggregate cache key ignores the mirror URL so retries share one file.
    key = _cache_key("osm", w, s, e, n, ",".join(highway_types))
    cache = cache_dir / "osm" / f"roads_{key}.json"
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return [[(float(a), float(b)) for a, b in line] for line in raw]

    regex = "|".join(highway_types)
    tiles = _wgs84_tiles(w, s, e, n, step=OVERPASS_TILE_DEG, overlap=OVERPASS_TILE_OVERLAP_DEG)
    ways: dict[int, list[tuple[float, float]]] = {}
    mirrors = (overpass_url,) + tuple(m for m in OVERPASS_MIRRORS if m != overpass_url)
    logger.info("OSM Overpass: %d tiles for bbox (%.3f,%.3f)–(%.3f,%.3f)", len(tiles), w, s, e, n)
    for i, (tw, ts, te, tn) in enumerate(tiles, start=1):
        logger.info("OSM tile %d/%d (%.3f,%.3f)–(%.3f,%.3f)", i, len(tiles), tw, ts, te, tn)
        for way_id, coords in _overpass_tile_ways(
            float(tw), float(ts), float(te), float(tn), regex, cache_dir, mirrors
        ):
            ways[way_id] = coords
        # Drop intermediate payloads; keep only compact polylines.
        if i % 8 == 0:
            logger.info("OSM progress: %d ways so far", len(ways))

    lines = list(ways.values())
    del ways
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(lines), encoding="utf-8")
    return lines


def _overpass_query_text(tw: float, ts: float, te: float, tn: float, regex: str) -> str:
    return (
        f"[out:json][timeout:180];\n"
        f'(way["highway"~"^({regex})$"]({ts:.6f},{tw:.6f},{tn:.6f},{te:.6f}););\n'
        f"out geom;"
    )


def _ways_from_overpass_payload(payload: dict[str, Any]) -> list[tuple[int, list[tuple[float, float]]]]:
    out: list[tuple[int, list[tuple[float, float]]]] = []
    for el in payload.get("elements", []):
        if el.get("type") != "way":
            continue
        geom = el.get("geometry") or []
        if len(geom) < 2:
            continue
        coords = [(float(n_["lon"]), float(n_["lat"])) for n_ in geom]
        out.append((int(el["id"]), coords))
    return out


def _overpass_post_once(url: str, query: str) -> dict[str, Any]:
    resp = _http_post(url, query, {"Content-Type": "text/plain"}, attempts=2)
    payload = resp.json()
    if "elements" not in payload:
        raise SourceUnavailable(f"Overpass error: {payload.get('remark') or payload}")
    return payload


def _overpass_tile_ways(
    tw: float, ts: float, te: float, tn: float,
    regex: str, cache_dir: Path, mirrors: Sequence[str],
    min_span: float = OVERPASS_MIN_TILE_DEG,
) -> list[tuple[int, list[tuple[float, float]]]]:
    """Fetch one bbox tile; return compact (id, coords) ways. Cached on disk."""
    query = _overpass_query_text(tw, ts, te, tn, regex)
    tile_cache = cache_dir / "osm" / f"ways_{_cache_key(query)}.json"
    legacy = cache_dir / "osm" / f"tile_{_cache_key(query)}.json"
    if tile_cache.exists():
        raw = json.loads(tile_cache.read_text(encoding="utf-8"))
        return [(int(i), [(float(a), float(b)) for a, b in coords]) for i, coords in raw]
    if legacy.exists():
        # Convert a previous full Overpass payload cache to the compact form.
        ways = _ways_from_overpass_payload(json.loads(legacy.read_text(encoding="utf-8")))
        tile_cache.parent.mkdir(parents=True, exist_ok=True)
        tile_cache.write_text(json.dumps(ways), encoding="utf-8")
        return ways

    time.sleep(OVERPASS_TILE_PAUSE_S)
    span = max(te - tw, tn - ts)
    can_split = span > min_span + 1e-9
    last_exc: Exception | None = None
    for mirror in mirrors:
        try:
            payload = _overpass_post_once(mirror, query)
            ways = _ways_from_overpass_payload(payload)
            del payload
            tile_cache.parent.mkdir(parents=True, exist_ok=True)
            tile_cache.write_text(json.dumps(ways), encoding="utf-8")
            return ways
        except Exception as exc:
            last_exc = exc
            logger.info("Overpass %s failed for (%.3f,%.3f)–(%.3f,%.3f): %s",
                        mirror, tw, ts, te, tn, exc)
            continue

    if not can_split:
        raise SourceUnavailable(
            f"Overpass unreachable for tile {(tw, ts, te, tn)}: {last_exc}"
        ) from last_exc

    logger.info("Overpass tile (%.3f,%.3f)–(%.3f,%.3f) splitting after mirror failures",
                tw, ts, te, tn)
    mid_lon, mid_lat = 0.5 * (tw + te), 0.5 * (ts + tn)
    merged: dict[int, list[tuple[float, float]]] = {}
    for part in (
        (tw, ts, mid_lon, mid_lat),
        (mid_lon, ts, te, mid_lat),
        (tw, mid_lat, mid_lon, tn),
        (mid_lon, mid_lat, te, tn),
    ):
        for way_id, coords in _overpass_tile_ways(*part, regex, cache_dir, mirrors, min_span):
            merged[way_id] = coords
    ways = list(merged.items())
    tile_cache.parent.mkdir(parents=True, exist_ok=True)
    tile_cache.write_text(json.dumps(ways), encoding="utf-8")
    return ways


def _wgs84_tiles(w: float, s: float, e: float, n: float, step: float, overlap: float
                 ) -> list[tuple[float, float, float, float]]:
    tiles: list[tuple[float, float, float, float]] = []
    lat = s
    while lat < n - 1e-12:
        lat2 = min(lat + step, n)
        lon = w
        while lon < e - 1e-12:
            lon2 = min(lon + step, e)
            tiles.append((
                max(w, lon - overlap), max(s, lat - overlap),
                min(e, lon2 + overlap), min(n, lat2 + overlap),
            ))
            lon = lon2
        lat = lat2
    return tiles or [(w, s, e, n)]


def _lonlat_to_xy(lon: np.ndarray, lat: np.ndarray, grid: Grid) -> np.ndarray:
    t = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x, y = t.transform(lon, lat)
    return np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])


def _lines_from_lonlat(lines: Iterable[Sequence[tuple[float, float]]], grid: Grid) -> list[LineString]:
    out: list[LineString] = []
    for coords in lines:
        if len(coords) < 2:
            continue
        arr = np.asarray(coords, dtype=np.float64)
        xy = _lonlat_to_xy(arr[:, 0], arr[:, 1], grid)
        if not np.isfinite(xy).all():
            continue
        geom = LineString(xy)
        if geom.is_empty or geom.length == 0:
            continue
        out.append(geom)
    return out


def _clip_lines(geoms: Sequence[LineString | MultiLineString], envelope) -> list[LineString]:
    clipped: list[LineString] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        c = g.intersection(envelope)
        if c.is_empty:
            continue
        if c.geom_type == "LineString":
            clipped.append(c)
        elif c.geom_type == "MultiLineString":
            clipped.extend(x for x in c.geoms if not x.is_empty and x.length > 0)
        elif c.geom_type == "GeometryCollection":
            for sub in c.geoms:
                if sub.geom_type == "LineString" and not sub.is_empty:
                    clipped.append(sub)
                elif sub.geom_type == "MultiLineString":
                    clipped.extend(x for x in sub.geoms if not x.is_empty)
    return clipped


def _working_grid(grid: Grid, pad_m: float, max_cells: int = EDT_MAX_CELLS) -> Grid:
    """Padded grid whose pixels stay aligned with ``grid`` (exact crop, no warp)."""
    res = float(grid.res)
    pad_px = int(np.ceil(pad_m / res))
    left = grid.transform.c - pad_px * res
    top = grid.transform.f + pad_px * res
    width = grid.width + 2 * pad_px
    height = grid.height + 2 * pad_px
    while width * height > max_cells:
        res *= 2.0
        pad_px = int(np.ceil(pad_m / res))
        left = grid.transform.c - pad_px * res
        top = grid.transform.f + pad_px * res
        width = int(np.ceil(grid.width * grid.res / res)) + 2 * pad_px
        height = int(np.ceil(grid.height * grid.res / res)) + 2 * pad_px
    return Grid(grid.crs, from_origin(left, top, res, res), width, height)


def _reproject_to_grid(src: np.ndarray, src_grid: Grid, dst: Grid,
                       resampling: Resampling = Resampling.bilinear,
                       fill: float = np.nan) -> np.ndarray:
    dest = np.full(dst.shape, fill, dtype=np.float32)
    reproject(
        source=np.asarray(src, dtype=np.float32),
        destination=dest,
        src_transform=src_grid.transform,
        src_crs=src_grid.crs,
        dst_transform=dst.transform,
        dst_crs=dst.crs,
        src_nodata=np.nan if not np.isfinite(fill) else None,
        dst_nodata=np.nan if not np.isfinite(fill) else None,
        resampling=resampling,
    )
    return dest


def distance_to_lines(geoms: Sequence[LineString], grid: Grid, pad_m: float
                      ) -> tuple[np.ndarray, bool, dict[str, Any]]:
    """Euclidean distance (m) to rasterised lines on a padded working grid, then warped back."""
    work = _working_grid(grid, pad_m)
    envelope = box(work.bounds[0], work.bounds[1], work.bounds[2], work.bounds[3])
    lines = _clip_lines(geoms, envelope)
    meta = {"working_res_m": work.res, "n_segments": len(lines), "pad_m": pad_m}
    if not lines:
        return np.full(grid.shape, pad_m, dtype=np.float32), True, meta

    mask = rasterize(
        ((g, 1) for g in lines),
        out_shape=work.shape,
        transform=work.transform,
        fill=0,
        default_value=1,
        dtype=np.uint8,
        all_touched=True,
    )
    if int(mask.max()) == 0:
        return np.full(grid.shape, pad_m, dtype=np.float32), True, meta

    edt = distance_transform_edt(1 - mask, sampling=work.res).astype(np.float32)
    np.minimum(edt, pad_m, out=edt)
    same_res = abs(work.res - grid.res) < 1e-6
    if same_res:
        col_off = int(round((grid.transform.c - work.transform.c) / grid.res))
        row_off = int(round((work.transform.f - grid.transform.f) / grid.res))
        dist = edt[row_off:row_off + grid.height, col_off:col_off + grid.width]
        if dist.shape != grid.shape:
            dist = _reproject_to_grid(edt, work, grid, Resampling.bilinear, fill=pad_m)
    else:
        dist = _reproject_to_grid(edt, work, grid, Resampling.bilinear, fill=pad_m)
        np.minimum(dist, pad_m, out=dist)
    del edt, mask
    return np.asarray(dist, dtype=np.float32), False, meta


def epanechnikov_density(events_xy: np.ndarray, grid: Grid, radius_m: float) -> np.ndarray:
    """Kernel density of projected epicentres, in events per 10⁴ km².

    2D Epanechnikov kernel K(u)=(2/π)(1-u²) on the unit disk, bandwidth ``radius_m``.
    ``λ(x) = h⁻² Σ K(‖x-xᵢ‖/h)`` has units m⁻²; multiplied by 10¹⁰ → events / 10⁴ km².
    """
    work = grid
    n_cells = grid.width * grid.height
    if n_cells > DENSITY_MAX_CELLS:
        res = float(grid.res)
        w, h = grid.width, grid.height
        while w * h > DENSITY_MAX_CELLS:
            res *= 2.0
            w = max(1, int(np.ceil(grid.width * grid.res / res)))
            h = max(1, int(np.ceil(grid.height * grid.res / res)))
        work = Grid.from_bounds(*grid.bounds, grid.crs, res)

    dens = np.zeros(work.shape, dtype=np.float32)
    if events_xy.size == 0:
        return dens if work.shape == grid.shape else _reproject_to_grid(
            dens, work, grid, Resampling.bilinear, fill=0.0
        )

    xs, ys = work.xy()
    xx = np.empty(work.shape, dtype=np.float32)
    yy = np.empty(work.shape, dtype=np.float32)
    xx[:] = xs.astype(np.float32)
    yy[:] = ys.astype(np.float32)[:, None]

    h = float(radius_m)
    inv_h2 = np.float32(1.0 / (h * h))
    k_scale = np.float32((2.0 / np.pi) * (1.0 / (h * h)) * 1.0e10)
    pts = np.asarray(events_xy, dtype=np.float64)
    # Skip events that cannot touch the working grid (radius pad).
    minx, miny, maxx, maxy = array_bounds(work.height, work.width, work.transform)
    in_play = (
        (pts[:, 0] >= minx - h) & (pts[:, 0] <= maxx + h)
        & (pts[:, 1] >= miny - h) & (pts[:, 1] <= maxy + h)
    )
    pts = pts[in_play]
    if len(pts) == 0:
        out = dens
    elif len(pts) > 2_000:
        tree = cKDTree(pts)
        q = np.column_stack([xx.ravel(), yy.ravel()])
        neighbours = tree.query_ball_point(q, r=h, workers=1)
        flat = dens.ravel()
        for i, idxs in enumerate(neighbours):
            if not idxs:
                continue
            delta = pts[idxs] - q[i]
            u2 = ((delta[:, 0] ** 2 + delta[:, 1] ** 2) * float(inv_h2)).astype(np.float32)
            flat[i] = float(np.sum(k_scale * (1.0 - u2)))
        dens = flat.reshape(work.shape)
    else:
        for i in range(len(pts)):
            u2 = ((xx - np.float32(pts[i, 0])) ** 2 + (yy - np.float32(pts[i, 1])) ** 2) * inv_h2
            m = u2 <= 1.0
            dens[m] += k_scale * (1.0 - u2[m])

    if work.shape == grid.shape and work.transform == grid.transform:
        return dens
    return _reproject_to_grid(dens, work, grid, Resampling.bilinear, fill=0.0)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


@register
class RainfallBuilder(FactorBuilder):
    name = "rainfall"
    BANDS = (
        BandSpec("rainfall_mm", "continuous", "mm/yr",
                 "CHIRPS v2.0 annual totals (data.chc.ucsb.edu), mean over years in meta"),
    )

    def __init__(self, year_start: int = 1991, year_end: int = 2020) -> None:
        self.year_start = year_start
        self.year_end = year_end

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        years = list(range(self.year_start, self.year_end + 1))
        if not years:
            raise SourceUnavailable("CHIRPS: empty year range")
        bbox = grid.bounds_wgs84(pad_deg=0.15)
        acc = np.zeros(grid.shape, dtype=np.float64)
        cnt = np.zeros(grid.shape, dtype=np.uint16)
        files: list[str] = []
        failed: list[int] = []
        urls: list[str] = []
        for i, year in enumerate(years, start=1):
            url = CHIRPS_ANNUAL_URL.format(year=year)
            logger.info("CHIRPS %s (%d/%d)", year, i, len(years))
            try:
                path = fetch_chirps_year(year, cache_dir, bbox)
            except FileNotFoundError:
                logger.warning("CHIRPS %s not on disk at source", year)
                failed.append(year)
                continue
            except Exception as exc:
                if not files:
                    raise SourceUnavailable(f"CHIRPS unreachable ({year}): {exc}") from exc
                logger.warning("CHIRPS %s failed after a successful year: %s", year, exc)
                failed.append(year)
                continue
            arr = warp_to_grid(str(path), grid, Resampling.bilinear)
            valid = np.isfinite(arr)
            acc[valid] += arr[valid]
            cnt[valid] += np.uint16(1)
            files.append(Path(path).name)
            urls.append(url)
            del arr
        if int(cnt.max()) == 0:
            raise SourceUnavailable("CHIRPS: no annual rasters could be read for this grid")
        mean = np.full(grid.shape, np.nan, dtype=np.float32)
        ok = cnt > 0
        mean[ok] = (acc[ok] / cnt[ok]).astype(np.float32)
        used = [y for y in years if y not in failed]
        return FactorResult(
            {"rainfall_mm": mean},
            {
                "source": "CHIRPS v2.0 annual tifs",
                "base_url": "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/",
                "licence": "CHIRPS v2.0, UCSB Climate Hazards Center (public research use)",
                "years": used,
                "year_start": self.year_start,
                "year_end": self.year_end,
                "failed_years": failed,
                "files": files,
                "urls": urls,
                "resampling": "bilinear",
                "aggregation": "nanmean of annual totals",
            },
        )


@register
class EarthquakeBuilder(FactorBuilder):
    name = "earthquake"
    BANDS = (
        BandSpec("eq_density", "continuous", "events / 1e4 km2",
                 "USGS FDSN event catalog; M>=4 kernel density (radius, years in meta)"),
    )

    def __init__(
        self,
        min_magnitude: float = 4.0,
        start_date: str = "1970-01-01",
        end_date: str | None = None,
        radius_m: float = 50_000.0,
    ) -> None:
        self.min_magnitude = min_magnitude
        self.start_date = start_date
        self.end_date = end_date
        self.radius_m = radius_m

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        end = self.end_date or date.today().isoformat()
        bbox = tuple(float(x) for x in _pad_wgs84(grid, self.radius_m))
        w, s, e, n = bbox
        query = {
            "format": "geojson",
            "starttime": self.start_date,
            "endtime": end,
            "minmagnitude": self.min_magnitude,
            "minlongitude": w,
            "minlatitude": s,
            "maxlongitude": e,
            "maxlatitude": n,
        }
        try:
            events = fetch_usgs_events(bbox, self.min_magnitude, self.start_date, end, cache_dir)
        except SourceUnavailable:
            raise
        except Exception as exc:
            raise SourceUnavailable(f"USGS FDSN unreachable: {exc}") from exc

        logger.info("USGS FDSN: %d events (M>=%s, %s–%s)", len(events), self.min_magnitude,
                    self.start_date, end)
        if events:
            arr = np.asarray(events, dtype=np.float64)
            xy = _lonlat_to_xy(arr[:, 0], arr[:, 1], grid)
        else:
            xy = np.zeros((0, 2), dtype=np.float64)
        dens = epanechnikov_density(xy, grid, self.radius_m)
        return FactorResult(
            {"eq_density": dens.astype(np.float32, copy=False)},
            {
                "source": "USGS FDSN event service",
                "url": USGS_FDSN,
                "query": query,
                "query_url": f"{USGS_FDSN}?{urlencode(query)}",
                "licence": "USGS public domain",
                "min_magnitude": self.min_magnitude,
                "start_date": self.start_date,
                "end_date": end,
                "radius_m": self.radius_m,
                "kernel": KERNEL_NAME,
                "kernel_formula": "K(u)=(2/pi)(1-u^2) for u=d/h<=1; density = h^-2 sum K, then *1e10 for /1e4 km2",
                "event_count": int(len(events)),
            },
        )


@register
class FaultsBuilder(FactorBuilder):
    name = "faults"
    BANDS = (
        BandSpec("dist_faults_m", "continuous", "m", "GEM Global Active Faults Database"),
    )

    def __init__(self, pad_m: float = 100_000.0) -> None:
        self.pad_m = pad_m

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        bbox = tuple(float(x) for x in _pad_wgs84(grid, self.pad_m))
        try:
            path = fetch_gem_faults(cache_dir)
            gdf = gpd.read_file(path, bbox=bbox)
        except SourceUnavailable:
            raise
        except Exception as exc:
            raise SourceUnavailable(f"GEM faults could not be read: {exc}") from exc

        if gdf.empty:
            dist, capped, dmeta = distance_to_lines([], grid, self.pad_m)
        else:
            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            gdf = gdf.to_crs(grid.crs)
            geoms: list[LineString] = []
            for g in gdf.geometry:
                if g is None or g.is_empty:
                    continue
                if g.geom_type == "LineString":
                    geoms.append(g)
                elif g.geom_type == "MultiLineString":
                    geoms.extend(x for x in g.geoms if not x.is_empty)
            dist, capped, dmeta = distance_to_lines(geoms, grid, self.pad_m)

        return FactorResult(
            {"dist_faults_m": dist},
            {
                "source": "GEM Global Active Faults (harmonized GeoJSON)",
                "url": GEM_FAULTS_URL,
                "licence": "CC BY-SA 4.0, GEM Foundation",
                "pad_m": self.pad_m,
                "capped": capped,
                "n_features_in_pad": int(len(gdf)),
                **dmeta,
            },
        )


@register
class RoadsBuilder(FactorBuilder):
    name = "roads"
    BANDS = (
        BandSpec("dist_roads_m", "continuous", "m", "OpenStreetMap highways (Overpass API)",
                 group="settlement"),
    )

    def __init__(self, pad_m: float = 10_000.0, highway_types: Sequence[str] = HIGHWAY_TYPES,
                 overpass_url: str = OVERPASS_URL) -> None:
        self.pad_m = pad_m
        self.highway_types = tuple(highway_types)
        self.overpass_url = overpass_url

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        bbox = tuple(float(x) for x in _pad_wgs84(grid, self.pad_m))
        try:
            polylines = fetch_osm_highways(bbox, cache_dir, self.highway_types, self.overpass_url)
        except SourceUnavailable:
            raise
        except Exception as exc:
            raise SourceUnavailable(f"OSM Overpass unreachable: {exc}") from exc

        geoms = _lines_from_lonlat(polylines, grid)
        dist, capped, dmeta = distance_to_lines(geoms, grid, self.pad_m)

        grid_box = box(*grid.bounds)
        length_m = float(sum(g.length for g in _clip_lines(geoms, grid_box)))
        area_km2 = float(grid.width * grid.height * (grid.res ** 2) / 1.0e6)
        road_km_per_km2 = (length_m / 1000.0) / area_km2 if area_km2 > 0 else float("nan")
        finite = np.isfinite(dist)
        frac_within_1km = float(np.mean(dist[finite] <= 1000.0)) if finite.any() else float("nan")

        return FactorResult(
            {"dist_roads_m": dist},
            {
                "source": "OpenStreetMap highways via Overpass API",
                "url": self.overpass_url,
                "licence": "ODbL 1.0, OpenStreetMap contributors",
                "highway_types": list(self.highway_types),
                "excluded": ["footway", "path", "steps", "cycleway", "pedestrian", "bridleway"],
                "pad_m": self.pad_m,
                "capped": capped,
                "n_ways": len(polylines),
                "road_length_m_in_grid": length_m,
                "road_km_per_km2": road_km_per_km2,
                "frac_within_1km": frac_within_1km,
                **dmeta,
            },
        )
