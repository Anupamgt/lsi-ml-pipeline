"""Sentinel-2 NDVI composite for another season, built tile by tile from full scenes.

    python -m uttarakhand.ndvi_season premonsoon          # 2021-03-01/2021-05-31
    python -m uttarakhand.ndvi_season premonsoon --per-tile 5

The winter (Nov-Feb) composite left 27 % of the state without a clear pixel: snow and
long terrain shadows. This builds the same 90 m NDVI median for another window, but picks
scenes per MGRS tile so orbit-edge slivers never fill a tile's quota: a scene counts only
if its footprint covers >= 80 % of the largest footprint seen for that tile and >= 50 % of
that footprint is clear (SCL vegetation / bare / water). Output:
``work/ndvi_median_90m_<season>.tif`` and a JSON of the scenes used. ``other_factors``
uses it when ``LSI_NDVI_SEASON=<season>`` is set.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from shapely.geometry import box, shape

from uttarakhand import b4_stack  # noqa: F401  (URL re-signing patch)
from lsi_vlm.stage_b.chips import SCL_VALID, contributing_take
from lsi_vlm.stage_b.factors import landcover as lc
from uttarakhand import paths
from uttarakhand.ndvi_patch import grid90

SEASONS = {"premonsoon": "2021-03-01/2021-05-31", "winter": lc.NDVI_WINDOW_DEFAULT,
           "postmonsoon": "2020-10-01/2020-11-30"}
MIN_FOOTPRINT = 0.8   # of the tile's largest footprint inside the grid
MIN_CLEAR = 0.5       # clear share of the scene's own footprint
FALLBACK_CLEAR = 0.15  # tiles short of per_tile mostly-clear scenes take partly clear ones...
FALLBACK_MAX = 8       # ...up to this many in all (only their clear pixels enter the median)
log = logging.getLogger("ndvi_season")


def scene_dir(g, window: str) -> Path:
    token = f"{lc.grid_token(g)}_{window.replace('/', '-')}"
    d = Path.home() / ".cache" / "lsi_vlm" / "ndvi" / "scenes_by_tile" / token
    d.mkdir(parents=True, exist_ok=True)
    return d


def take_scene(it, g, sd: Path, min_clear: float, tile: str, n: int, quota: int) -> bool:
    """Cache the scene's clear-pixel NDVI as .npy if at least ``min_clear`` of it is clear."""
    npy, skip = sd / f"{it.id}.npy", sd / f"{it.id}.skip"
    if npy.exists():
        return True
    if skip.exists():
        try:
            clear = float(skip.read_text(encoding="utf-8"))
        except ValueError:
            return False
        if clear < min_clear:
            return False
        scl = None
    else:
        clear = None
    try:
        scl = lc._retry(lambda: lc.read_s2_asset(it, "SCL", g, Resampling.nearest), f"SCL {it.id}")
    except lc.SourceUnavailable as e:
        log.warning("skip %s: %s", it.id, e)
        return False
    footprint = int((scl > 0).sum())
    take = contributing_take(scl, np.zeros(g.shape, bool), valid=SCL_VALID)
    del scl
    clear = int(take.sum()) / max(footprint, 1)
    if clear < min_clear:
        skip.write_text(f"{clear:.3f}", encoding="utf-8")
        log.info("%s %s: %.0f%% clear, skipped", tile, it.id, 100 * clear)
        return False
    try:
        b04 = lc._retry(lambda: lc.read_s2_asset(it, "B04", g, Resampling.average), f"B04 {it.id}")
        b08 = lc._retry(lambda: lc.read_s2_asset(it, "B08", g, Resampling.average), f"B08 {it.id}")
    except lc.SourceUnavailable as e:
        log.warning("skip %s bands: %s", it.id, e)
        return False
    nd = lc.ndvi_from_dn(b08, b04, lc.s2_boa_offset_dn(it))
    del b04, b08
    np.save(npy, np.where(take, nd, np.nan).astype("float32"))
    del nd, take
    gc.collect()
    log.info("%s %s: %.0f%% clear, taken (%d/%d)", tile, it.id, 100 * clear, n + 1, quota)
    return True


def build(season: str, per_tile: int) -> Path:
    window = SEASONS[season]
    g = grid90()
    sd = scene_dir(g, window)
    grid_box = box(*g.bounds_wgs84())
    items = lc.search_s2_items(g, window)  # sorted by cloud cover
    by_tile: dict[str, list] = defaultdict(list)
    for it in items:
        by_tile[str(it.properties.get("s2:mgrs_tile"))].append(it)
    log.info("%s %s: %d scenes over %d tiles", season, window, len(items), len(by_tile))

    used: dict[str, list[str]] = {}
    for tile, cand in sorted(by_tile.items()):
        fp = {it.id: shape(it.geometry).intersection(grid_box).area for it in cand}
        big = max(fp.values())
        taken = []
        for it in cand:
            if len(taken) >= per_tile:
                break
            if fp[it.id] < MIN_FOOTPRINT * big:
                continue
            r = take_scene(it, g, sd, MIN_CLEAR, tile, len(taken), per_tile)
            if r:
                taken.append(it.id)
        if len(taken) < per_tile:
            log.info("%s: only %d mostly clear scenes; adding partly clear ones (>= %.0f%%)",
                     tile, len(taken), 100 * FALLBACK_CLEAR)
            for it in cand:
                if len(taken) >= FALLBACK_MAX:
                    break
                if it.id in taken or fp[it.id] < MIN_FOOTPRINT * big:
                    continue
                if take_scene(it, g, sd, FALLBACK_CLEAR, tile, len(taken), FALLBACK_MAX):
                    taken.append(it.id)
        used[tile] = taken

    files = [sd / f"{s}.npy" for ids in used.values() for s in ids]
    med = lc.nanmedian_from_paths(files, g.shape).astype("float32")
    out = paths.WORK / f"ndvi_median_90m_{season}.tif"
    prof = dict(driver="GTiff", dtype="float32", count=1, width=g.width, height=g.height,
                crs=g.crs, transform=g.transform, nodata=np.nan, compress="deflate")
    with rasterio.open(out, "w", **prof) as d:
        d.write(med, 1)
    gap = float(np.isnan(med).mean())
    out.with_suffix(".json").write_text(json.dumps(
        {"season": season, "window": window, "per_tile": per_tile, "scenes": used,
         "n_scenes": len(files), "gap_share": round(gap, 4)}, indent=2), encoding="utf-8")
    log.info("median of %d scenes -> %s (%.1f%% of the grid without a value)", len(files), out, 100 * gap)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("season", choices=sorted(SEASONS))
    ap.add_argument("--per-tile", type=int, default=4)
    a = ap.parse_args()
    build(a.season, a.per_tile)
