"""Top up the Sentinel-2 NDVI composite where the B4 builder only kept orbit slivers.

The builder counts any scene with one valid pixel towards its 6-per-tile quota, so a tile
can end up with six thin edge strips (44RLU: <= 46k valid 90 m pixels each, vs ~1.2M for a
full tile) and a ~8,000 km2 hole in the composite. For each tile listed, this fetches the
scenes in the same window with the most valid pixels and saves them beside the others,
then writes the median of every cached scene to ``work/ndvi_median_90m.tif``.

    python -m uttarakhand.ndvi_patch 44RLU 44RMU
"""

from __future__ import annotations

import gc
import logging
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

from uttarakhand import b4_stack  # noqa: F401  (URL re-signing patch)
from lsi_vlm.stage_b.chips import SCL_VALID, contributing_take
from lsi_vlm.stage_b.factors import Grid, landcover as lc
from uttarakhand import paths

WINDOW = lc.NDVI_WINDOW_DEFAULT
PER_TILE = 4            # full scenes to add per tile
OUT = paths.WORK / "ndvi_median_90m.tif"
log = logging.getLogger("ndvi_patch")


def grid90() -> Grid:
    return Grid.from_bounds(*paths.BOUNDS, crs=paths.CRS, res=90.0)


def scene_dir(g: Grid) -> Path:
    token = f"{lc.grid_token(g)}_{WINDOW.replace('/', '-')}"
    return Path.home() / ".cache" / "lsi_vlm" / "ndvi" / "scenes" / token


def top_up(tiles: list[str]) -> None:
    g = grid90()
    sd = scene_dir(g)
    items = lc.search_s2_items(g, WINDOW)
    for tile in tiles:
        cand = [i for i in items if str(i.properties.get("s2:mgrs_tile")) == tile]
        log.info("%s: %d candidate scenes", tile, len(cand))
        added = 0
        for it in cand:  # sorted by cloud cover
            if added >= PER_TILE:
                break
            npy = sd / f"{it.id}.npy"
            if npy.exists() and (~np.isnan(np.load(npy, mmap_mode="r"))).mean() * g.shape[0] * g.shape[1] > 300_000:
                added += 1
                continue
            try:
                scl = lc._retry(lambda: lc.read_s2_asset(it, "SCL", g, Resampling.nearest), f"SCL {it.id}")
            except lc.SourceUnavailable as e:
                log.warning("skip %s: %s", it.id, e)
                continue
            take = contributing_take(scl, np.zeros(g.shape, bool), valid=SCL_VALID)
            del scl
            n = int(take.sum())
            if n < 300_000:  # orbit sliver or mostly cloud/snow: not worth the band reads
                log.info("%s: %d valid px, skipped", it.id, n)
                continue
            b04 = lc._retry(lambda: lc.read_s2_asset(it, "B04", g, Resampling.average), f"B04 {it.id}")
            b08 = lc._retry(lambda: lc.read_s2_asset(it, "B08", g, Resampling.average), f"B08 {it.id}")
            nd = lc.ndvi_from_dn(b08, b04, lc.s2_boa_offset_dn(it))
            del b04, b08
            np.save(npy, np.where(take, nd, np.nan).astype("float32"))
            del nd, take
            gc.collect()
            added += 1
            log.info("%s: added (%d valid px, %d/%d)", it.id, n, added, PER_TILE)


def median() -> None:
    g = grid90()
    files = sorted(scene_dir(g).glob("*.npy"))
    med = lc.nanmedian_from_paths(files, g.shape).astype("float32")
    prof = dict(driver="GTiff", dtype="float32", count=1, width=g.width, height=g.height,
                crs=g.crs, transform=g.transform, nodata=np.nan, compress="deflate")
    with rasterio.open(OUT, "w", **prof) as d:
        d.write(med, 1)
    log.info("median of %d scenes -> %s (%.1f%% of the grid without a value)",
             len(files), OUT, 100 * np.isnan(med).mean())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    top_up(sys.argv[1:])
    median()
