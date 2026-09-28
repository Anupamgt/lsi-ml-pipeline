"""B3-lite imagery for B0: one early dry-season Sentinel-2 composite, then chips.

HLS on Planetary Computer starts in 2020, after most Aizawl events (2009-2017),
so B0 uses Sentinel-2 L2A from the earliest dry season on record (Nov 2015 -
Feb 2016). Every point, positive or negative, is cut from the SAME composite, so
imagery date cannot become a label cue. Dated positives whose event precedes the
window are flagged ``post_event`` for a sensitivity row.

Partial-orbit granules (relative orbit R133 vs R090) can report ~0% cloud cover
while their SCL is nodata on the AOI. Those scenes are skipped and do not count
against the per-tile contributing budget.

Bands are stored in Prithvi-EO-2.0's HLS order as reflectance x 10000 (int16):
Blue B02, Green B03, Red B04, Narrow NIR B8A, SWIR1 B11, SWIR2 B12, resampled to
30 m on the study CRS. Band 7 is the acquisition day (days since 2015-01-01) of
the scene that filled each pixel.

    python -m lsi_vlm.stage_b.chips composite   # build outputs_vlm/stage_b/s2_composite.tif
    python -m lsi_vlm.stage_b.chips manifest    # validate chips for every B0 point
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

try:
    from lsi_vlm.tiles import STAC_BACKOFF_S, STAC_MAX_ATTEMPTS
except ImportError:  # Kaggle dataset ships chips.py without the rest of the package
    STAC_MAX_ATTEMPTS = 6
    STAC_BACKOFF_S = 5.0

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
POINTS_CSV = REPO / "data" / "benchmark_points" / "b0_point_sets.csv"
OUT_DIR = REPO / "outputs_vlm" / "stage_b"
COMPOSITE = OUT_DIR / "s2_composite.tif"
MANIFEST = OUT_DIR / "chip_manifest.csv"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
CRS = "EPSG:32646"
RES_M = 30.0
CHIP_PX = 224
WINDOW = "2015-11-01/2016-02-29"
MAX_CLOUD = 10.0
# Applied only after a scene contributes pixels (see contributing_take).
PER_TILE_SCENES = 3
# Prithvi-EO-2.0 HLS band order -> Sentinel-2 L2A asset names.
BANDS: tuple[tuple[str, str], ...] = (
    ("blue", "B02"),
    ("green", "B03"),
    ("red", "B04"),
    ("nir_narrow", "B8A"),
    ("swir1", "B11"),
    ("swir2", "B12"),
)
# Sen2Cor scene classes kept: vegetation, bare soil, water, unclassified.
SCL_VALID = (4, 5, 6, 7)
DATE_EPOCH = dt.date(2015, 1, 1)
MIN_VALID_FRACTION = 0.95


def _retry(fn, what: str):
    last: Exception | None = None
    for attempt in range(STAC_MAX_ATTEMPTS):
        try:
            return fn()
        except Exception as exc:  # network / throttling
            last = exc
            if attempt + 1 < STAC_MAX_ATTEMPTS:
                delay = STAC_BACKOFF_S * (2**attempt)
                logger.info("%s failed (%s); retrying in %.0fs", what, exc, delay)
                time.sleep(delay)
    raise RuntimeError(f"{what} failed after {STAC_MAX_ATTEMPTS} attempts: {last}")


def grid_for_points(points: pd.DataFrame, chip_px: int = CHIP_PX, margin_m: float = 1500.0):
    """30 m grid on CRS covering every point plus half a chip and a margin."""
    pad = (chip_px / 2) * RES_M + margin_m
    x0 = np.floor((points["x"].min() - pad) / RES_M) * RES_M
    y1 = np.ceil((points["y"].max() + pad) / RES_M) * RES_M
    width = int(np.ceil((points["x"].max() + pad - x0) / RES_M))
    height = int(np.ceil((y1 - (points["y"].min() - pad)) / RES_M))
    return from_origin(x0, y1, RES_M, RES_M), width, height


def search_scenes(bounds_utm: Sequence[float]) -> list[Any]:
    import planetary_computer as pc
    import pystac_client

    bbox = transform_bounds(CRS, "EPSG:4326", *bounds_utm, densify_pts=21)

    def _search():
        cat = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
        return list(
            cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=WINDOW, max_items=500).items()
        )

    items = _retry(_search, "STAC search")
    items = [i for i in items if float(i.properties.get("eo:cloud_cover", 100)) < MAX_CLOUD]
    # Fill order: clearest first. Do *not* cap per MGRS tile here.
    # eo:cloud_cover is computed on the observed granule sliver, so a
    # partial-orbit tile (e.g. R133 vs R090) can rank first at ~0% cloud and
    # still be SCL nodata (0) on the AOI. The per-tile budget is applied in
    # build_composite after SCL is read, and only for scenes that contribute.
    return sorted(items, key=lambda i: (float(i.properties["eo:cloud_cover"]), i.id))


def _read_to_grid(href: str, transform, width: int, height: int, resampling: Resampling) -> np.ndarray:
    def _read():
        with rasterio.open(href) as src, WarpedVRT(
            src, crs=CRS, transform=transform, width=width, height=height,
            resampling=resampling, nodata=0,
        ) as vrt:
            return vrt.read(1)

    return _retry(_read, f"read {href.split('?')[0][-40:]}")


def contributing_take(
    scl: np.ndarray, filled: np.ndarray, valid: Sequence[int] = SCL_VALID
) -> np.ndarray:
    """Pixels this scene can fill. All-nodata SCL (orbit sliver) yields empty."""
    return np.isin(scl, valid) & ~filled


def build_composite(points_csv: Path = POINTS_CSV, out: Path = COMPOSITE) -> Path:
    """First-valid-pixel composite in cloud-cover order, cloud-masked with SCL."""
    points = pd.read_csv(points_csv)
    transform, width, height = grid_for_points(points)
    bounds = (transform.c, transform.f - height * RES_M, transform.c + width * RES_M, transform.f)
    scenes = search_scenes(bounds)
    if not scenes:
        raise RuntimeError(f"No Sentinel-2 scenes < {MAX_CLOUD}% cloud in {WINDOW}")
    logger.info("Grid %dx%d; %d candidate scenes: %s", width, height, len(scenes),
                ", ".join(f"{s.properties['s2:mgrs_tile']}@{s.datetime.date()}" for s in scenes))

    comp = np.zeros((len(BANDS), height, width), dtype=np.int16)
    day = np.full((height, width), -1, dtype=np.int16)
    filled = np.zeros((height, width), dtype=bool)
    contributed: dict[str, int] = {}
    used: list[str] = []
    skipped_empty: list[str] = []
    for scene in scenes:
        if filled.all():
            break
        tile = scene.properties["s2:mgrs_tile"]
        if contributed.get(tile, 0) >= PER_TILE_SCENES:
            continue
        scl = _read_to_grid(scene.assets["SCL"].href, transform, width, height, Resampling.nearest)
        take = contributing_take(scl, filled)
        if not take.any():
            skipped_empty.append(scene.id)
            logger.info("  %s: 0 px on AOI (orbit sliver / nodata SCL), not counted", scene.id)
            continue
        for b, (_, asset) in enumerate(BANDS):
            arr = _read_to_grid(scene.assets[asset].href, transform, width, height, Resampling.average)
            comp[b][take] = np.clip(arr[take], 0, 32767).astype(np.int16)
        day[take] = (scene.datetime.date() - DATE_EPOCH).days
        filled |= take
        contributed[tile] = contributed.get(tile, 0) + 1
        used.append(scene.id)
        logger.info("  %s: +%d px, filled %.1f%%", scene.id, int(take.sum()), 100 * filled.mean())

    out.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", dtype="int16", count=len(BANDS) + 1, width=width, height=height,
                   crs=CRS, transform=transform, nodata=-1, compress="deflate", tiled=True)
    with rasterio.open(out, "w", **profile) as dst:
        for b in range(len(BANDS)):
            dst.write(np.where(filled, comp[b], -1), b + 1)
            dst.set_band_description(b + 1, BANDS[b][0])
        dst.write(day, len(BANDS) + 1)
        dst.set_band_description(len(BANDS) + 1, "day_since_2015_01_01")
        dst.update_tags(
            source="sentinel-2-l2a (Planetary Computer)",
            window=WINDOW,
            max_cloud=str(MAX_CLOUD),
            scl_valid=",".join(map(str, SCL_VALID)),
            scale="reflectance x 10000",
            fill_order="eo:cloud_cover then id",
            per_tile_contributing=str(PER_TILE_SCENES),
            scenes=",".join(used),
            skipped_empty=",".join(skipped_empty),
        )
    logger.info("Wrote %s (filled %.2f%%)", out, 100 * filled.mean())
    return out


def cut_chip(src: rasterio.io.DatasetReader, x: float, y: float, chip_px: int = CHIP_PX) -> np.ndarray:
    """(bands+1, chip_px, chip_px) int16 window centred on (x, y); -1 outside or masked."""
    row, col = src.index(x, y)
    half = chip_px // 2
    win = rasterio.windows.Window(col - half, row - half, chip_px, chip_px)
    return src.read(window=win, boundless=True, fill_value=-1)


def build_manifest(points_csv: Path = POINTS_CSV, composite: Path = COMPOSITE,
                   out: Path = MANIFEST) -> pd.DataFrame:
    """One row per unique point: valid fraction, dominant scene date, post-event flag."""
    pts = pd.read_csv(points_csv).drop_duplicates("point_id").reset_index(drop=True)
    rows = []
    with rasterio.open(composite) as src:
        for p in pts.itertuples():
            chip = cut_chip(src, p.x, p.y)
            valid = (chip[: len(BANDS)] >= 0).all(axis=0)
            days = chip[len(BANDS)][valid]
            dom = int(np.bincount(days).argmax()) if days.size else -1
            date = (DATE_EPOCH + dt.timedelta(days=dom)).isoformat() if dom >= 0 else None
            event = p.event_date if isinstance(p.event_date, str) else None
            rows.append({
                "point_id": p.point_id, "x": p.x, "y": p.y, "target": p.target,
                "valid_fraction": float(valid.mean()), "image_date": date, "event_date": event,
                "post_event": (event is not None and date is not None and event <= date),
            })
    man = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(out, index=False)
    return man


def check_manifest(man: pd.DataFrame, min_valid: float = MIN_VALID_FRACTION) -> None:
    """Fail on any incomplete chip: missingness must not correlate with the label."""
    bad = man[man["valid_fraction"] < min_valid]
    if len(bad):
        by_class = bad.groupby("target").size().to_dict()
        raise RuntimeError(
            f"{len(bad)} chips below {min_valid:.0%} valid pixels (by target: {by_class}); "
            "fix the composite before extracting embeddings"
        )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="B0 Sentinel-2 composite and chips")
    p.add_argument("step", choices=["composite", "manifest"])
    args = p.parse_args(argv)
    if args.step == "composite":
        build_composite()
    else:
        man = build_manifest()
        logger.info("Manifest: %d points; valid fraction min %.3f; post_event positives %d/%d",
                    len(man), man.valid_fraction.min(), int(man[man.target == 1].post_event.sum()),
                    int((man.target == 1).sum()))
        logger.info("Image dates by target:\n%s",
                    man.groupby("target").image_date.value_counts().to_string())
        check_manifest(man)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
