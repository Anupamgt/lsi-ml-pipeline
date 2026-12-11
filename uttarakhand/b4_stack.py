"""Build the coarse-native factors at 90 m with the B4 global builders.

Rainfall (CHIRPS), earthquake density (USGS), distance to faults (GEM), lithology (GLiM),
soil texture (SoilGrids), land cover fractions (ESA WorldCover) and NDVI (Sentinel-2).
Roads come from the Geofabrik OSM extract instead (Overpass times out at state scale).

CHIRPS v2.0 moved on the UCSB server in 2026 (``/products/CHIRPS-2.0/`` -> ``/products/CHIRPS/v2.0/``);
the corrected URL is patched in here so ``lsi_vlm`` stays untouched.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from lsi_vlm.stage_b.factors import Grid, hazards, landcover  # noqa: F401  (patched below)
from lsi_vlm.stage_b.factors.stack import build_stack

from uttarakhand import paths

hazards.CHIRPS_ANNUAL_URL = (
    "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_annual/tifs/chirps-v2.0.{year}.tif"
)


def _fresh_sign(href: str) -> str:
    """Planetary Computer SAS tokens expire after ~1 h, but the STAC search signs every
    item up front, so a long NDVI crawl starts getting 403s. Strip the old token and
    re-sign at read time (planetary_computer caches tokens and renews expired ones)."""
    if not str(href).startswith("http"):
        return href
    import planetary_computer as pc

    return pc.sign(str(href).split("?", 1)[0])


landcover.maybe_sign = _fresh_sign

# The NDVI builder skips the STAC crawl once ``per_tile`` scenes are cached in total, which
# for a state-sized grid can mean only some MGRS tiles are covered (a killed run left 51 %
# of Uttarakhand empty). Always crawl; cached scene .npy files are still reused per item.
landcover.paths_from_scene_cache = lambda scene_dir, per_tile: ([], {}, [])
BUILDERS = ["rainfall", "earthquake", "faults", "geology", "soil", "landcover", "ndvi"]


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    names = argv or BUILDERS
    g = Grid.from_bounds(*paths.BOUNDS, crs=paths.CRS, res=90.0)
    out_dir = paths.DATA / "b4"
    out_dir.mkdir(parents=True, exist_ok=True)
    # one file per builder so a slow or failing source never blocks the others
    for name in names:
        out = out_dir / f"b4_{name}_90m.tif"
        if out.exists():
            continue
        try:
            stats = build_stack(g, Path(out), [name])
        except RuntimeError as exc:  # source unavailable: record and move on
            logging.error("%s FAILED: %s", name, exc)
            continue
        logging.info("%s -> %s gaps=%s", name, out.name, stats["gaps"] or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
