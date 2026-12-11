"""Assemble registered B4 builders into one multi-band GeoTIFF + stats JSON.

    python -m lsi_vlm.stage_b.factors.stack --like outputs_vlm/aizawl_stack.tif \
        --out outputs_vlm/stage_b/b4_stack_aizawl.tif
    python -m lsi_vlm.stage_b.factors.stack --bounds L B R T --crs EPSG:32646 --out ...

``--exclude-group settlement`` drops the LULC and road bands (reporting-bias ablation).
A builder whose source is unavailable is recorded as a gap, not silently filled.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio

from lsi_vlm.stage_b.factors import BUILDERS, Grid, SourceUnavailable, load_builders
from lsi_vlm.stage_b.factors.base import default_cache_dir

logger = logging.getLogger(__name__)
PERCENTILES = (1, 10, 25, 50, 75, 90, 99)


def band_stats(arr: np.ndarray) -> dict[str, float]:
    v = arr[np.isfinite(arr)]
    if not v.size:
        return {"valid_fraction": 0.0}
    out = {"valid_fraction": float(v.size / arr.size), "mean": float(v.mean()),
           "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}
    out.update({f"p{p}": float(np.percentile(v, p)) for p in PERCENTILES})
    return out


def build_stack(grid: Grid, out: Path, builders: Sequence[str] | None = None,
                exclude_groups: Sequence[str] = (), cache_dir: Path | None = None) -> dict:
    load_builders()
    names = list(builders) if builders else list(BUILDERS)
    arrays: list[np.ndarray] = []
    specs, meta, gaps = [], {}, {}
    for name in names:
        cls = BUILDERS[name]
        keep = [b for b in cls.BANDS if b.group not in exclude_groups]
        if not keep:
            continue
        t0 = time.perf_counter()
        try:
            res = cls().run(grid, cache_dir)
        except SourceUnavailable as exc:
            gaps[name] = str(exc)
            logger.warning("%s unavailable: %s", name, exc)
            continue
        meta[name] = {**res.meta, "seconds": round(time.perf_counter() - t0, 1)}
        for b in keep:
            arrays.append(res.bands[b.name])
            specs.append(b)
        logger.info("%s: %d bands in %.0fs", name, len(keep), time.perf_counter() - t0)
    if not arrays:
        raise RuntimeError(f"no bands built (gaps: {gaps})")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", dtype="float32", count=len(arrays), width=grid.width,
                   height=grid.height, crs=grid.crs, transform=grid.transform, nodata=np.nan,
                   compress="deflate", predictor=3, tiled=True, BIGTIFF="IF_SAFER")
    with rasterio.open(out, "w", **profile) as dst:
        for i, (arr, spec) in enumerate(zip(arrays, specs), start=1):
            dst.write(arr, i)
            dst.set_band_description(i, spec.name)
        dst.update_tags(builders=",".join(meta), excluded_groups=",".join(exclude_groups),
                        gaps=json.dumps(gaps))
    stats = {
        "grid": {"crs": grid.crs, "res": grid.res, "width": grid.width, "height": grid.height,
                 "bounds": grid.bounds},
        "bands": [{"name": s.name, "kind": s.kind, "units": s.units, "source": s.source,
                   "group": s.group, "description": s.description, **band_stats(a)}
                  for s, a in zip(specs, arrays)],
        "builders": meta, "gaps": gaps, "excluded_groups": list(exclude_groups),
    }
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Build the B4 global factor stack for a grid")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--like", help="copy the grid of an existing raster")
    g.add_argument("--bounds", nargs=4, type=float, metavar=("L", "B", "R", "T"))
    p.add_argument("--crs", default="EPSG:32646")
    p.add_argument("--res", type=float, default=30.0)
    p.add_argument("--out", required=True)
    p.add_argument("--builders", nargs="*")
    p.add_argument("--exclude-group", action="append", default=[])
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)
    grid = Grid.from_raster(args.like) if args.like else Grid.from_bounds(*args.bounds, args.crs, args.res)
    stats = build_stack(grid, Path(args.out), args.builders, args.exclude_group,
                        Path(args.cache_dir) if args.cache_dir else default_cache_dir())
    logger.info("Wrote %s: %d bands; gaps: %s", args.out, len(stats["bands"]), stats["gaps"] or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
