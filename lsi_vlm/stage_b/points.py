"""B0 point sets: matched (headline) and unmatched (control) designs.

Reuses the clean-benchmark samplers so the negatives are the same draws the
clean RF/LR rows were computed on (same config, seeds and region pools).
Writes one long CSV, ``data/benchmark_points/b0_point_sets.csv``, with a row
per (design, ratio, seed, point) plus a stable ``point_id`` shared by every set
that uses the same location, so imagery chips are fetched once per location.

    python -m lsi_vlm.stage_b.points
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from lsi_vlm import clean_benchmark as cb

logger = logging.getLogger(__name__)

DEFAULT_OUT = cb._repo_root() / "data" / "benchmark_points" / "b0_point_sets.csv"
DESIGNS = ("matched", "region")
RATIOS = (1, 5)
SEEDS = (0, 1, 2)


def point_id(x: float, y: float) -> str:
    """Stable id from coordinates rounded to 1 m (EPSG:32646)."""
    return f"p{int(round(x))}_{int(round(y))}"


def load_positive_meta(points_path: Path, crs: str, fr_results: Path | None) -> pd.DataFrame:
    """Positives with accuracy (m) and event date, in GPKG row order."""
    import geopandas as gpd

    pos = cb.load_positives(points_path, crs, fr_results)
    raw = gpd.read_file(points_path)
    dates = pd.to_datetime(raw["event_date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    pos["event_date"] = dates.dt.strftime("%Y-%m-%d").to_numpy()
    return pos


def build_point_sets(
    config_path: Path,
    designs: Sequence[str] = DESIGNS,
    ratios: Sequence[int] = RATIOS,
    seeds: Sequence[int] = SEEDS,
) -> pd.DataFrame:
    cfg = cb.load_clean_config(Path(config_path))
    study = cb.apply_study_config(cb.load_study_config(cfg.study_config, repo_root=cb._repo_root()))
    import lsi_pipeline.feature_registry as reg

    specs = tuple(reg.FEATURE_SPECS)
    pos = load_positive_meta(study.landslide_points, study.crs, study.fr_results)
    pos_xy = pos[["x", "y"]].to_numpy(dtype=np.float64)
    pos_codes = cb.sample_class_codes(pos_xy[:, 0], pos_xy[:, 1], specs)
    pos_lulc = pos_codes["lulc"].to_numpy(dtype=np.float64)

    cand_x, cand_y = cb.build_region_pool(specs, pos_xy, cfg)
    cand_codes = cb.sample_class_codes(cand_x, cand_y, specs)
    ok = cb._finite_codes_mask(cand_codes)
    cand_x, cand_y = cand_x[ok], cand_y[ok]
    cand_codes = cand_codes.loc[ok].reset_index(drop=True)
    region_pools = {float(cfg.region_buffer_m): (cand_x, cand_y, cand_codes)}
    raw_pool = None
    for buf in cfg.matched_growth_m:
        if raw_pool is None:
            raw_pool = cb.load_raw_pixel_pool(specs, cfg)
        px, py, slope = raw_pool
        region_pools[float(buf)] = cb.candidates_with_codes_at_buffer(
            px, py, pos_xy, specs, cfg, float(buf), slope_values=slope
        )

    pos_rows = pd.DataFrame(
        {
            "x": pos["x"],
            "y": pos["y"],
            "target": 1,
            "lulc": np.rint(pos_lulc).astype(int),
            "fid": pos["fid"],
            "location_accuracy_m": pos["location_accuracy_m"],
            "event_date": pos["event_date"],
        }
    )
    frames = []
    for design in designs:
        for ratio in ratios:
            for seed in seeds:
                if design == "matched":
                    draw = cb.sample_lulc_matched_negatives(
                        pos_lulc,
                        int(ratio),
                        int(seed),
                        region_pools,
                        base_buffer_m=cfg.region_buffer_m,
                        growth_steps_m=cfg.matched_growth_m,
                    )
                    nx, ny, nc = draw.x, draw.y, draw.codes
                elif design == "region":
                    nx, ny, nc = cb.sample_region_negatives_with_codes(
                        cand_x, cand_y, int(ratio) * len(pos), int(seed), specs,
                        cached_codes=cand_codes,
                    )
                else:
                    raise ValueError(f"unknown design {design!r}")
                neg_rows = pd.DataFrame(
                    {
                        "x": nx,
                        "y": ny,
                        "target": 0,
                        "lulc": np.rint(nc["lulc"].to_numpy(dtype=np.float64)).astype(int),
                        "fid": -1,
                        "location_accuracy_m": np.nan,
                        "event_date": None,
                    }
                )
                df = pd.concat([pos_rows, neg_rows], ignore_index=True)
                df.insert(0, "seed", int(seed))
                df.insert(0, "ratio", int(ratio))
                df.insert(0, "design", design)
                frames.append(df)
                logger.info("%s ratio %d seed %d: %d pos / %d neg", design, ratio, seed,
                            len(pos_rows), len(neg_rows))
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "point_id", [point_id(x, y) for x, y in zip(out["x"], out["y"])])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/clean_benchmark.yaml")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)
    df = build_point_sets(Path(args.config))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Wrote %s: %d rows, %d unique locations", out, len(df), df["point_id"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
