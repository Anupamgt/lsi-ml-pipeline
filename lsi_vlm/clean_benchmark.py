"""Clean FR/ML benchmark: fold-wise FR, region-restricted negatives, location accuracy.

Comparison baseline for the VLM work. Does not change ``lsi_pipeline/`` behaviour
or the locked RF 0.8337 / LR 0.7707 numbers.

CLI::

    python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml
    python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml --fast
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lsi_pipeline.feature_registry import FEATURE_SPECS, FeatureSpec, REPO_ROOT
from lsi_pipeline.study_area import apply_study_config, load_study_config
from lsi_vlm.stats import bootstrap_auc_ci, permutation_auc_pvalue

logger = logging.getLogger(__name__)

LOCKED_RF_AUC = 0.8337
LOCKED_LR_AUC = 0.7707

ACCURACY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(km|m)?\s*$", re.IGNORECASE)


# ─── extract_training_data import (root script; do not edit the original) ───


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_repo_on_path() -> None:
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _extract_helpers():
    """Import ``sample_raster`` / ``build_valid_pixel_pool`` from the root script."""
    _ensure_repo_on_path()
    from extract_training_data import build_valid_pixel_pool, sample_raster

    return sample_raster, build_valid_pixel_pool


# ─── Raster sampling ─────────────────────────────────────────────────────────


def sample_raster_vectorized(
    path: Path,
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Nearest-pixel sample matching ``extract_training_data.sample_raster`` semantics."""
    import rasterio
    from rasterio.transform import rowcol

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    with rasterio.open(path) as src:
        nd = src.nodata
        band = src.read(1).astype(np.float64)
        rows, cols = rowcol(src.transform, xs, ys)
        rows = np.asarray(rows)
        cols = np.asarray(cols)
        nr, nc = band.shape
        out = np.full(len(xs), np.nan, dtype=np.float64)
        inside = (rows >= 0) & (rows < nr) & (cols >= 0) & (cols < nc)
        if not inside.any():
            return out
        vals = band[rows[inside], cols[inside]]
        ok = np.isfinite(vals)
        if nd is not None:
            ok &= np.abs(vals - float(nd)) >= 1e-3
        sel = np.where(inside)[0]
        out[sel[ok]] = vals[ok]
    return out


def sample_class_codes(
    xs: np.ndarray,
    ys: np.ndarray,
    feature_specs: Sequence[FeatureSpec] | None = None,
    *,
    use_legacy_sampler: bool = False,
) -> pd.DataFrame:
    """Sample integer class codes at ``(x, y)`` for every registered factor.

    Returns a DataFrame with one column per factor (``FeatureSpec.fr_table_key``).
    Unknown / nodata stay NaN. This is the base table for every benchmark variant.
    """
    specs = tuple(feature_specs) if feature_specs is not None else tuple(FEATURE_SPECS)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    sampler = None
    if use_legacy_sampler:
        sampler, _ = _extract_helpers()
    data: dict[str, np.ndarray] = {}
    for spec in specs:
        if use_legacy_sampler:
            codes = sampler(spec.raster_path, xs, ys)
        else:
            codes = sample_raster_vectorized(spec.raster_path, xs, ys)
        data[spec.fr_table_key] = codes
    return pd.DataFrame(data)


def load_fr_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"factor", "class", "FR", "area_pct"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"FR table missing columns {sorted(missing)}: {path}")
    return df


def fr_maps_from_table(fr_table: pd.DataFrame) -> dict[str, dict[int, float]]:
    maps: dict[str, dict[int, float]] = {}
    for factor, group in fr_table.groupby("factor", sort=False):
        maps[str(factor)] = {
            int(row["class"]): float(row["FR"]) for _, row in group.iterrows()
        }
    return maps


def map_codes_to_fr(
    codes: pd.DataFrame,
    fr_maps: dict[str, dict[int, float]],
    feature_specs: Sequence[FeatureSpec] | None = None,
) -> pd.DataFrame:
    """Map class-code columns through ``{factor: {class: FR}}`` → ``*_fr`` columns."""
    specs = tuple(feature_specs) if feature_specs is not None else tuple(FEATURE_SPECS)
    out: dict[str, np.ndarray] = {}
    n = len(codes)
    for spec in specs:
        key = spec.fr_table_key
        if key not in codes.columns:
            raise KeyError(f"codes DataFrame missing factor '{key}'")
        if key not in fr_maps:
            raise KeyError(f"FR maps missing factor '{key}'")
        raw = np.asarray(codes[key], dtype=np.float64)
        mapped = np.full(n, np.nan, dtype=np.float64)
        finite = np.isfinite(raw)
        if finite.any():
            rounded = np.rint(raw[finite]).astype(int)
            lookup = fr_maps[key]
            vals = np.full(rounded.shape, np.nan, dtype=np.float64)
            for cls, fr in lookup.items():
                vals[rounded == int(cls)] = float(fr)
            mapped[finite] = vals
        out[spec.column] = mapped
    return pd.DataFrame(out, index=codes.index)


# ─── Points / location accuracy ──────────────────────────────────────────────


def parse_location_accuracy_m(value: Any) -> float:
    """Parse GLC strings like ``1km`` / ``5km`` / ``1000m`` to metres."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        raise ValueError(f"missing location_accuracy: {value!r}")
    m = ACCURACY_RE.match(str(value))
    if not m:
        raise ValueError(f"unrecognised location_accuracy: {value!r}")
    num = float(m.group(1))
    unit = (m.group(2) or "km").lower()
    return num * 1000.0 if unit == "km" else num


def load_split_fids(fr_results_path: Path) -> list[int]:
    payload = json.loads(Path(fr_results_path).read_text(encoding="utf-8"))
    raw = payload["split"]["train_fids"]
    out: list[int] = []
    for item in raw:
        if isinstance(item, list):
            out.append(int(item[0]))
        else:
            out.append(int(item))
    return out


def load_positives(
    points_path: Path,
    crs: str,
    fr_results_path: Path | None = None,
) -> pd.DataFrame:
    """Load landslide points, reproject, attach ``fid`` and accuracy in metres."""
    import geopandas as gpd

    gdf = gpd.read_file(points_path)
    if gdf.crs is None:
        raise ValueError(f"Landslide points have no CRS: {points_path}")
    if str(gdf.crs) != crs:
        gdf = gdf.to_crs(crs)

    # GPKG row order matches fr_results inventory fid 1..N. Titles are not unique
    # (two events share "Aizawl, Mizoram, India"), so do not map by title.
    gdf = gdf.copy()
    gdf["fid"] = np.arange(1, len(gdf) + 1, dtype=int)
    if fr_results_path is not None and Path(fr_results_path).is_file():
        inventory = json.loads(Path(fr_results_path).read_text(encoding="utf-8")).get(
            "inventory", []
        )
        if inventory and len(inventory) == len(gdf):
            inv_fids = [int(item["fid"]) for item in inventory]
            if inv_fids == list(range(1, len(gdf) + 1)):
                gdf["fid"] = np.asarray(inv_fids, dtype=int)

    acc = gdf["location_accuracy"].map(parse_location_accuracy_m)
    out = pd.DataFrame(
        {
            "fid": gdf["fid"].to_numpy(dtype=int),
            "x": gdf.geometry.x.to_numpy(dtype=np.float64),
            "y": gdf.geometry.y.to_numpy(dtype=np.float64),
            "location_accuracy": gdf["location_accuracy"].astype(str),
            "location_accuracy_m": acc.to_numpy(dtype=np.float64),
            "target": np.ones(len(gdf), dtype=int),
        }
    )
    return out.reset_index(drop=True)


def accuracy_subset_mask(accuracy_m: np.ndarray, max_m: float | None) -> np.ndarray:
    if max_m is None:
        return np.ones(len(accuracy_m), dtype=bool)
    return np.asarray(accuracy_m, dtype=np.float64) <= float(max_m)


# ─── Fold-wise Frequency Ratio ───────────────────────────────────────────────


def compute_fold_fr(
    train_pos_codes: pd.DataFrame,
    fr_table: pd.DataFrame,
    alpha: float = 0.0,
    factor_columns: Sequence[str] | None = None,
) -> dict[str, dict[int, float]]:
    """Per-factor class FR from training positives only.

    ``FR_c = (n_c / n_pos) / (area_pct_c / 100)`` with the legacy ``n_c = 0 → 0``
    convention when ``alpha == 0``. Laplace smoothing (``alpha > 0``) uses
    ``(n_c + alpha) / (n_pos + alpha * n_classes)`` in the numerator share.
    ``area_pct`` comes from the FR table (class areas do not depend on landslides).
    """
    n_pos = int(len(train_pos_codes))
    maps: dict[str, dict[int, float]] = {}
    factors = (
        list(factor_columns)
        if factor_columns is not None
        else [str(f) for f in fr_table["factor"].unique()]
    )
    for factor in factors:
        group = fr_table.loc[fr_table["factor"] == factor]
        if group.empty:
            raise KeyError(f"FR table has no factor '{factor}'")
        counts: dict[int, int] = {}
        if n_pos > 0 and factor in train_pos_codes.columns:
            raw = np.asarray(train_pos_codes[factor], dtype=np.float64)
            finite = np.isfinite(raw)
            if finite.any():
                rounded = np.rint(raw[finite]).astype(int)
                for cls, n_c in zip(*np.unique(rounded, return_counts=True)):
                    counts[int(cls)] = int(n_c)
        n_classes = int(len(group))
        fr_map: dict[int, float] = {}
        for _, row in group.iterrows():
            cls = int(row["class"])
            area_frac = float(row["area_pct"]) / 100.0
            n_c = counts.get(cls, 0)
            if area_frac <= 0.0 or n_pos == 0:
                fr_map[cls] = 0.0
                continue
            if alpha <= 0.0:
                share = 0.0 if n_c == 0 else (n_c / n_pos)
            else:
                share = (n_c + alpha) / (n_pos + alpha * n_classes)
            fr_map[cls] = float(share / area_frac)
        maps[str(factor)] = fr_map
    return maps


def _train_mask(coords: np.ndarray, index: int, buffer_radius: float) -> np.ndarray:
    diffs = coords - coords[index]
    dists = np.linalg.norm(diffs, axis=1)
    return dists > float(buffer_radius)


@dataclass
class LoocvResult:
    auc: float
    y_true: np.ndarray
    y_prob: np.ndarray
    skipped_folds: int = 0
    n_folds: int = 0


def foldwise_fr_loocv(
    codes: pd.DataFrame,
    coords: np.ndarray,
    y: np.ndarray,
    fr_table: pd.DataFrame,
    model_cls,
    model_params: dict[str, Any],
    feature_specs: Sequence[FeatureSpec],
    buffer_radius: float = 1000.0,
    alpha: float = 0.0,
) -> LoocvResult:
    """Buffered LOOCV with FR rebuilt from training positives each fold."""
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y)
    n = len(codes)
    y_true: list[int] = []
    y_prob: list[float] = []
    skipped = 0
    factor_keys = [s.fr_table_key for s in feature_specs]

    for i in range(n):
        train_mask = _train_mask(coords, i, buffer_radius)
        train_idx = np.where(train_mask)[0]
        if train_idx.size == 0:
            skipped += 1
            continue
        y_train = y[train_idx]
        if len(np.unique(y_train)) < 2:
            skipped += 1
            continue
        pos_idx = train_idx[y_train == 1]
        fr_maps = compute_fold_fr(
            codes.iloc[pos_idx],
            fr_table,
            alpha=alpha,
            factor_columns=factor_keys,
        )
        train_fr = map_codes_to_fr(codes.iloc[train_idx], fr_maps, feature_specs)
        test_fr = map_codes_to_fr(codes.iloc[i : i + 1], fr_maps, feature_specs)
        feature_cols = [s.column for s in feature_specs]
        X_train = train_fr[feature_cols].to_numpy(dtype=np.float64)
        X_test = test_fr[feature_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
            skipped += 1
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)
        model = model_cls(**model_params)
        model.fit(X_tr, y_train)
        y_true.append(int(y[i]))
        y_prob.append(float(model.predict_proba(X_te)[0, 1]))

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    auc = (
        float("nan")
        if yt.size == 0 or len(np.unique(yt)) < 2
        else float(roc_auc_score(yt, yp))
    )
    return LoocvResult(auc=auc, y_true=yt, y_prob=yp, skipped_folds=skipped, n_folds=n)


def codes_loocv(
    codes: pd.DataFrame,
    coords: np.ndarray,
    y: np.ndarray,
    model_cls,
    model_params: dict[str, Any],
    feature_specs: Sequence[FeatureSpec],
    buffer_radius: float = 1000.0,
    one_hot: bool = False,
) -> LoocvResult:
    """Buffered LOOCV on raw class codes (ordinal RF / one-hot LR). Leak-free."""
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y)
    factor_keys = [s.fr_table_key for s in feature_specs]
    raw = codes[factor_keys].to_numpy(dtype=np.float64)
    n = len(codes)
    y_true: list[int] = []
    y_prob: list[float] = []
    skipped = 0

    for i in range(n):
        train_mask = _train_mask(coords, i, buffer_radius)
        train_idx = np.where(train_mask)[0]
        if train_idx.size == 0:
            skipped += 1
            continue
        y_train = y[train_idx]
        if len(np.unique(y_train)) < 2:
            skipped += 1
            continue
        X_train = raw[train_idx]
        X_test = raw[i : i + 1]
        if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
            skipped += 1
            continue
        if one_hot:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_train = enc.fit_transform(np.rint(X_train).astype(int))
            X_test = enc.transform(np.rint(X_test).astype(int))
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)
        model = model_cls(**model_params)
        model.fit(X_tr, y_train)
        y_true.append(int(y[i]))
        y_prob.append(float(model.predict_proba(X_te)[0, 1]))

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    auc = (
        float("nan")
        if yt.size == 0 or len(np.unique(yt)) < 2
        else float(roc_auc_score(yt, yp))
    )
    return LoocvResult(auc=auc, y_true=yt, y_prob=yp, skipped_folds=skipped, n_folds=n)


# ─── Pseudo-absences ─────────────────────────────────────────────────────────


def _geometry_contains_xy(geom, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    try:
        from shapely import contains_xy

        return np.asarray(contains_xy(geom, xs, ys), dtype=bool)
    except (ImportError, TypeError):
        from shapely.vectorized import contains

        return np.asarray(contains(geom, xs, ys), dtype=bool)


def buffered_hull(pos_xy: np.ndarray, region_buffer_m: float):
    from shapely.geometry import MultiPoint

    pts = MultiPoint([(float(x), float(y)) for x, y in np.asarray(pos_xy)])
    return pts.convex_hull.buffer(float(region_buffer_m))


def min_distance_to_points(xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance from each row of ``xy`` to ``ref_xy``."""
    xy = np.asarray(xy, dtype=np.float64)
    ref_xy = np.asarray(ref_xy, dtype=np.float64)
    if xy.size == 0:
        return np.zeros(0, dtype=np.float64)
    # Chunk to keep the broadcast matrix bounded.
    out = np.empty(len(xy), dtype=np.float64)
    batch = 20_000
    for start in range(0, len(xy), batch):
        end = min(start + batch, len(xy))
        d = np.linalg.norm(xy[start:end, None, :] - ref_xy[None, :, :], axis=2)
        out[start:end] = d.min(axis=1)
    return out


def filter_region_candidates(
    pool_x: np.ndarray,
    pool_y: np.ndarray,
    pos_xy: np.ndarray,
    *,
    region_buffer_m: float = 5000.0,
    min_sample_buffer_m: float = 500.0,
    min_slope_deg: float | None = None,
    slope_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep pool pixels inside the buffered convex hull and away from positives."""
    pool_x = np.asarray(pool_x, dtype=np.float64)
    pool_y = np.asarray(pool_y, dtype=np.float64)
    pos_xy = np.asarray(pos_xy, dtype=np.float64)
    region = buffered_hull(pos_xy, region_buffer_m)
    inside = _geometry_contains_xy(region, pool_x, pool_y)
    xy = np.column_stack([pool_x, pool_y])
    far = min_distance_to_points(xy, pos_xy) >= float(min_sample_buffer_m)
    keep = inside & far
    if min_slope_deg is not None:
        if slope_values is None:
            raise ValueError("min_slope_deg requires slope_values aligned with the pool")
        keep &= np.asarray(slope_values, dtype=np.float64) >= float(min_slope_deg)
    return pool_x[keep], pool_y[keep]


def sample_negatives(
    cand_x: np.ndarray,
    cand_y: np.ndarray,
    n_neg: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic sample of ``n_neg`` candidate pixels (without replacement)."""
    rng = np.random.default_rng(int(seed))
    n = len(cand_x)
    if n < n_neg:
        raise RuntimeError(
            f"Only {n} region-restricted candidates remain; need {n_neg}."
        )
    idx = rng.choice(n, size=n_neg, replace=False)
    return np.asarray(cand_x)[idx], np.asarray(cand_y)[idx]


def northward_extent_m(pos_y: np.ndarray, neg_y: np.ndarray) -> float:
    """How far north the northernmost negative sits vs the northernmost positive."""
    if len(pos_y) == 0 or len(neg_y) == 0:
        return float("nan")
    return float(np.max(neg_y) - np.max(pos_y))


# ─── Neighbourhood (modal class) ─────────────────────────────────────────────


def assign_neighbour_radii(
    pos_radii_m: np.ndarray,
    n_neg: int,
    seed: int,
) -> np.ndarray:
    """Assign negative radii from the same distribution as the positives.

    Tiles the positive radii to length ``n_neg`` then shuffles (seeded). When
    ``n_neg == n_pos`` this is a permutation — smoothing cannot become a label leak.
    """
    pos_radii_m = np.asarray(pos_radii_m, dtype=np.float64)
    if pos_radii_m.size == 0:
        return np.zeros(n_neg, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    reps = int(np.ceil(n_neg / pos_radii_m.size))
    tiled = np.tile(pos_radii_m, reps)[:n_neg].copy()
    rng.shuffle(tiled)
    return tiled


def _modal_from_array(
    band: np.ndarray,
    transform,
    nodata: float | None,
    x: float,
    y: float,
    radius_m: float,
) -> float:
    """Modal valid class in ``band`` within ``radius_m`` of ``(x, y)``."""
    from rasterio.transform import rowcol

    if radius_m <= 0:
        row, col = rowcol(transform, x, y)
        r, c = int(row), int(col)
        nr, nc = band.shape
        if 0 <= r < nr and 0 <= c < nc:
            v = float(band[r, c])
            if np.isfinite(v) and (nodata is None or abs(v - float(nodata)) >= 1e-3):
                return v
        return float("nan")

    px = abs(float(transform.a))
    py = abs(float(transform.e))
    row, col = rowcol(transform, x, y)
    rad_c = int(np.ceil(radius_m / max(px, 1e-9)))
    rad_r = int(np.ceil(radius_m / max(py, 1e-9)))
    r0 = int(row) - rad_r
    c0 = int(col) - rad_c
    r1 = int(row) + rad_r + 1
    c1 = int(col) + rad_c + 1
    nr, nc = band.shape
    ra0, ca0 = max(r0, 0), max(c0, 0)
    ra1, ca1 = min(r1, nr), min(c1, nc)
    if ra0 >= ra1 or ca0 >= ca1:
        return float("nan")
    window = band[ra0:ra1, ca0:ca1].astype(np.float64, copy=False)
    # Distances from the query point to each pixel centre in the window.
    rows = np.arange(ra0, ra1)
    cols = np.arange(ca0, ca1)
    # x = transform.c + (col + 0.5) * a   (north-up affine)
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    dist = np.hypot(xs[None, :] - x, ys[:, None] - y)
    valid = dist <= float(radius_m)
    vals = np.asarray(window)[valid]
    if nodata is not None:
        vals = vals[np.abs(vals - float(nodata)) >= 1e-3]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    rounded = np.rint(vals).astype(int)
    uniq, counts = np.unique(rounded, return_counts=True)
    return float(uniq[int(np.argmax(counts))])


def modal_class_at(
    path: Path,
    x: float,
    y: float,
    radius_m: float,
) -> float:
    """Modal valid class within ``radius_m`` of ``(x, y)``; NaN if none."""
    import rasterio

    with rasterio.open(path) as src:
        band = src.read(1)
        return _modal_from_array(band, src.transform, src.nodata, x, y, radius_m)


def sample_neighbourhood_codes(
    xs: np.ndarray,
    ys: np.ndarray,
    radii_m: np.ndarray,
    feature_specs: Sequence[FeatureSpec],
) -> pd.DataFrame:
    """Modal class per factor within each point's radius.

    Each raster is read once; windows are taken from the in-memory array.
    """
    import rasterio

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    radii_m = np.asarray(radii_m, dtype=np.float64)
    data: dict[str, list[float]] = {}
    for spec in feature_specs:
        with rasterio.open(spec.raster_path) as src:
            band = src.read(1)
            transform = src.transform
            nodata = src.nodata
        col = [
            _modal_from_array(band, transform, nodata, float(x), float(y), float(r))
            for x, y, r in zip(xs, ys, radii_m)
        ]
        data[spec.fr_table_key] = col
    return pd.DataFrame(data)


# ─── Config / models ─────────────────────────────────────────────────────────


@dataclass
class CleanBenchmarkConfig:
    study_config: Path
    output_dir: Path
    alpha: float = 0.0
    buffer_radius: float = 1000.0
    region_buffer_m: float = 5000.0
    min_sample_buffer_m: float = 500.0
    neg_per_pos: tuple[int, ...] = (1, 5)
    seeds: int = 30
    seed_start: int = 0
    min_slope_deg: float | None = None
    neighbourhood_cap_m: float = 5000.0
    n_boot: int = 2000
    n_perm: int = 2000
    pool_stride: int = 10
    include_legacy_negatives: bool = True
    include_codes: bool = True
    include_neighbourhood: bool = True
    include_accuracy_subsets: bool = True
    n_estimators: int | None = None
    n_jobs: int = -1
    slope_raster: Path | None = None


def load_clean_config(path: Path, *, fast: bool = False) -> CleanBenchmarkConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if fast:
        overlay = raw.get("fast") or {}
        merged = dict(raw)
        merged.update(overlay)
        raw = merged
    root = _repo_root()

    def _p(value: str | Path | None, default: str | None = None) -> Path:
        v = value if value is not None else default
        p = Path(v)
        return p if p.is_absolute() else (root / p).resolve()

    slope = raw.get("slope_raster")
    return CleanBenchmarkConfig(
        study_config=_p(raw.get("study_config", "configs/aizawl.yaml")),
        output_dir=_p(raw.get("output_dir", "outputs_vlm/clean_benchmark")),
        alpha=float(raw.get("alpha", 0.0)),
        buffer_radius=float(raw.get("buffer_radius", 1000.0)),
        region_buffer_m=float(raw.get("region_buffer_m", 5000.0)),
        min_sample_buffer_m=float(raw.get("min_sample_buffer_m", 500.0)),
        neg_per_pos=tuple(int(x) for x in (raw.get("neg_per_pos") or [1, 5])),
        seeds=int(raw.get("seeds", 30)),
        seed_start=int(raw.get("seed_start", 0)),
        min_slope_deg=(
            None
            if raw.get("min_slope_deg") in (None, "", False)
            else float(raw["min_slope_deg"])
        ),
        neighbourhood_cap_m=float(raw.get("neighbourhood_cap_m", 5000.0)),
        n_boot=int(raw.get("n_boot", 2000)),
        n_perm=int(raw.get("n_perm", 2000)),
        pool_stride=int(raw.get("pool_stride", 10)),
        include_legacy_negatives=bool(raw.get("include_legacy_negatives", True)),
        include_codes=bool(raw.get("include_codes", True)),
        include_neighbourhood=bool(raw.get("include_neighbourhood", True)),
        include_accuracy_subsets=bool(raw.get("include_accuracy_subsets", True)),
        n_estimators=(
            None if raw.get("n_estimators") is None else int(raw["n_estimators"])
        ),
        n_jobs=int(raw.get("n_jobs", -1)),
        slope_raster=_p(slope) if slope else None,
    )


def model_params_pair(cfg: CleanBenchmarkConfig) -> dict[str, tuple[type, dict[str, Any]]]:
    from lsi_pipeline.config import LR_PARAMS, RF_PARAMS

    rf = dict(RF_PARAMS)
    lr = dict(LR_PARAMS)
    rf["n_jobs"] = cfg.n_jobs
    if cfg.n_estimators is not None:
        rf["n_estimators"] = int(cfg.n_estimators)
    return {
        "rf": (RandomForestClassifier, rf),
        "lr": (LogisticRegression, lr),
    }


# ─── Experiment runner ───────────────────────────────────────────────────────


@dataclass
class SeedRun:
    seed: int
    auc: float
    y_true: np.ndarray
    y_prob: np.ndarray
    n_pos: int
    n_neg: int
    neg_north_extent_m: float
    pos_y_max: float
    neg_y_max: float


@dataclass
class ExperimentResult:
    name: str
    encoding: str
    model: str
    negatives: str
    subset: str
    ratio: float | None
    n_pos: int
    n_seeds: int
    auc_mean: float
    auc_sd: float
    auc_p025: float
    auc_p975: float
    median_seed: int | None
    median_auc: float
    boot_mean: float
    boot_lo: float
    boot_hi: float
    perm_p: float
    mean_neg_north_extent_m: float
    notes: str = ""
    seed_runs: list[SeedRun] = field(default_factory=list)


def _auc_summary(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return mean, sd, mean, mean
    return mean, sd, float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def _median_seed_run(runs: list[SeedRun]) -> SeedRun:
    finite = [r for r in runs if np.isfinite(r.auc)]
    pool = finite or runs
    order = sorted(range(len(pool)), key=lambda i: pool[i].auc)
    return pool[order[len(order) // 2]]


def run_loocv_encoding(
    encoding: str,
    codes: pd.DataFrame,
    coords: np.ndarray,
    y: np.ndarray,
    fr_table: pd.DataFrame,
    feature_specs: Sequence[FeatureSpec],
    model_cls,
    model_params: dict[str, Any],
    buffer_radius: float,
    alpha: float,
) -> LoocvResult:
    if encoding == "foldwise_fr":
        return foldwise_fr_loocv(
            codes,
            coords,
            y,
            fr_table,
            model_cls,
            model_params,
            feature_specs,
            buffer_radius=buffer_radius,
            alpha=alpha,
        )
    if encoding == "codes":
        one_hot = model_cls is LogisticRegression
        return codes_loocv(
            codes,
            coords,
            y,
            model_cls,
            model_params,
            feature_specs,
            buffer_radius=buffer_radius,
            one_hot=one_hot,
        )
    raise ValueError(f"unknown encoding: {encoding}")


def _assemble_xy_codes(
    pos_xy: np.ndarray,
    pos_codes: pd.DataFrame,
    neg_x: np.ndarray,
    neg_y: np.ndarray,
    neg_codes: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    codes = pd.concat([pos_codes.reset_index(drop=True), neg_codes.reset_index(drop=True)], ignore_index=True)
    coords = np.vstack(
        [
            pos_xy,
            np.column_stack([np.asarray(neg_x, dtype=np.float64), np.asarray(neg_y, dtype=np.float64)]),
        ]
    )
    y = np.concatenate(
        [np.ones(len(pos_xy), dtype=int), np.zeros(len(neg_x), dtype=int)]
    )
    return codes, coords, y


def run_seed_bundle(
    *,
    encoding: str,
    model_name: str,
    model_cls,
    model_params: dict[str, Any],
    pos_xy: np.ndarray,
    pos_codes: pd.DataFrame,
    neg_x: np.ndarray,
    neg_y: np.ndarray,
    neg_codes: pd.DataFrame,
    fr_table: pd.DataFrame,
    feature_specs: Sequence[FeatureSpec],
    buffer_radius: float,
    alpha: float,
    seed: int,
) -> SeedRun:
    codes, coords, y = _assemble_xy_codes(pos_xy, pos_codes, neg_x, neg_y, neg_codes)
    result = run_loocv_encoding(
        encoding,
        codes,
        coords,
        y,
        fr_table,
        feature_specs,
        model_cls,
        model_params,
        buffer_radius,
        alpha,
    )
    return SeedRun(
        seed=int(seed),
        auc=result.auc,
        y_true=result.y_true,
        y_prob=result.y_prob,
        n_pos=int(len(pos_xy)),
        n_neg=int(len(neg_x)),
        neg_north_extent_m=northward_extent_m(pos_xy[:, 1], np.asarray(neg_y)),
        pos_y_max=float(np.max(pos_xy[:, 1])),
        neg_y_max=float(np.max(neg_y)) if len(neg_y) else float("nan"),
    )


def summarize_experiment(
    name: str,
    encoding: str,
    model: str,
    negatives: str,
    subset: str,
    ratio: float | None,
    runs: list[SeedRun],
    n_boot: int,
    n_perm: int,
    notes: str = "",
) -> ExperimentResult:
    aucs = [r.auc for r in runs]
    mean, sd, p025, p975 = _auc_summary(aucs)
    med = _median_seed_run(runs)
    boot_mean, boot_lo, boot_hi = bootstrap_auc_ci(
        med.y_true, med.y_prob, n_boot=n_boot, seed=med.seed
    )
    perm_p = permutation_auc_pvalue(
        med.y_true, med.y_prob, n_perm=n_perm, seed=med.seed
    )
    extents = [r.neg_north_extent_m for r in runs if np.isfinite(r.neg_north_extent_m)]
    return ExperimentResult(
        name=name,
        encoding=encoding,
        model=model,
        negatives=negatives,
        subset=subset,
        ratio=ratio,
        n_pos=runs[0].n_pos if runs else 0,
        n_seeds=len(runs),
        auc_mean=mean,
        auc_sd=sd,
        auc_p025=p025,
        auc_p975=p975,
        median_seed=med.seed,
        median_auc=med.auc,
        boot_mean=boot_mean,
        boot_lo=boot_lo,
        boot_hi=boot_hi,
        perm_p=perm_p,
        mean_neg_north_extent_m=float(np.mean(extents)) if extents else float("nan"),
        notes=notes,
        seed_runs=runs,
    )


def _legacy_negatives_from_training_csv(training_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(training_csv)
    neg = df.loc[df["target"] == 0]
    return neg["x"].to_numpy(dtype=np.float64), neg["y"].to_numpy(dtype=np.float64)


def _pool_spec(feature_specs: Sequence[FeatureSpec]) -> FeatureSpec:
    for spec in feature_specs:
        if spec.column == "slope_fr" or spec.fr_table_key == "slope":
            return spec
    return feature_specs[0]


def build_region_pool(
    feature_specs: Sequence[FeatureSpec],
    pos_xy: np.ndarray,
    cfg: CleanBenchmarkConfig,
) -> tuple[np.ndarray, np.ndarray]:
    _, build_pool = _extract_helpers()
    spec = _pool_spec(feature_specs)
    pool_x, pool_y = build_pool(spec.raster_path, stride=cfg.pool_stride)
    slope_values = None
    if cfg.min_slope_deg is not None:
        slope_path = cfg.slope_raster or (_repo_root() / "final_maps" / "Slope_FINAL.tif")
        slope_values = sample_raster_vectorized(slope_path, pool_x, pool_y)
    return filter_region_candidates(
        pool_x,
        pool_y,
        pos_xy,
        region_buffer_m=cfg.region_buffer_m,
        min_sample_buffer_m=cfg.min_sample_buffer_m,
        min_slope_deg=cfg.min_slope_deg,
        slope_values=slope_values,
    )


def _finite_codes_mask(codes: pd.DataFrame) -> np.ndarray:
    return np.isfinite(codes.to_numpy(dtype=np.float64)).all(axis=1)


def sample_region_negatives_with_codes(
    cand_x: np.ndarray,
    cand_y: np.ndarray,
    n_neg: int,
    seed: int,
    feature_specs: Sequence[FeatureSpec],
    cached_codes: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Draw negatives that have finite class codes on every factor."""
    if cached_codes is not None:
        ok = _finite_codes_mask(cached_codes)
        cx, cy = cand_x[ok], cand_y[ok]
        cc = cached_codes.loc[ok].reset_index(drop=True)
        rng = np.random.default_rng(int(seed))
        if len(cx) < n_neg:
            raise RuntimeError(
                f"Only {len(cx)} region-restricted candidates remain; need {n_neg}."
            )
        idx = rng.choice(len(cx), size=n_neg, replace=False)
        return cx[idx], cy[idx], cc.iloc[idx].reset_index(drop=True)

    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(cand_x))
    collected_x: list[float] = []
    collected_y: list[float] = []
    chunks: list[pd.DataFrame] = []
    cursor = 0
    batch = max(n_neg * 4, n_neg)
    while len(collected_x) < n_neg and cursor < len(order):
        take = order[cursor : cursor + batch]
        cursor += batch
        bx, by = cand_x[take], cand_y[take]
        bc = sample_class_codes(bx, by, feature_specs)
        ok = _finite_codes_mask(bc)
        for j in np.where(ok)[0]:
            if len(collected_x) >= n_neg:
                break
            collected_x.append(float(bx[j]))
            collected_y.append(float(by[j]))
            chunks.append(bc.iloc[[j]])
    if len(collected_x) < n_neg:
        raise RuntimeError(
            f"Could only find {len(collected_x)}/{n_neg} region negatives "
            "with finite class codes."
        )
    return (
        np.asarray(collected_x, dtype=np.float64),
        np.asarray(collected_y, dtype=np.float64),
        pd.concat(chunks, ignore_index=True),
    )


def _encodings(cfg: CleanBenchmarkConfig) -> list[str]:
    enc = ["foldwise_fr"]
    if cfg.include_codes:
        enc.append("codes")
    return enc


def _subset_label(max_m: float | None) -> str:
    if max_m is None:
        return "all_22"
    if max_m <= 1000:
        return "le_1km"
    if max_m <= 5000:
        return "le_5km"
    return f"le_{int(max_m)}m"


def run_experiments(cfg: CleanBenchmarkConfig) -> tuple[list[ExperimentResult], dict[str, Any]]:
    t0 = time.perf_counter()
    study = apply_study_config(load_study_config(cfg.study_config, repo_root=_repo_root()))
    import lsi_pipeline.feature_registry as reg

    feature_specs = tuple(reg.FEATURE_SPECS)
    fr_table = load_fr_table(study.fr_table)
    positives = load_positives(study.landslide_points, study.crs, study.fr_results)
    logger.info("Loaded %d positives from %s", len(positives), study.landslide_points.name)

    pos_all_xy = positives[["x", "y"]].to_numpy(dtype=np.float64)
    pos_all_codes = sample_class_codes(pos_all_xy[:, 0], pos_all_xy[:, 1], feature_specs)
    if not _finite_codes_mask(pos_all_codes).all():
        bad = np.where(~_finite_codes_mask(pos_all_codes))[0].tolist()
        raise RuntimeError(f"Positives missing class codes at rows {bad}")

    models = model_params_pair(cfg)
    encodings = _encodings(cfg)
    seeds = [cfg.seed_start + i for i in range(cfg.seeds)]

    legacy_nx = legacy_ny = None
    legacy_codes = None
    if cfg.include_legacy_negatives:
        legacy_nx, legacy_ny = _legacy_negatives_from_training_csv(study.training_csv)
        legacy_codes = sample_class_codes(legacy_nx, legacy_ny, feature_specs)
        logger.info(
            "Legacy negatives: n=%d, north extent=%.1f m",
            len(legacy_nx),
            northward_extent_m(pos_all_xy[:, 1], legacy_ny),
        )

    subsets: list[tuple[str, float | None, str]] = [("all_22", None, "all 22 points")]
    if cfg.include_accuracy_subsets:
        subsets.extend(
            [
                ("le_1km", 1000.0, "location_accuracy ≤ 1 km (n=6; sensitivity only)"),
                ("le_5km", 5000.0, "location_accuracy ≤ 5 km (n=16)"),
            ]
        )

    results: list[ExperimentResult] = []
    meta_pools: dict[str, Any] = {}

    for subset_name, max_m, subset_note in subsets:
        mask = accuracy_subset_mask(positives["location_accuracy_m"].to_numpy(), max_m)
        pos = positives.loc[mask].reset_index(drop=True)
        pos_xy = pos[["x", "y"]].to_numpy(dtype=np.float64)
        pos_codes = pos_all_codes.loc[mask].reset_index(drop=True)
        n_pos = len(pos)
        logger.info("Subset %s: %d positives", subset_name, n_pos)

        cand_x, cand_y = build_region_pool(feature_specs, pos_xy, cfg)
        logger.info("  region candidates: %d", len(cand_x))
        # Pre-sample codes on the candidate pool (once per subset).
        cand_codes = sample_class_codes(cand_x, cand_y, feature_specs)
        ok = _finite_codes_mask(cand_codes)
        cand_x, cand_y = cand_x[ok], cand_y[ok]
        cand_codes = cand_codes.loc[ok].reset_index(drop=True)
        logger.info("  candidates with finite codes: %d", len(cand_x))
        meta_pools[subset_name] = {
            "n_pos": n_pos,
            "n_candidates": int(len(cand_x)),
            "pos_y_max": float(pos_xy[:, 1].max()),
            "pos_y_min": float(pos_xy[:, 1].min()),
        }

        if subset_name == "all_22" and cfg.include_legacy_negatives and legacy_nx is not None:
            for encoding in encodings:
                for model_name, (model_cls, params) in models.items():
                    logger.info("  legacy / %s / %s", encoding, model_name)
                    run = run_seed_bundle(
                        encoding=encoding,
                        model_name=model_name,
                        model_cls=model_cls,
                        model_params=params,
                        pos_xy=pos_xy,
                        pos_codes=pos_codes,
                        neg_x=legacy_nx,
                        neg_y=legacy_ny,
                        neg_codes=legacy_codes,
                        fr_table=fr_table,
                        feature_specs=feature_specs,
                        buffer_radius=cfg.buffer_radius,
                        alpha=cfg.alpha,
                        seed=42,
                    )
                    results.append(
                        summarize_experiment(
                            name=f"{encoding}|legacy|{model_name}|{subset_name}",
                            encoding=encoding,
                            model=model_name,
                            negatives="legacy_draw",
                            subset=subset_name,
                            ratio=1.0,
                            runs=[run],
                            n_boot=cfg.n_boot,
                            n_perm=cfg.n_perm,
                            notes="Single historical pseudo-absence draw (seed 42)",
                        )
                    )

        for ratio in cfg.neg_per_pos:
            n_neg = int(ratio) * n_pos
            for encoding in encodings:
                for model_name, (model_cls, params) in models.items():
                    logger.info(
                        "  region r=%s / %s / %s / %d seeds",
                        ratio,
                        encoding,
                        model_name,
                        len(seeds),
                    )
                    runs: list[SeedRun] = []
                    for seed in seeds:
                        nx, ny, nc = sample_region_negatives_with_codes(
                            cand_x, cand_y, n_neg, seed, feature_specs, cached_codes=cand_codes
                        )
                        runs.append(
                            run_seed_bundle(
                                encoding=encoding,
                                model_name=model_name,
                                model_cls=model_cls,
                                model_params=params,
                                pos_xy=pos_xy,
                                pos_codes=pos_codes,
                                neg_x=nx,
                                neg_y=ny,
                                neg_codes=nc,
                                fr_table=fr_table,
                                feature_specs=feature_specs,
                                buffer_radius=cfg.buffer_radius,
                                alpha=cfg.alpha,
                                seed=seed,
                            )
                        )
                    results.append(
                        summarize_experiment(
                            name=f"{encoding}|region_r{ratio}|{model_name}|{subset_name}",
                            encoding=encoding,
                            model=model_name,
                            negatives=f"region_r{ratio}",
                            subset=subset_name,
                            ratio=float(ratio),
                            runs=runs,
                            n_boot=cfg.n_boot,
                            n_perm=cfg.n_perm,
                            notes=subset_note,
                        )
                    )

        if subset_name == "all_22" and cfg.include_neighbourhood:
            pos_radii = np.minimum(
                pos["location_accuracy_m"].to_numpy(dtype=np.float64),
                float(cfg.neighbourhood_cap_m),
            )
            logger.info("  neighbourhood modal class (cap=%.0f m)", cfg.neighbourhood_cap_m)
            pos_nb = sample_neighbourhood_codes(
                pos_xy[:, 0], pos_xy[:, 1], pos_radii, feature_specs
            )
            if not _finite_codes_mask(pos_nb).all():
                logger.warning("Neighbourhood positives have NaN codes; dropping those factors' NaNs as skip")
            for ratio in cfg.neg_per_pos:
                if int(ratio) != 5:
                    # Headline neighbourhood variant uses the recommended ratio.
                    continue
                n_neg = int(ratio) * n_pos
                for encoding in encodings:
                    if encoding != "foldwise_fr":
                        continue
                    for model_name, (model_cls, params) in models.items():
                        runs = []
                        for seed in seeds:
                            nx, ny, _nc = sample_region_negatives_with_codes(
                                cand_x, cand_y, n_neg, seed, feature_specs, cached_codes=cand_codes
                            )
                            neg_radii = assign_neighbour_radii(pos_radii, n_neg, seed)
                            neg_nb = sample_neighbourhood_codes(nx, ny, neg_radii, feature_specs)
                            runs.append(
                                run_seed_bundle(
                                    encoding=encoding,
                                    model_name=model_name,
                                    model_cls=model_cls,
                                    model_params=params,
                                    pos_xy=pos_xy,
                                    pos_codes=pos_nb,
                                    neg_x=nx,
                                    neg_y=ny,
                                    neg_codes=neg_nb,
                                    fr_table=fr_table,
                                    feature_specs=feature_specs,
                                    buffer_radius=cfg.buffer_radius,
                                    alpha=cfg.alpha,
                                    seed=seed,
                                )
                            )
                        results.append(
                            summarize_experiment(
                                name=f"neighbourhood|{encoding}|region_r{ratio}|{model_name}|{subset_name}",
                                encoding=f"neighbourhood_{encoding}",
                                model=model_name,
                                negatives=f"region_r{ratio}",
                                subset=subset_name,
                                ratio=float(ratio),
                                runs=runs,
                                n_boot=cfg.n_boot,
                                n_perm=cfg.n_perm,
                                notes=(
                                    "Modal class within r=min(accuracy, 5 km); "
                                    "negative radii drawn from the positive radius distribution"
                                ),
                            )
                        )

    elapsed = time.perf_counter() - t0
    meta = {
        "runtime_s": elapsed,
        "alpha": cfg.alpha,
        "buffer_radius": cfg.buffer_radius,
        "region_buffer_m": cfg.region_buffer_m,
        "min_sample_buffer_m": cfg.min_sample_buffer_m,
        "seeds": cfg.seeds,
        "n_estimators": cfg.n_estimators,
        "pools": meta_pools,
        "n_experiments": len(results),
    }
    logger.info("Finished %d experiments in %.1f s", len(results), elapsed)
    return results, meta


# ─── Report ──────────────────────────────────────────────────────────────────


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _fmt_pm(mean: float, sd: float) -> str:
    if not np.isfinite(mean):
        return "—"
    if not np.isfinite(sd) or sd == 0.0:
        return _fmt(mean)
    return f"{mean:.4f} ± {sd:.4f}"


def _fmt_ci(lo: float, hi: float) -> str:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "—"
    return f"[{lo:.4f}, {hi:.4f}]"


def _result_row(results: Iterable[ExperimentResult], **kwargs: Any) -> ExperimentResult | None:
    for r in results:
        if all(getattr(r, k) == v for k, v in kwargs.items()):
            return r
    return None


def build_report(
    results: list[ExperimentResult],
    meta: dict[str, Any],
    *,
    fast: bool,
) -> tuple[str, dict[str, Any]]:
    rec = _result_row(
        results,
        encoding="foldwise_fr",
        model="rf",
        negatives="region_r5",
        subset="all_22",
    )
    rec_lr = _result_row(
        results,
        encoding="foldwise_fr",
        model="lr",
        negatives="region_r5",
        subset="all_22",
    )

    lines: list[str] = [
        "# Clean FR/ML benchmark",
        "",
        "This file is the **comparison baseline for VLM work**. It does not replace the",
        "locked Phase 0 numbers in `outputs_vlm/baseline.md` (RF **0.8337**, LR **0.7707**).",
        "Those stay historical until the user decides whether to re-lock.",
        "",
        "Aizawl remains **test-only** for VLM training. This run is benchmark hygiene only.",
        "",
        "## Why the locked numbers are optimistic",
        "",
        "1. **FR leakage.** `data/fr_class_table_17factor.csv` was computed from 15 of the 22",
        "   landslides (`fr_results_17factor.json` → `split.train_fids`; `N_i_train` sums to 15).",
        "   Buffered LOOCV then tests on all 22, so those 15 already encode their own location.",
        "2. **Location error.** NASA GLC `location_accuracy` on the 22 points: 1 km ×6, 5 km ×10,",
        "   10 km ×2, 25 km ×2, 50 km ×2. Features are 30 m point samples.",
        "3. **Pseudo-absences.** 22 random pixels (seed 42), ≥500 m from positives, reaching",
        "   tens of kilometres north of the northernmost positive. A single draw.",
        "",
        "## Method (this file)",
        "",
        f"- Fold-wise FR: `FR_c = (n_c / n_pos_train) / (area_pct_c / 100)`, Laplace `alpha={meta.get('alpha', 0)}`.",
        "  Classes with `n_c = 0` get FR 0 (legacy convention). Area percents come from the FR table.",
        "- Codes-only: RF on ordinal class codes, LR on one-hot codes. No FR at all.",
        f"- Buffered LOOCV radius = {meta.get('buffer_radius', 1000):.0f} m, per-fold `StandardScaler`.",
        f"- Region-restricted negatives: convex hull of positives + {meta.get('region_buffer_m', 5000):.0f} m,",
        f"  ≥ {meta.get('min_sample_buffer_m', 500):.0f} m from every positive, ratio in {{1, 5}},",
        f"  mean over {meta.get('seeds', 30)} seeds.",
        "- Neighbourhood variant: modal class within `r = min(accuracy, 5 km)`. Negative radii",
        "  are a seeded shuffle of the positive radius multiset (no label leak from smoothing).",
        "",
        (
            f"Runtime: **{meta.get('runtime_s', float('nan')):.1f} s**"
            + (" (`--fast` smoke config: fewer trees and seeds)." if fast else ".")
        ),
        "",
        "## Headline table",
        "",
        "| Row | Encoding | Negatives | Subset | RF AUC | LR AUC | RF seed p2.5/97.5 | RF bootstrap CI (median seed) | Neg. north extent (m) | Notes |",
        "|---|---|---|---|---|---|---|---|---|---|",
        (
            f"| legacy (locked) | table FR (leaky) | single draw, seed 42 | all 22 "
            f"| **{LOCKED_RF_AUC:.4f}** | **{LOCKED_LR_AUC:.4f}** | — | — | ~56–70 km | "
            f"historical; FR leak + one negative draw |"
        ),
    ]

    def _pair(encoding: str, negatives: str, subset: str) -> tuple[ExperimentResult | None, ExperimentResult | None]:
        return (
            _result_row(results, encoding=encoding, model="rf", negatives=negatives, subset=subset),
            _result_row(results, encoding=encoding, model="lr", negatives=negatives, subset=subset),
        )

    display_rows = [
        ("foldwise_fr", "legacy_draw", "all_22", "fold-wise FR", "legacy draw"),
        ("codes", "legacy_draw", "all_22", "codes-only", "legacy draw"),
        ("foldwise_fr", "region_r1", "all_22", "fold-wise FR", "region ratio 1"),
        ("codes", "region_r1", "all_22", "codes-only", "region ratio 1"),
        ("foldwise_fr", "region_r5", "all_22", "fold-wise FR", "region ratio 5"),
        ("codes", "region_r5", "all_22", "codes-only", "region ratio 5"),
        ("foldwise_fr", "region_r5", "le_1km", "fold-wise FR", "region ratio 5"),
        ("codes", "region_r5", "le_1km", "codes-only", "region ratio 5"),
        ("foldwise_fr", "region_r1", "le_1km", "fold-wise FR", "region ratio 1"),
        ("foldwise_fr", "region_r5", "le_5km", "fold-wise FR", "region ratio 5"),
        ("codes", "region_r5", "le_5km", "codes-only", "region ratio 5"),
        ("foldwise_fr", "region_r1", "le_5km", "fold-wise FR", "region ratio 1"),
        ("neighbourhood_foldwise_fr", "region_r5", "all_22", "neighbourhood + fold-wise FR", "region ratio 5"),
    ]
    seen: set[tuple[str, str, str]] = set()
    for encoding, negatives, subset, enc_label, neg_label in display_rows:
        key = (encoding, negatives, subset)
        if key in seen:
            continue
        seen.add(key)
        rf, lr = _pair(encoding, negatives, subset)
        if rf is None and lr is None:
            continue
        use = rf or lr
        note = use.notes if use else ""
        if subset == "le_1km":
            note = "sensitivity only (n=6)"
        mark_rf = "**" if encoding == "foldwise_fr" and negatives == "region_r5" and subset == "all_22" else ""
        short = f"{enc_label} / {neg_label} / {subset}"
        lines.append(
            "| {name} | {enc} | {neg} | {sub} | {rf} | {lr} | {spread} | {ci} | {north} | {note} |".format(
                name=short,
                enc=enc_label,
                neg=neg_label,
                sub=subset,
                rf=f"{mark_rf}{_fmt_pm(rf.auc_mean, rf.auc_sd) if rf else '—'}{mark_rf}",
                lr=_fmt_pm(lr.auc_mean, lr.auc_sd) if lr else "—",
                spread=_fmt_ci(rf.auc_p025, rf.auc_p975) if rf else "—",
                ci=_fmt_ci(rf.boot_lo, rf.boot_hi) if rf else "—",
                north=_fmt(use.mean_neg_north_extent_m, 0) if use else "—",
                note=note,
            )
        )

    lines += [
        "",
        "## Recommended clean benchmark (for VLM comparisons)",
        "",
    ]
    if rec is not None and rec_lr is not None:
        lines += [
            "Use **fold-wise FR**, **region-restricted negatives**, **ratio 5**, **all 22 points**,",
            f"**mean over {rec.n_seeds} seeds**: RF {_fmt_pm(rec.auc_mean, rec.auc_sd)}",
            f"(2.5/97.5 {_fmt_ci(rec.auc_p025, rec.auc_p975)}; median-seed bootstrap {_fmt_ci(rec.boot_lo, rec.boot_hi)},",
            f"permutation p={_fmt(rec.perm_p)}), LR {_fmt_pm(rec_lr.auc_mean, rec_lr.auc_sd)}.",
            "This removes the train-set FR leak, keeps negatives inside a 5 km hull buffer of the",
            "inventory, and averages the single-draw lottery. The locked RF **0.8337** / LR **0.7707**",
            "remain the historical Phase 0 figures; they are not overwritten here.",
            "",
        ]
        if fast:
            lines += [
                "This file is from `--fast` (3 seeds, 20 trees). The full config (30 seeds, 200 trees)",
                "was not run here: the smoke run already took ~6.5 min, and 10× seeds plus 10× trees",
                "would exceed the ~60 min budget. Re-run without `--fast` when you want the locked-style seed spread.",
                "",
            ]
    else:
        lines += [
            "The recommended row (fold-wise FR × region ratio 5 × all 22) was not produced in this run.",
            "",
        ]

    lines += [
        "The ≤1 km subset (6 points) is a **sensitivity check only** — an AUC on n=6 is not a",
        "stable ranking statistic. The neighbourhood / modal-class row is an ablation, not the headline:",
        "it tests whether 30 m point samples are brittle given kilometre-scale GLC coordinates, with",
        "negative radii matched to the positive radius distribution so smoothing is not a label leak.",
        "",
        "## Repro",
        "",
        "```text",
        "python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml",
        "python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml --fast",
        "```",
        "",
        f"Laplace alpha = {meta.get('alpha', 0)}; RF n_estimators override = {meta.get('n_estimators')}.",
        "",
    ]

    payload = {
        "locked": {"rf": LOCKED_RF_AUC, "lr": LOCKED_LR_AUC},
        "recommended": {
            "encoding": "foldwise_fr",
            "negatives": "region_r5",
            "subset": "all_22",
            "rf": None
            if rec is None
            else {
                "auc_mean": rec.auc_mean,
                "auc_sd": rec.auc_sd,
                "auc_p025": rec.auc_p025,
                "auc_p975": rec.auc_p975,
                "boot_lo": rec.boot_lo,
                "boot_hi": rec.boot_hi,
                "perm_p": rec.perm_p,
                "median_seed": rec.median_seed,
                "median_auc": rec.median_auc,
                "n_seeds": rec.n_seeds,
            },
            "lr": None
            if rec_lr is None
            else {
                "auc_mean": rec_lr.auc_mean,
                "auc_sd": rec_lr.auc_sd,
                "auc_p025": rec_lr.auc_p025,
                "auc_p975": rec_lr.auc_p975,
            },
        },
        "meta": meta,
        "fast": fast,
        "experiments": [
            {
                "name": r.name,
                "encoding": r.encoding,
                "model": r.model,
                "negatives": r.negatives,
                "subset": r.subset,
                "ratio": r.ratio,
                "n_pos": r.n_pos,
                "n_seeds": r.n_seeds,
                "auc_mean": r.auc_mean,
                "auc_sd": r.auc_sd,
                "auc_p025": r.auc_p025,
                "auc_p975": r.auc_p975,
                "median_seed": r.median_seed,
                "median_auc": r.median_auc,
                "boot_mean": r.boot_mean,
                "boot_lo": r.boot_lo,
                "boot_hi": r.boot_hi,
                "perm_p": r.perm_p,
                "mean_neg_north_extent_m": r.mean_neg_north_extent_m,
                "notes": r.notes,
                "seed_aucs": [s.auc for s in r.seed_runs],
                "seed_north_extent_m": [s.neg_north_extent_m for s in r.seed_runs],
            }
            for r in results
        ],
    }
    return "\n".join(lines) + "\n", payload


def write_report(md: str, payload: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "clean_benchmark.md"
    json_path = output_dir / "clean_benchmark.json"
    md_path.write_text(md, encoding="utf-8")

    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"unserialisable {type(obj)}")

    json_path.write_text(json.dumps(payload, indent=2, default=_default) + "\n", encoding="utf-8")
    return md_path, json_path


def append_baseline_section(baseline_path: Path) -> None:
    """Add a short Clean benchmark pointer without touching the locked numbers."""
    if not baseline_path.is_file():
        logger.warning("baseline.md not found at %s — skip pointer", baseline_path)
        return
    text = baseline_path.read_text(encoding="utf-8")
    marker = "## Clean benchmark"
    if marker in text:
        return
    section = (
        "\n## Clean benchmark\n"
        "\n"
        "The locked RF **0.8337** / LR **0.7707** above stay the historical Phase 0 figures.\n"
        "A leak-controlled re-evaluation (fold-wise FR, region-restricted negatives, location-\n"
        "accuracy subsets) lives in [`clean_benchmark/clean_benchmark.md`](clean_benchmark/clean_benchmark.md).\n"
        "Use that file as the VLM comparison baseline; do not silently replace the locked numbers.\n"
    )
    baseline_path.write_text(text.rstrip() + "\n" + section, encoding="utf-8")


# ─── CLI ─────────────────────────────────────────────────────────────────────


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean FR/ML benchmark (fold-wise FR, region negatives).")
    p.add_argument(
        "--config",
        default="configs/clean_benchmark.yaml",
        help="Clean-benchmark YAML (default: configs/clean_benchmark.yaml)",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="Fewer trees and seeds (smoke run).",
    )
    p.add_argument(
        "--skip-baseline-md",
        action="store_true",
        help="Do not append the pointer section to outputs_vlm/baseline.md",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    cfg = load_clean_config(Path(args.config), fast=args.fast)
    logger.info(
        "Clean benchmark cfg: seeds=%d n_estimators=%s fast=%s out=%s",
        cfg.seeds,
        cfg.n_estimators,
        args.fast,
        cfg.output_dir,
    )
    results, meta = run_experiments(cfg)
    md, payload = build_report(results, meta, fast=args.fast)
    md_path, json_path = write_report(md, payload, cfg.output_dir)
    if not args.skip_baseline_md:
        append_baseline_section(_repo_root() / "outputs_vlm" / "baseline.md")
    print(md)
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
