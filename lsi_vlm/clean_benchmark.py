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

# ESA-style LULC class codes from data/fr_class_table_17factor.csv (factor lulc).
LULC_CLASS_LABELS: dict[int, str] = {
    1: "Water",
    3: "Build-up",
    4: "Barren",
    5: "Agriculture",
    6: "Forest",
}
BUILTUP_LULC_CLASS = 3
DEFAULT_FEATURE_DROPS: tuple[tuple[str, ...], ...] = ((), ("lulc",), ("lulc", "ndvi"))
DEFAULT_NEGATIVE_DESIGNS: tuple[str, ...] = ("region", "matched")
DEFAULT_MATCHED_GROWTH_M: tuple[float, ...] = (10_000.0, 20_000.0)
# Re-run these after a reuse-json load so stratified AUCs have out-of-fold scores.
FORCE_RERUN_KEYS: frozenset[tuple[Any, ...]] = frozenset(
    {
        ("foldwise_fr", "rf", "region_r5", "all_22", ()),
        ("foldwise_fr", "lr", "region_r5", "all_22", ()),
    }
)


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
    fold_index: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=int))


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
    fold_index: list[int] = []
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
        fold_index.append(i)

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    auc = (
        float("nan")
        if yt.size == 0 or len(np.unique(yt)) < 2
        else float(roc_auc_score(yt, yp))
    )
    return LoocvResult(
        auc=auc,
        y_true=yt,
        y_prob=yp,
        skipped_folds=skipped,
        n_folds=n,
        fold_index=np.asarray(fold_index, dtype=int),
    )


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
    fold_index: list[int] = []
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
        fold_index.append(i)

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    auc = (
        float("nan")
        if yt.size == 0 or len(np.unique(yt)) < 2
        else float(roc_auc_score(yt, yp))
    )
    return LoocvResult(
        auc=auc,
        y_true=yt,
        y_prob=yp,
        skipped_folds=skipped,
        n_folds=n,
        fold_index=np.asarray(fold_index, dtype=int),
    )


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


# ─── Reporting-bias helpers (built-up rule, feature drops, matched LULC) ─────


def specs_without(
    feature_specs: Sequence[FeatureSpec],
    drop_keys: Sequence[str],
) -> tuple[FeatureSpec, ...]:
    """Return specs with ``fr_table_key`` in ``drop_keys`` removed."""
    drop = {str(k) for k in drop_keys}
    if not drop:
        return tuple(feature_specs)
    known = {s.fr_table_key for s in feature_specs}
    missing = drop - known
    if missing:
        raise KeyError(f"feature_drop keys not in specs: {sorted(missing)}")
    return tuple(s for s in feature_specs if s.fr_table_key not in drop)


def feature_frame(codes: pd.DataFrame, feature_specs: Sequence[FeatureSpec]) -> pd.DataFrame:
    """Class-code columns that would enter X for a codes-only model."""
    cols = [s.fr_table_key for s in feature_specs]
    missing = [c for c in cols if c not in codes.columns]
    if missing:
        raise KeyError(f"codes DataFrame missing factor columns {missing}")
    return codes.loc[:, cols]


def feature_drop_tag(drop_keys: Sequence[str]) -> str:
    if not drop_keys:
        return ""
    return "no_" + "_".join(str(k) for k in drop_keys)


def lulc_quotas(pos_lulc: np.ndarray, ratio: int) -> dict[int, int]:
    """Per-class negative quotas: ``quota_c = ratio * n_pos_c``."""
    raw = np.asarray(pos_lulc, dtype=np.float64)
    finite = raw[np.isfinite(raw)]
    if finite.size == 0:
        return {}
    rounded = np.rint(finite).astype(int)
    classes, counts = np.unique(rounded, return_counts=True)
    k = int(ratio)
    return {int(c): k * int(n) for c, n in zip(classes, counts)}


def builtup_rule_scores(
    lulc: np.ndarray,
    builtup_class: int = BUILTUP_LULC_CLASS,
) -> np.ndarray:
    """Shortcut score: 1 if LULC is built-up, else 0. No fitting."""
    raw = np.asarray(lulc, dtype=np.float64)
    out = np.zeros(len(raw), dtype=np.float64)
    finite = np.isfinite(raw)
    out[finite] = (np.rint(raw[finite]) == int(builtup_class)).astype(np.float64)
    return out


def builtup_rule_auc(
    lulc: np.ndarray,
    y: np.ndarray,
    builtup_class: int = BUILTUP_LULC_CLASS,
) -> float:
    scores = builtup_rule_scores(lulc, builtup_class=builtup_class)
    y = np.asarray(y)
    if y.size == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def _stratum_auc_record(
    name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    yt = np.asarray(y_true)[mask]
    yp = np.asarray(y_prob)[mask]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0 or len(np.unique(yt)) < 2:
        return {
            "stratum": name,
            "auc": None,
            "undefined": True,
            "n_pos": n_pos,
            "n_neg": n_neg,
        }
    return {
        "stratum": name,
        "auc": float(roc_auc_score(yt, yp)),
        "undefined": False,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def stratified_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    lulc: np.ndarray,
    builtup_class: int = BUILTUP_LULC_CLASS,
) -> dict[str, Any]:
    """AUC within built-up points and within non-built-up points.

    A stratum with only one class is marked ``undefined`` (AUC is not a ranking
    statistic when every labelled point is the same class).
    """
    raw = np.asarray(lulc, dtype=np.float64)
    built = np.zeros(len(raw), dtype=bool)
    finite = np.isfinite(raw)
    built[finite] = np.rint(raw[finite]) == int(builtup_class)
    return {
        "builtup": _stratum_auc_record("builtup", y_true, y_prob, built),
        "non_builtup": _stratum_auc_record("non_builtup", y_true, y_prob, ~built),
    }


def aggregate_stratified(runs: Sequence["SeedRun"]) -> dict[str, Any] | None:
    """Mean stratified AUC across seeds; n_pos/n_neg from the median-AUC seed."""
    usable = [r for r in runs if r.lulc is not None and r.y_true.size > 0]
    if not usable:
        return None
    med = _median_seed_run(list(usable))
    out: dict[str, Any] = {"median_seed": med.seed, "strata": {}}
    for name in ("builtup", "non_builtup"):
        aucs = []
        undefined = 0
        counts: list[tuple[int, int]] = []
        for r in usable:
            rec = stratified_auc(r.y_true, r.y_prob, r.lulc)[name]
            if rec["undefined"] or rec["auc"] is None:
                undefined += 1
            else:
                aucs.append(float(rec["auc"]))
                counts.append((int(rec["n_pos"]), int(rec["n_neg"])))
        if counts:
            n_pos = int(round(float(np.mean([c[0] for c in counts]))))
            n_neg = int(round(float(np.mean([c[1] for c in counts]))))
        else:
            fallback = stratified_auc(med.y_true, med.y_prob, med.lulc)[name]
            n_pos = int(fallback["n_pos"])
            n_neg = int(fallback["n_neg"])
        out["strata"][name] = {
            "auc_mean": float(np.mean(aucs)) if aucs else None,
            "auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else (0.0 if aucs else None),
            "undefined_seeds": undefined,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "undefined": not aucs,
        }
    return out


@dataclass
class MatchedDraw:
    x: np.ndarray
    y: np.ndarray
    codes: pd.DataFrame
    quotas: dict[int, int]
    growth: dict[int, float]
    notes: str = ""


def sample_lulc_matched_negatives(
    pos_lulc: np.ndarray,
    ratio: int,
    seed: int,
    region_pools: dict[float, tuple[np.ndarray, np.ndarray, pd.DataFrame]],
    *,
    base_buffer_m: float = 5000.0,
    growth_steps_m: Sequence[float] = DEFAULT_MATCHED_GROWTH_M,
) -> MatchedDraw:
    """Sample negatives whose LULC counts match ``ratio ×`` the positive counts.

    ``region_pools[buffer_m] = (x, y, codes)`` must already be hull-restricted
    and ≥ the min-distance rule. Classes that cannot fill their quota in the
    base region try each growth buffer in order (that class only).
    """
    quotas = lulc_quotas(pos_lulc, ratio)
    buffers = [float(base_buffer_m), *[float(b) for b in growth_steps_m]]
    # Unique, increasing.
    seen_b: list[float] = []
    for b in buffers:
        if b not in seen_b:
            seen_b.append(b)
    buffers = seen_b

    rng = np.random.default_rng(int(seed))
    picked_x: list[np.ndarray] = []
    picked_y: list[np.ndarray] = []
    picked_c: list[pd.DataFrame] = []
    growth: dict[int, float] = {}
    notes_parts: list[str] = []

    for cls, quota in sorted(quotas.items()):
        if quota <= 0:
            continue
        chosen_buf: float | None = None
        cls_x = cls_y = None
        cls_codes = None
        last_n = 0
        for buf in buffers:
            if buf not in region_pools:
                continue
            cx, cy, cc = region_pools[buf]
            if "lulc" not in cc.columns:
                raise KeyError("candidate codes missing 'lulc'")
            raw = np.asarray(cc["lulc"], dtype=np.float64)
            mask = np.isfinite(raw) & (np.rint(raw).astype(int) == int(cls))
            last_n = int(mask.sum())
            if last_n >= quota:
                chosen_buf = buf
                cls_x, cls_y = cx[mask], cy[mask]
                cls_codes = cc.loc[mask].reset_index(drop=True)
                break
        if chosen_buf is None or cls_x is None or cls_codes is None:
            raise RuntimeError(
                f"LULC class {cls}: only {last_n} region candidates; need {quota}."
            )
        idx = rng.choice(len(cls_x), size=quota, replace=False)
        picked_x.append(np.asarray(cls_x)[idx])
        picked_y.append(np.asarray(cls_y)[idx])
        picked_c.append(cls_codes.iloc[idx].reset_index(drop=True))
        growth[int(cls)] = float(chosen_buf)
        if chosen_buf > float(base_buffer_m) + 1e-6:
            notes_parts.append(
                f"class {cls} ({LULC_CLASS_LABELS.get(int(cls), '?')}): "
                f"grew to {chosen_buf / 1000.0:.0f} km ({quota} of {last_n})"
            )

    if not picked_x:
        raise RuntimeError("No LULC-matched negatives requested.")
    order = rng.permutation(sum(len(a) for a in picked_x))
    x = np.concatenate(picked_x)[order]
    y = np.concatenate(picked_y)[order]
    codes = pd.concat(picked_c, ignore_index=True).iloc[order].reset_index(drop=True)
    notes = "; ".join(notes_parts) if notes_parts else "all classes filled at base buffer"
    return MatchedDraw(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        codes=codes,
        quotas=quotas,
        growth=growth,
        notes=notes,
    )


def experiment_key(
    encoding: str,
    model: str,
    negatives: str,
    subset: str,
    feature_drop: Sequence[str] = (),
) -> tuple[Any, ...]:
    return (encoding, model, negatives, subset, tuple(feature_drop))


def experiment_key_of(result: "ExperimentResult") -> tuple[Any, ...]:
    return experiment_key(
        result.encoding,
        result.model,
        result.negatives,
        result.subset,
        result.feature_drop,
    )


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
    include_builtup_rule: bool = True
    n_estimators: int | None = None
    n_jobs: int = -1
    slope_raster: Path | None = None
    negative_designs: tuple[str, ...] = DEFAULT_NEGATIVE_DESIGNS
    feature_drops: tuple[tuple[str, ...], ...] = DEFAULT_FEATURE_DROPS
    matched_growth_m: tuple[float, ...] = DEFAULT_MATCHED_GROWTH_M
    export_vlm_points: bool = True
    vlm_export_ratio: int = 1
    vlm_export_seeds: tuple[int, ...] = (0, 1, 2)
    vlm_export_dir: Path | None = None
    reuse_json: Path | None = None
    new_rows_only: bool = False
    time_budget_s: float | None = None
    builtup_class: int = BUILTUP_LULC_CLASS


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
    raw_drops = raw.get("feature_drops")
    if raw_drops is None:
        feature_drops = DEFAULT_FEATURE_DROPS
    else:
        feature_drops = tuple(tuple(str(x) for x in drop) for drop in raw_drops)
    designs = raw.get("negative_designs")
    negative_designs = (
        DEFAULT_NEGATIVE_DESIGNS
        if not designs
        else tuple(str(d) for d in designs)
    )
    growth = raw.get("matched_growth_m")
    matched_growth_m = (
        DEFAULT_MATCHED_GROWTH_M
        if not growth
        else tuple(float(x) for x in growth)
    )
    export_seeds = raw.get("vlm_export_seeds")
    reuse = raw.get("reuse_json")
    export_dir = raw.get("vlm_export_dir", "data/benchmark_points")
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
        include_builtup_rule=bool(raw.get("include_builtup_rule", True)),
        n_estimators=(
            None if raw.get("n_estimators") is None else int(raw["n_estimators"])
        ),
        n_jobs=int(raw.get("n_jobs", -1)),
        slope_raster=_p(slope) if slope else None,
        negative_designs=negative_designs,
        feature_drops=feature_drops,
        matched_growth_m=matched_growth_m,
        export_vlm_points=bool(raw.get("export_vlm_points", True)),
        vlm_export_ratio=int(raw.get("vlm_export_ratio", 1)),
        vlm_export_seeds=(
            (0, 1, 2)
            if not export_seeds
            else tuple(int(s) for s in export_seeds)
        ),
        vlm_export_dir=_p(export_dir) if export_dir else None,
        reuse_json=_p(reuse) if reuse else None,
        new_rows_only=bool(raw.get("new_rows_only", False)),
        time_budget_s=(
            None
            if raw.get("time_budget_s") in (None, "", False)
            else float(raw["time_budget_s"])
        ),
        builtup_class=int(raw.get("builtup_class", BUILTUP_LULC_CLASS)),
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
    lulc: np.ndarray | None = None
    growth: dict[int, float] = field(default_factory=dict)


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
    feature_drop: tuple[str, ...] = ()
    stratified: dict[str, Any] | None = None
    matched_growth: dict[str, Any] | None = None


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
    lulc = None
    if "lulc" in codes.columns and result.fold_index.size:
        lulc = codes["lulc"].to_numpy(dtype=np.float64)[result.fold_index]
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
        lulc=lulc,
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
    feature_drop: Sequence[str] = (),
) -> ExperimentResult:
    aucs = [r.auc for r in runs]
    mean, sd, p025, p975 = _auc_summary(aucs)
    med = _median_seed_run(runs)
    if med.y_true.size and len(np.unique(med.y_true)) >= 2:
        boot_mean, boot_lo, boot_hi = bootstrap_auc_ci(
            med.y_true, med.y_prob, n_boot=n_boot, seed=med.seed
        )
        perm_p = permutation_auc_pvalue(
            med.y_true, med.y_prob, n_perm=n_perm, seed=med.seed
        )
    else:
        boot_mean = boot_lo = boot_hi = perm_p = float("nan")
    extents = [r.neg_north_extent_m for r in runs if np.isfinite(r.neg_north_extent_m)]
    growth_used = [r.growth for r in runs if r.growth]
    matched_growth = None
    if growth_used:
        classes = sorted({c for g in growth_used for c in g})
        matched_growth = {
            str(c): {
                "buffers_m": [float(g[c]) for g in growth_used if c in g],
                "max_buffer_m": max(float(g[c]) for g in growth_used if c in g),
            }
            for c in classes
        }
    extra = []
    drop = tuple(feature_drop)
    if drop:
        extra.append("dropped " + ", ".join(drop))
    if matched_growth:
        grew = [
            f"LULC {c} max {rec['max_buffer_m'] / 1000.0:.0f} km"
            for c, rec in matched_growth.items()
            if rec["max_buffer_m"] > 5000.0 + 1e-6
        ]
        if grew:
            extra.append("matched growth: " + "; ".join(grew))
    full_notes = notes
    if extra:
        full_notes = (notes + " | " if notes else "") + "; ".join(extra)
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
        notes=full_notes,
        seed_runs=runs,
        feature_drop=drop,
        stratified=aggregate_stratified(runs),
        matched_growth=matched_growth,
    )


def run_builtup_rule_seed(
    pos_xy: np.ndarray,
    pos_codes: pd.DataFrame,
    neg_x: np.ndarray,
    neg_y: np.ndarray,
    neg_codes: pd.DataFrame,
    seed: int,
    builtup_class: int = BUILTUP_LULC_CLASS,
    growth: dict[int, float] | None = None,
) -> SeedRun:
    """Score = 1 if lulc == built-up else 0. No model is fitted."""
    if "lulc" not in pos_codes.columns or "lulc" not in neg_codes.columns:
        raise KeyError("builtup_rule requires an 'lulc' column on both point sets")
    lulc = np.concatenate(
        [
            pos_codes["lulc"].to_numpy(dtype=np.float64),
            neg_codes["lulc"].to_numpy(dtype=np.float64),
        ]
    )
    y = np.concatenate(
        [np.ones(len(pos_xy), dtype=int), np.zeros(len(neg_x), dtype=int)]
    )
    scores = builtup_rule_scores(lulc, builtup_class=builtup_class)
    auc = (
        float("nan")
        if y.size == 0 or len(np.unique(y)) < 2
        else float(roc_auc_score(y, scores))
    )
    return SeedRun(
        seed=int(seed),
        auc=auc,
        y_true=y,
        y_prob=scores,
        n_pos=int(len(pos_xy)),
        n_neg=int(len(neg_x)),
        neg_north_extent_m=northward_extent_m(pos_xy[:, 1], np.asarray(neg_y)),
        pos_y_max=float(np.max(pos_xy[:, 1])) if len(pos_xy) else float("nan"),
        neg_y_max=float(np.max(neg_y)) if len(neg_y) else float("nan"),
        lulc=lulc,
        growth=dict(growth or {}),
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


def load_raw_pixel_pool(
    feature_specs: Sequence[FeatureSpec],
    cfg: CleanBenchmarkConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Full stride pool plus optional slope values (aligned)."""
    _, build_pool = _extract_helpers()
    spec = _pool_spec(feature_specs)
    pool_x, pool_y = build_pool(spec.raster_path, stride=cfg.pool_stride)
    slope_values = None
    if cfg.min_slope_deg is not None:
        slope_path = cfg.slope_raster or (_repo_root() / "final_maps" / "Slope_FINAL.tif")
        slope_values = sample_raster_vectorized(slope_path, pool_x, pool_y)
    return pool_x, pool_y, slope_values


def candidates_with_codes_at_buffer(
    pool_x: np.ndarray,
    pool_y: np.ndarray,
    pos_xy: np.ndarray,
    feature_specs: Sequence[FeatureSpec],
    cfg: CleanBenchmarkConfig,
    buffer_m: float,
    slope_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    cx, cy = filter_region_candidates(
        pool_x,
        pool_y,
        pos_xy,
        region_buffer_m=float(buffer_m),
        min_sample_buffer_m=cfg.min_sample_buffer_m,
        min_slope_deg=cfg.min_slope_deg,
        slope_values=slope_values,
    )
    cc = sample_class_codes(cx, cy, feature_specs)
    ok = _finite_codes_mask(cc)
    return cx[ok], cy[ok], cc.loc[ok].reset_index(drop=True)


def experiment_result_from_payload(d: dict[str, Any]) -> ExperimentResult:
    """Rehydrate a previously written experiment (seed scores only)."""
    seed_aucs = list(d.get("seed_aucs") or [])
    seed_north = list(d.get("seed_north_extent_m") or [])
    runs: list[SeedRun] = []
    for i, auc in enumerate(seed_aucs):
        north = float(seed_north[i]) if i < len(seed_north) else float("nan")
        seed = int(d["median_seed"]) if len(seed_aucs) == 1 and d.get("median_seed") is not None else i
        runs.append(
            SeedRun(
                seed=seed,
                auc=float(auc),
                y_true=np.asarray([], dtype=int),
                y_prob=np.asarray([], dtype=np.float64),
                n_pos=int(d.get("n_pos") or 0),
                n_neg=0,
                neg_north_extent_m=north,
                pos_y_max=float("nan"),
                neg_y_max=float("nan"),
            )
        )
    drop = tuple(str(x) for x in (d.get("feature_drop") or ()))
    return ExperimentResult(
        name=str(d["name"]),
        encoding=str(d["encoding"]),
        model=str(d["model"]),
        negatives=str(d["negatives"]),
        subset=str(d["subset"]),
        ratio=None if d.get("ratio") is None else float(d["ratio"]),
        n_pos=int(d.get("n_pos") or 0),
        n_seeds=int(d.get("n_seeds") or len(runs)),
        auc_mean=float(d.get("auc_mean", float("nan"))),
        auc_sd=float(d.get("auc_sd", float("nan"))),
        auc_p025=float(d.get("auc_p025", float("nan"))),
        auc_p975=float(d.get("auc_p975", float("nan"))),
        median_seed=d.get("median_seed"),
        median_auc=float(d.get("median_auc", float("nan"))),
        boot_mean=float(d.get("boot_mean", float("nan"))),
        boot_lo=float(d.get("boot_lo", float("nan"))),
        boot_hi=float(d.get("boot_hi", float("nan"))),
        perm_p=float(d.get("perm_p", float("nan"))),
        mean_neg_north_extent_m=float(d.get("mean_neg_north_extent_m", float("nan"))),
        notes=str(d.get("notes") or ""),
        seed_runs=runs,
        feature_drop=drop,
        stratified=d.get("stratified"),
        matched_growth=d.get("matched_growth"),
    )


def load_previous_results(path: Path) -> list[ExperimentResult]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [experiment_result_from_payload(d) for d in payload.get("experiments") or []]


def write_matched_point_csv(
    path: Path,
    pos_xy: np.ndarray,
    pos_lulc: np.ndarray,
    draw: MatchedDraw,
) -> Path:
    """Write ``x,y,target,lulc`` (EPSG:32646), same coordinate convention as the training CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = np.concatenate([pos_xy[:, 0], draw.x])
    ys = np.concatenate([pos_xy[:, 1], draw.y])
    target = np.concatenate(
        [np.ones(len(pos_xy), dtype=int), np.zeros(len(draw.x), dtype=int)]
    )
    lulc = np.concatenate(
        [np.asarray(pos_lulc, dtype=np.float64), draw.codes["lulc"].to_numpy(dtype=np.float64)]
    )
    df = pd.DataFrame({"x": xs, "y": ys, "target": target, "lulc": np.rint(lulc).astype(int)})
    df.to_csv(path, index=False)
    return path


def write_benchmark_points_readme(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# Aizawl benchmark point sets (physical-susceptibility track)

These CSVs are the **LULC-matched** negative design for VLM comparison. NASA GLC
positives are news-reported events (15/22 sit on LULC class 3, Build-up, 1.6% of
the study area). Unmatched hull+5 km negatives almost never land on built-up, so
a one-feature rule `lulc == 3` reaches AUC ≈ 0.83 and beats clean RF. That is
**reporting bias**, not physical susceptibility.

GSI Bhukosh mapped polygons are **not available**. Labels stay the 22 GLC points.

## Design

- **Positives:** the 22 GLC landslides (same coordinates as
  `data/landslide_training_data.csv`, `target=1`).
- **Negatives:** sampled in the convex hull of the positives + 5 km, at least
  500 m from every positive. Per LULC class `c`, the negative count is
  `quota_c = k × n_pos_c` (exact). If class `c` is short inside the 5 km region,
  only that class may grow to 10 km, then 20 km.
- **Ratio 1 (these files):** 22 positives + 22 matched negatives — the VLM-sized
  set. Ratio 5 is for ML stability and is not exported here.
- **Seeds 0, 1, 2.** Each seed is an independent matched draw.
- **CRS:** EPSG:32646. Columns `x,y` use the same metre convention as
  `data/landslide_training_data.csv`.
- **LULC class codes** (from `data/fr_class_table_17factor.csv`, factor `lulc`):
  1 Water, 3 Build-up, 4 Barren, 5 Agriculture, 6 Forest.

By construction the built-up rule scores about 0.5 on these files. Use them for
the **physical-susceptibility** VLM track. The unmatched region-restricted
negatives remain the **reported-event** control track.

Aizawl is the test set only. Do not fine-tune a VLM on these points.
""",
        encoding="utf-8",
    )
    return path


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


def _experiment_name(
    encoding: str,
    negatives: str,
    model: str,
    subset: str,
    feature_drop: Sequence[str] = (),
) -> str:
    base = f"{encoding}|{negatives}|{model}|{subset}"
    tag = feature_drop_tag(feature_drop)
    return f"{base}|{tag}" if tag else base


def run_experiments(
    cfg: CleanBenchmarkConfig,
    *,
    fast: bool = False,
) -> tuple[list[ExperimentResult], dict[str, Any]]:
    t0 = time.perf_counter()
    deadline = (t0 + float(cfg.time_budget_s)) if cfg.time_budget_s else None
    timed_out = False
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
    designs = set(cfg.negative_designs)
    drops = [tuple(d) for d in cfg.feature_drops]
    if not drops:
        drops = [()]

    results: list[ExperimentResult] = []
    reused_keys: set[tuple[Any, ...]] = set()
    if cfg.reuse_json is not None and Path(cfg.reuse_json).is_file():
        results = load_previous_results(cfg.reuse_json)
        reused_keys = {experiment_key_of(r) for r in results}
        logger.info("Reused %d experiments from %s", len(results), cfg.reuse_json)

    def _over_budget() -> bool:
        nonlocal timed_out
        if deadline is not None and time.perf_counter() >= deadline:
            timed_out = True
            logger.warning("Time budget reached (%.0f s); stopping new rows", cfg.time_budget_s)
            return True
        return timed_out

    def _want(key: tuple[Any, ...]) -> bool:
        if key in FORCE_RERUN_KEYS:
            return True
        if key in reused_keys:
            return False
        return True

    def _add(exp: ExperimentResult) -> None:
        key = experiment_key_of(exp)
        results[:] = [r for r in results if experiment_key_of(r) != key]
        results.append(exp)
        reused_keys.add(key)

    def _checkpoint(meta_now: dict[str, Any]) -> None:
        try:
            md, payload = build_report(results, meta_now, fast=fast)
            write_report(md, payload, cfg.output_dir)
        except Exception:
            logger.exception("Checkpoint write failed")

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

    meta_pools: dict[str, Any] = {}
    exported: list[str] = []
    raw_pool: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None

    def _raw_pool() -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        nonlocal raw_pool
        if raw_pool is None:
            raw_pool = load_raw_pixel_pool(feature_specs, cfg)
        return raw_pool

    def _meta(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "runtime_s": time.perf_counter() - t0,
            "alpha": cfg.alpha,
            "buffer_radius": cfg.buffer_radius,
            "region_buffer_m": cfg.region_buffer_m,
            "min_sample_buffer_m": cfg.min_sample_buffer_m,
            "seeds": cfg.seeds,
            "n_estimators": cfg.n_estimators,
            "n_jobs": cfg.n_jobs,
            "pools": meta_pools,
            "n_experiments": len(results),
            "negative_designs": list(cfg.negative_designs),
            "feature_drops": [list(d) for d in cfg.feature_drops],
            "timed_out": timed_out,
            "exported_vlm_points": exported,
        }
        if extra:
            payload.update(extra)
        return payload

    for subset_name, max_m, subset_note in subsets:
        if _over_budget():
            break
        mask = accuracy_subset_mask(positives["location_accuracy_m"].to_numpy(), max_m)
        pos = positives.loc[mask].reset_index(drop=True)
        pos_xy = pos[["x", "y"]].to_numpy(dtype=np.float64)
        pos_codes = pos_all_codes.loc[mask].reset_index(drop=True)
        n_pos = len(pos)
        logger.info("Subset %s: %d positives", subset_name, n_pos)

        cand_x, cand_y = build_region_pool(feature_specs, pos_xy, cfg)
        logger.info("  region candidates: %d", len(cand_x))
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

        region_pools: dict[float, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {
            float(cfg.region_buffer_m): (cand_x, cand_y, cand_codes),
        }

        def pool_at(buffer_m: float) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
            key = float(buffer_m)
            if key not in region_pools:
                px, py, slope = _raw_pool()
                region_pools[key] = candidates_with_codes_at_buffer(
                    px, py, pos_xy, feature_specs, cfg, key, slope_values=slope
                )
                logger.info(
                    "  candidates at %.0f m: %d",
                    key,
                    len(region_pools[key][0]),
                )
            return region_pools[key]

        if (
            subset_name == "all_22"
            and cfg.export_vlm_points
            and "matched" in designs
            and cfg.vlm_export_dir is not None
        ):
            export_dir = Path(cfg.vlm_export_dir)
            write_benchmark_points_readme(export_dir / "README.md")
            for seed in cfg.vlm_export_seeds:
                for buf in (cfg.region_buffer_m, *cfg.matched_growth_m):
                    pool_at(buf)
                draw = sample_lulc_matched_negatives(
                    pos_codes["lulc"].to_numpy(dtype=np.float64),
                    int(cfg.vlm_export_ratio),
                    int(seed),
                    region_pools,
                    base_buffer_m=cfg.region_buffer_m,
                    growth_steps_m=cfg.matched_growth_m,
                )
                out = export_dir / f"matched_ratio{int(cfg.vlm_export_ratio)}_seed{int(seed)}.csv"
                write_matched_point_csv(
                    out, pos_xy, pos_codes["lulc"].to_numpy(dtype=np.float64), draw
                )
                exported.append(str(out.relative_to(_repo_root()) if out.is_relative_to(_repo_root()) else out))
                logger.info("  wrote %s (%s)", out.name, draw.notes)

        skip_old_ml = bool(cfg.new_rows_only)

        if subset_name == "all_22" and cfg.include_legacy_negatives and legacy_nx is not None:
            for encoding in encodings:
                for model_name, (model_cls, params) in models.items():
                    key = experiment_key(encoding, model_name, "legacy_draw", subset_name, ())
                    if skip_old_ml and key not in FORCE_RERUN_KEYS and key in reused_keys:
                        continue
                    if not _want(key) or _over_budget():
                        continue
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
                    _add(
                        summarize_experiment(
                            name=_experiment_name(encoding, "legacy", model_name, subset_name),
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
            if cfg.include_builtup_rule and not _over_budget():
                key = experiment_key("builtup_rule", "rule", "legacy_draw", subset_name, ())
                if _want(key):
                    logger.info("  legacy / builtup_rule")
                    run = run_builtup_rule_seed(
                        pos_xy,
                        pos_codes,
                        legacy_nx,
                        legacy_ny,
                        legacy_codes,
                        seed=42,
                        builtup_class=cfg.builtup_class,
                    )
                    _add(
                        summarize_experiment(
                            name=_experiment_name("builtup_rule", "legacy", "rule", subset_name),
                            encoding="builtup_rule",
                            model="rule",
                            negatives="legacy_draw",
                            subset=subset_name,
                            ratio=1.0,
                            runs=[run],
                            n_boot=cfg.n_boot,
                            n_perm=cfg.n_perm,
                            notes="Shortcut: score=1 if lulc==3 else 0 (no fit)",
                        )
                    )

        if "region" in designs:
            for ratio in cfg.neg_per_pos:
                if _over_budget():
                    break
                n_neg = int(ratio) * n_pos
                for drop in drops:
                    if drop and subset_name != "all_22":
                        continue
                    kept_specs = specs_without(feature_specs, drop)
                    for encoding in encodings:
                        for model_name, (model_cls, params) in models.items():
                            key = experiment_key(
                                encoding, model_name, f"region_r{ratio}", subset_name, drop
                            )
                            is_old = not drop
                            if skip_old_ml and is_old and key not in FORCE_RERUN_KEYS and key in reused_keys:
                                continue
                            if not _want(key) or _over_budget():
                                continue
                            logger.info(
                                "  region r=%s / %s / %s / drop=%s / %d seeds",
                                ratio,
                                encoding,
                                model_name,
                                drop or "none",
                                len(seeds),
                            )
                            runs = []
                            for seed in seeds:
                                nx, ny, nc = sample_region_negatives_with_codes(
                                    cand_x,
                                    cand_y,
                                    n_neg,
                                    seed,
                                    feature_specs,
                                    cached_codes=cand_codes,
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
                                        feature_specs=kept_specs,
                                        buffer_radius=cfg.buffer_radius,
                                        alpha=cfg.alpha,
                                        seed=seed,
                                    )
                                )
                            _add(
                                summarize_experiment(
                                    name=_experiment_name(
                                        encoding, f"region_r{ratio}", model_name, subset_name, drop
                                    ),
                                    encoding=encoding,
                                    model=model_name,
                                    negatives=f"region_r{ratio}",
                                    subset=subset_name,
                                    ratio=float(ratio),
                                    runs=runs,
                                    n_boot=cfg.n_boot,
                                    n_perm=cfg.n_perm,
                                    notes=subset_note,
                                    feature_drop=drop,
                                )
                            )
                            _checkpoint(_meta())
                if cfg.include_builtup_rule and subset_name == "all_22" and not _over_budget():
                    key = experiment_key("builtup_rule", "rule", f"region_r{ratio}", subset_name, ())
                    if _want(key):
                        logger.info("  region r=%s / builtup_rule / %d seeds", ratio, len(seeds))
                        runs = []
                        for seed in seeds:
                            nx, ny, nc = sample_region_negatives_with_codes(
                                cand_x, cand_y, n_neg, seed, feature_specs, cached_codes=cand_codes
                            )
                            runs.append(
                                run_builtup_rule_seed(
                                    pos_xy,
                                    pos_codes,
                                    nx,
                                    ny,
                                    nc,
                                    seed=seed,
                                    builtup_class=cfg.builtup_class,
                                )
                            )
                        _add(
                            summarize_experiment(
                                name=_experiment_name(
                                    "builtup_rule", f"region_r{ratio}", "rule", subset_name
                                ),
                                encoding="builtup_rule",
                                model="rule",
                                negatives=f"region_r{ratio}",
                                subset=subset_name,
                                ratio=float(ratio),
                                runs=runs,
                                n_boot=cfg.n_boot,
                                n_perm=cfg.n_perm,
                                notes="Shortcut: score=1 if lulc==3 else 0 (no fit)",
                            )
                        )
                        _checkpoint(_meta())

        if "matched" in designs and subset_name == "all_22":
            for buf in cfg.matched_growth_m:
                if _over_budget():
                    break
                pool_at(buf)
            for ratio in cfg.neg_per_pos:
                if _over_budget():
                    break
                for drop in drops:
                    kept_specs = specs_without(feature_specs, drop)
                    for encoding in encodings:
                        for model_name, (model_cls, params) in models.items():
                            key = experiment_key(
                                encoding, model_name, f"matched_r{ratio}", subset_name, drop
                            )
                            if not _want(key) or _over_budget():
                                continue
                            logger.info(
                                "  matched r=%s / %s / %s / drop=%s / %d seeds",
                                ratio,
                                encoding,
                                model_name,
                                drop or "none",
                                len(seeds),
                            )
                            runs = []
                            for seed in seeds:
                                draw = sample_lulc_matched_negatives(
                                    pos_codes["lulc"].to_numpy(dtype=np.float64),
                                    int(ratio),
                                    seed,
                                    region_pools,
                                    base_buffer_m=cfg.region_buffer_m,
                                    growth_steps_m=cfg.matched_growth_m,
                                )
                                run = run_seed_bundle(
                                    encoding=encoding,
                                    model_name=model_name,
                                    model_cls=model_cls,
                                    model_params=params,
                                    pos_xy=pos_xy,
                                    pos_codes=pos_codes,
                                    neg_x=draw.x,
                                    neg_y=draw.y,
                                    neg_codes=draw.codes,
                                    fr_table=fr_table,
                                    feature_specs=kept_specs,
                                    buffer_radius=cfg.buffer_radius,
                                    alpha=cfg.alpha,
                                    seed=seed,
                                )
                                run.growth = draw.growth
                                runs.append(run)
                            _add(
                                summarize_experiment(
                                    name=_experiment_name(
                                        encoding, f"matched_r{ratio}", model_name, subset_name, drop
                                    ),
                                    encoding=encoding,
                                    model=model_name,
                                    negatives=f"matched_r{ratio}",
                                    subset=subset_name,
                                    ratio=float(ratio),
                                    runs=runs,
                                    n_boot=cfg.n_boot,
                                    n_perm=cfg.n_perm,
                                    notes="LULC-matched negatives (physical-susceptibility track)",
                                    feature_drop=drop,
                                )
                            )
                            _checkpoint(_meta())
                if cfg.include_builtup_rule and not _over_budget():
                    key = experiment_key("builtup_rule", "rule", f"matched_r{ratio}", subset_name, ())
                    if _want(key):
                        logger.info("  matched r=%s / builtup_rule / %d seeds", ratio, len(seeds))
                        runs = []
                        for seed in seeds:
                            draw = sample_lulc_matched_negatives(
                                pos_codes["lulc"].to_numpy(dtype=np.float64),
                                int(ratio),
                                seed,
                                region_pools,
                                base_buffer_m=cfg.region_buffer_m,
                                growth_steps_m=cfg.matched_growth_m,
                            )
                            run = run_builtup_rule_seed(
                                pos_xy,
                                pos_codes,
                                draw.x,
                                draw.y,
                                draw.codes,
                                seed=seed,
                                builtup_class=cfg.builtup_class,
                                growth=draw.growth,
                            )
                            runs.append(run)
                        _add(
                            summarize_experiment(
                                name=_experiment_name(
                                    "builtup_rule", f"matched_r{ratio}", "rule", subset_name
                                ),
                                encoding="builtup_rule",
                                model="rule",
                                negatives=f"matched_r{ratio}",
                                subset=subset_name,
                                ratio=float(ratio),
                                runs=runs,
                                n_boot=cfg.n_boot,
                                n_perm=cfg.n_perm,
                                notes=(
                                    "Shortcut on matched negatives; by construction AUC ≈ 0.5"
                                ),
                            )
                        )
                        _checkpoint(_meta())

        if subset_name == "all_22" and cfg.include_neighbourhood and not skip_old_ml:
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
                    continue
                n_neg = int(ratio) * n_pos
                for encoding in encodings:
                    if encoding != "foldwise_fr":
                        continue
                    for model_name, (model_cls, params) in models.items():
                        key = experiment_key(
                            f"neighbourhood_{encoding}",
                            model_name,
                            f"region_r{ratio}",
                            subset_name,
                            (),
                        )
                        if not _want(key) or _over_budget():
                            continue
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
                        _add(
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
    meta = _meta({"runtime_s": elapsed})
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
    if "feature_drop" not in kwargs:
        kwargs = {**kwargs, "feature_drop": ()}
    for r in results:
        if all(getattr(r, k) == v for k, v in kwargs.items()):
            return r
    return None


def _fmt_stratum(rec: dict[str, Any] | None) -> str:
    if not rec:
        return "—"
    extra = ""
    undef = int(rec.get("undefined_seeds") or 0)
    if undef:
        extra = f"; {undef} seed(s) undefined"
    if rec.get("undefined") or rec.get("auc_mean") is None:
        return f"undefined (n_pos={rec.get('n_pos', 0)}, n_neg={rec.get('n_neg', 0)}{extra})"
    return (
        f"{_fmt_pm(float(rec['auc_mean']), float(rec['auc_sd'] or 0.0))} "
        f"(n_pos={rec['n_pos']}, n_neg={rec['n_neg']}{extra})"
    )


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
    matched_rf = _result_row(
        results, encoding="foldwise_fr", model="rf", negatives="matched_r5", subset="all_22"
    )
    matched_lr = _result_row(
        results, encoding="foldwise_fr", model="lr", negatives="matched_r5", subset="all_22"
    )
    matched_rf_r1 = _result_row(
        results, encoding="foldwise_fr", model="rf", negatives="matched_r1", subset="all_22"
    )
    matched_lr_r1 = _result_row(
        results, encoding="foldwise_fr", model="lr", negatives="matched_r1", subset="all_22"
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
        "- Built-up rule: score = 1 if `lulc == 3` else 0 (no fitting). LULC codes: 1 Water,",
        "  3 Build-up, 4 Barren, 5 Agriculture, 6 Forest.",
        "- Feature drops: RF/LR on fold-wise FR and codes-only after removing `lulc`, and after",
        "  removing `lulc` + `ndvi` (NDVI is a land-cover proxy).",
        "- LULC-matched negatives: same hull+5 km region and ≥500 m rule; per-class quota",
        "  `k × n_pos_c`. A short class may grow to 10 km then 20 km (that class only).",
        "- Stratified AUC: within built-up points and within non-built-up points on the",
        "  recommended unmatched row. A one-class stratum is undefined.",
        "",
        (
            f"Runtime: **{meta.get('runtime_s', float('nan')):.1f} s**"
            + (" (`--fast` smoke config: fewer trees and seeds)." if fast else ".")
            + (
                f" Config: {meta.get('seeds', 30)} seeds, "
                f"n_estimators={meta.get('n_estimators')}, n_jobs={meta.get('n_jobs', -1)}."
            )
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
        "## Reported-event track (unmatched region negatives)",
        "",
        "**Headline for VLM comparison is the physical-susceptibility track below** (LULC-matched",
        "negatives). The unmatched rows stay as the **reported-event** control: NASA GLC positives",
        "are news-reported, so they sit in towns. GSI Bhukosh is not available.",
        "",
    ]
    if rec is not None and rec_lr is not None:
        lines += [
            "Unmatched reference (fold-wise FR, region ratio 5, all 22,",
            f"mean over {rec.n_seeds} seeds): RF {_fmt_pm(rec.auc_mean, rec.auc_sd)}",
            f"(2.5/97.5 {_fmt_ci(rec.auc_p025, rec.auc_p975)}; median-seed bootstrap {_fmt_ci(rec.boot_lo, rec.boot_hi)},",
            f"permutation p={_fmt(rec.perm_p)}), LR {_fmt_pm(rec_lr.auc_mean, rec_lr.auc_sd)}.",
            "This removes the train-set FR leak and averages the single-draw lottery. The locked",
            "RF **0.8337** / LR **0.7707** remain the historical Phase 0 figures.",
            "",
        ]
        if fast:
            lines += [
                "This file is from `--fast` (3 seeds, 20 trees). Re-run without `--fast` for the",
                "10-seed / 100-tree medium numbers used as the committed comparison.",
                "",
            ]
    else:
        lines += [
            "The unmatched reference row (fold-wise FR × region ratio 5 × all 22) was not produced.",
            "",
        ]

    lines += [
        "The ≤1 km subset (6 points) is a **sensitivity check only** — an AUC on n=6 is not a",
        "stable ranking statistic. The neighbourhood / modal-class row is an ablation, not the headline.",
        "",
        "## Reporting-bias checks",
        "",
        "15/22 GLC positives have LULC class 3 (Build-up; 1.6% of the study area). 0/22 legacy",
        "negatives are built-up; about 2.6% of hull+5 km negatives are. A one-feature rule",
        "`lulc == 3` therefore ranks the unmatched designs about as well as (or better than) RF.",
        "",
        "| Check | Negatives | AUC | Bootstrap CI (median seed) | Notes |",
        "|---|---|---|---|---|",
    ]

    def _rule_row(negatives: str, label: str) -> None:
        row = _result_row(
            results, encoding="builtup_rule", model="rule", negatives=negatives, subset="all_22"
        )
        if row is None:
            return
        lines.append(
            f"| builtup_rule | {label} | {_fmt_pm(row.auc_mean, row.auc_sd)} | "
            f"{_fmt_ci(row.boot_lo, row.boot_hi)} | {row.notes} |"
        )

    _rule_row("legacy_draw", "legacy draw")
    _rule_row("region_r1", "region ratio 1")
    _rule_row("region_r5", "region ratio 5")
    _rule_row("matched_r1", "matched ratio 1")
    _rule_row("matched_r5", "matched ratio 5")

    lines += [
        "",
        "| Encoding | Drop | Negatives | RF AUC | LR AUC |",
        "|---|---|---|---|---|",
    ]
    drop_display = [
        ("foldwise_fr", "region_r5", ("lulc",), "fold-wise FR", "no LULC"),
        ("codes", "region_r5", ("lulc",), "codes-only", "no LULC"),
        ("foldwise_fr", "region_r5", ("lulc", "ndvi"), "fold-wise FR", "no LULC+NDVI"),
        ("codes", "region_r5", ("lulc", "ndvi"), "codes-only", "no LULC+NDVI"),
        ("foldwise_fr", "region_r1", ("lulc",), "fold-wise FR", "no LULC"),
        ("codes", "region_r1", ("lulc",), "codes-only", "no LULC"),
        ("foldwise_fr", "region_r1", ("lulc", "ndvi"), "fold-wise FR", "no LULC+NDVI"),
        ("codes", "region_r1", ("lulc", "ndvi"), "codes-only", "no LULC+NDVI"),
    ]
    for encoding, negatives, drop, enc_label, drop_label in drop_display:
        rf = _result_row(
            results, encoding=encoding, model="rf", negatives=negatives, subset="all_22", feature_drop=drop
        )
        lr = _result_row(
            results, encoding=encoding, model="lr", negatives=negatives, subset="all_22", feature_drop=drop
        )
        if rf is None and lr is None:
            continue
        lines.append(
            f"| {enc_label} | {drop_label} | {negatives} | "
            f"{_fmt_pm(rf.auc_mean, rf.auc_sd) if rf else '—'} | "
            f"{_fmt_pm(lr.auc_mean, lr.auc_sd) if lr else '—'} |"
        )

    lines += ["", "### Stratified AUC (recommended unmatched row)", ""]
    if rec is not None and rec.stratified and rec.stratified.get("strata"):
        strata = rec.stratified["strata"]
        lines += [
            "Fold-wise FR × RF × region ratio 5 × all 22, split by whether the **test point**",
            f"is built-up (median seed {rec.stratified.get('median_seed', rec.median_seed)}):",
            "",
            f"- Built-up: {_fmt_stratum(strata.get('builtup'))}",
            f"- Non-built-up: {_fmt_stratum(strata.get('non_builtup'))}",
            "",
        ]
        if rec_lr is not None and rec_lr.stratified and rec_lr.stratified.get("strata"):
            lr_s = rec_lr.stratified["strata"]
            lines += [
                "Same design, LR:",
                "",
                f"- Built-up: {_fmt_stratum(lr_s.get('builtup'))}",
                f"- Non-built-up: {_fmt_stratum(lr_s.get('non_builtup'))}",
                "",
            ]
    else:
        lines += [
            "Stratified AUCs were not computed (the recommended row has no per-point scores).",
            "",
        ]

    lines += [
        "## Physical-susceptibility track (matched negatives)",
        "",
        "**Headline recommendation for VLM comparison:** LULC-matched negatives, **ratio 1**",
        "(22 pos + 22 neg) for the VLM-sized set in `data/benchmark_points/`, plus **ratio 5**",
        "for ML stability. Keep the unmatched rows above as the reported-event track.",
        "",
        "| Encoding | Drop | Ratio | RF AUC | LR AUC | Notes |",
        "|---|---|---|---|---|---|",
    ]
    matched_display = [
        ("foldwise_fr", "matched_r1", (), "fold-wise FR", "none"),
        ("codes", "matched_r1", (), "codes-only", "none"),
        ("foldwise_fr", "matched_r1", ("lulc",), "fold-wise FR", "no LULC"),
        ("codes", "matched_r1", ("lulc",), "codes-only", "no LULC"),
        ("foldwise_fr", "matched_r1", ("lulc", "ndvi"), "fold-wise FR", "no LULC+NDVI"),
        ("codes", "matched_r1", ("lulc", "ndvi"), "codes-only", "no LULC+NDVI"),
        ("foldwise_fr", "matched_r5", (), "fold-wise FR", "none"),
        ("codes", "matched_r5", (), "codes-only", "none"),
        ("foldwise_fr", "matched_r5", ("lulc",), "fold-wise FR", "no LULC"),
        ("codes", "matched_r5", ("lulc",), "codes-only", "no LULC"),
        ("foldwise_fr", "matched_r5", ("lulc", "ndvi"), "fold-wise FR", "no LULC+NDVI"),
        ("codes", "matched_r5", ("lulc", "ndvi"), "codes-only", "no LULC+NDVI"),
    ]
    for encoding, negatives, drop, enc_label, drop_label in matched_display:
        rf = _result_row(
            results, encoding=encoding, model="rf", negatives=negatives, subset="all_22", feature_drop=drop
        )
        lr = _result_row(
            results, encoding=encoding, model="lr", negatives=negatives, subset="all_22", feature_drop=drop
        )
        if rf is None and lr is None:
            continue
        use = rf or lr
        ratio = negatives.split("_r")[-1]
        mark = "**" if encoding == "foldwise_fr" and negatives == "matched_r5" and not drop else ""
        lines.append(
            f"| {enc_label} | {drop_label} | {ratio} | "
            f"{mark}{_fmt_pm(rf.auc_mean, rf.auc_sd) if rf else '—'}{mark} | "
            f"{_fmt_pm(lr.auc_mean, lr.auc_sd) if lr else '—'} | "
            f"{use.notes if use else ''} |"
        )

    lines += ["", "The built-up rule on matched negatives should sit near 0.5 (same LULC mix in both classes)."]
    built_m5 = _result_row(
        results, encoding="builtup_rule", model="rule", negatives="matched_r5", subset="all_22"
    )
    built_m1 = _result_row(
        results, encoding="builtup_rule", model="rule", negatives="matched_r1", subset="all_22"
    )
    if built_m1 is not None:
        lines.append(f"Observed builtup_rule matched ratio 1: {_fmt_pm(built_m1.auc_mean, built_m1.auc_sd)}.")
    if built_m5 is not None:
        lines.append(f"Observed builtup_rule matched ratio 5: {_fmt_pm(built_m5.auc_mean, built_m5.auc_sd)}.")
    lines.append("")

    if matched_rf is not None and matched_lr is not None:
        lines += [
            f"Matched ratio 5, fold-wise FR (ML-stable): RF {_fmt_pm(matched_rf.auc_mean, matched_rf.auc_sd)},",
            f"LR {_fmt_pm(matched_lr.auc_mean, matched_lr.auc_sd)}.",
        ]
    if matched_rf_r1 is not None and matched_lr_r1 is not None:
        lines += [
            f"Matched ratio 1, fold-wise FR (VLM-sized): RF {_fmt_pm(matched_rf_r1.auc_mean, matched_rf_r1.auc_sd)},",
            f"LR {_fmt_pm(matched_lr_r1.auc_mean, matched_lr_r1.auc_sd)}.",
        ]
    lines.append("")

    if meta.get("timed_out"):
        lines += [
            "This run hit the time budget and stopped early. Rows above that are missing were not computed.",
            "",
        ]

    lines += [
        "## Repro",
        "",
        "```text",
        "python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml",
        "python -m lsi_vlm.clean_benchmark --config configs/clean_benchmark.yaml --fast",
        "```",
        "",
        (
            f"Laplace alpha = {meta.get('alpha', 0)}; RF n_estimators override = {meta.get('n_estimators')}; "
            f"n_jobs = {meta.get('n_jobs', -1)}; seeds = {meta.get('seeds')}."
        ),
        "",
    ]

    def _model_block(row: ExperimentResult | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "auc_mean": row.auc_mean,
            "auc_sd": row.auc_sd,
            "auc_p025": row.auc_p025,
            "auc_p975": row.auc_p975,
            "boot_lo": row.boot_lo,
            "boot_hi": row.boot_hi,
            "perm_p": row.perm_p,
            "median_seed": row.median_seed,
            "median_auc": row.median_auc,
            "n_seeds": row.n_seeds,
            "stratified": row.stratified,
        }

    payload = {
        "locked": {"rf": LOCKED_RF_AUC, "lr": LOCKED_LR_AUC},
        "headline_track": "physical_susceptibility_matched",
        "recommended": {
            "encoding": "foldwise_fr",
            "negatives": "region_r5",
            "subset": "all_22",
            "track": "reported_event",
            "rf": _model_block(rec),
            "lr": _model_block(rec_lr),
        },
        "physical_track": {
            "encoding": "foldwise_fr",
            "negatives": "matched_r5",
            "vlm_set": "matched_r1",
            "subset": "all_22",
            "rf": _model_block(matched_rf),
            "lr": _model_block(matched_lr),
            "rf_ratio1": _model_block(matched_rf_r1),
            "lr_ratio1": _model_block(matched_lr_r1),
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
                "feature_drop": list(r.feature_drop),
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
                "stratified": r.stratified,
                "matched_growth": r.matched_growth,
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
    p.add_argument("--seeds", type=int, default=None, help="Override seed count.")
    p.add_argument("--n-estimators", type=int, default=None, dest="n_estimators")
    p.add_argument("--n-jobs", type=int, default=None, dest="n_jobs")
    p.add_argument("--output-dir", default=None, dest="output_dir")
    p.add_argument(
        "--reuse-json",
        default=None,
        help="Skip experiments already present in this clean_benchmark.json",
    )
    p.add_argument(
        "--new-rows-only",
        action="store_true",
        help="Skip neighbourhood / accuracy-subset / already-reused unmatched ML rows.",
    )
    p.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="Stop starting new experiments after this many minutes.",
    )
    p.add_argument(
        "--skip-export",
        action="store_true",
        help="Do not write data/benchmark_points CSVs.",
    )
    return p.parse_args(argv)


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on Windows consoles when printing the report."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    cfg = load_clean_config(Path(args.config), fast=args.fast)
    if args.seeds is not None:
        cfg.seeds = int(args.seeds)
    if args.n_estimators is not None:
        cfg.n_estimators = int(args.n_estimators)
    if args.n_jobs is not None:
        cfg.n_jobs = int(args.n_jobs)
    if args.output_dir:
        p = Path(args.output_dir)
        cfg.output_dir = p if p.is_absolute() else (_repo_root() / p).resolve()
    if args.reuse_json:
        rp = Path(args.reuse_json)
        cfg.reuse_json = rp if rp.is_absolute() else (_repo_root() / rp).resolve()
    if args.new_rows_only:
        cfg.new_rows_only = True
        cfg.include_neighbourhood = False
        cfg.include_accuracy_subsets = False
    if args.time_budget_min is not None:
        cfg.time_budget_s = float(args.time_budget_min) * 60.0
    if args.skip_export:
        cfg.export_vlm_points = False
    logger.info(
        "Clean benchmark cfg: seeds=%d n_estimators=%s n_jobs=%s fast=%s out=%s",
        cfg.seeds,
        cfg.n_estimators,
        cfg.n_jobs,
        args.fast,
        cfg.output_dir,
    )
    results, meta = run_experiments(cfg, fast=args.fast)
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
