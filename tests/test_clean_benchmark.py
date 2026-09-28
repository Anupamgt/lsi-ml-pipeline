"""Offline tests for the clean FR/ML benchmark (tiny synthetic rasters)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from sklearn.linear_model import LogisticRegression

from lsi_pipeline.feature_registry import FEATURE_SPECS, FeatureSpec, FR_RESULTS_PATH
from lsi_vlm.clean_benchmark import (
    assign_neighbour_radii,
    buffered_hull,
    builtup_rule_auc,
    builtup_rule_scores,
    compute_fold_fr,
    feature_frame,
    filter_region_candidates,
    foldwise_fr_loocv,
    fr_maps_from_table,
    load_fr_table,
    load_positives,
    load_split_fids,
    lulc_quotas,
    map_codes_to_fr,
    modal_class_at,
    northward_extent_m,
    parse_location_accuracy_m,
    sample_class_codes,
    sample_lulc_matched_negatives,
    sample_negatives,
    sample_raster_vectorized,
    specs_without,
    stratified_auc,
)
from lsi_vlm.stats import bootstrap_auc_ci, permutation_auc_pvalue

REPO = Path(__file__).resolve().parents[1]
TRAINING_CSV = REPO / "data" / "landslide_training_data.csv"
FR_TABLE = REPO / "data" / "fr_class_table_17factor.csv"
POINTS = REPO / "final_maps" / "Aizawl_Points_UTM.gpkg"


def _write_raster(path: Path, array: np.ndarray, *, x0: float = 0.0, y0: float = 100.0, res: float = 10.0, nodata: float = 0) -> None:
    h, w = array.shape
    transform = from_origin(x0, y0, res, res)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype=array.dtype,
        crs="EPSG:32646",
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array, 1)


# ─── Stats ───────────────────────────────────────────────────────────────────


def test_bootstrap_auc_ci_and_permutation_pvalue():
    rng = np.random.default_rng(0)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    good = np.array([0.1, 0.2, 0.15, 0.3, 0.8, 0.7, 0.9, 0.85])
    mean, lo, hi = bootstrap_auc_ci(y, good, n_boot=200, seed=1)
    assert 0.7 < mean <= 1.0
    assert lo <= mean <= hi
    p_good = permutation_auc_pvalue(y, good, n_perm=200, seed=1)
    noise = rng.random(len(y))
    p_noise = permutation_auc_pvalue(y, noise, n_perm=200, seed=1)
    assert p_good < 0.05
    assert p_noise > p_good


# ─── Step 1: class-code sampling ─────────────────────────────────────────────


def test_sample_class_codes_synthetic(tmp_path: Path):
    a = np.array([[1, 1, 2], [1, 2, 2], [3, 3, 3]], dtype=np.int32)
    b = np.array([[5, 5, 5], [4, 4, 4], [4, 5, 5]], dtype=np.int32)
    pa = tmp_path / "a.tif"
    pb = tmp_path / "b.tif"
    _write_raster(pa, a, x0=0.0, y0=30.0, res=10.0)
    _write_raster(pb, b, x0=0.0, y0=30.0, res=10.0)
    specs = (
        FeatureSpec("a_fr", "a", pa.name, rasters_dir=tmp_path),
        FeatureSpec("b_fr", "b", pb.name, rasters_dir=tmp_path),
    )
    # Pixel centres: col0=5, col1=15, col2=25; row0 y=25, row1 y=15, row2 y=5
    xs = np.array([5.0, 25.0, 5.0])
    ys = np.array([25.0, 25.0, 5.0])
    codes = sample_class_codes(xs, ys, specs)
    assert list(codes.columns) == ["a", "b"]
    np.testing.assert_array_equal(codes["a"].to_numpy(), [1, 2, 3])
    np.testing.assert_array_equal(codes["b"].to_numpy(), [5, 5, 4])


@pytest.mark.skipif(not TRAINING_CSV.is_file() or not FR_TABLE.is_file(), reason="real data missing")
def test_mapping_codes_reproduces_training_csv():
    """Class codes → existing FR table must recover the 44-row training features."""
    missing = [s.raster_path for s in FEATURE_SPECS if not s.raster_path.is_file()]
    if missing:
        pytest.skip(f"class rasters missing: {missing[0]}")
    train = pd.read_csv(TRAINING_CSV)
    codes = sample_class_codes(
        train["x"].to_numpy(),
        train["y"].to_numpy(),
        FEATURE_SPECS,
        use_legacy_sampler=True,
    )
    fr_table = load_fr_table(FR_TABLE)
    mapped = map_codes_to_fr(codes, fr_maps_from_table(fr_table), FEATURE_SPECS)
    for spec in FEATURE_SPECS:
        np.testing.assert_allclose(
            mapped[spec.column].to_numpy(),
            train[spec.column].to_numpy(),
            rtol=0,
            atol=1e-10,
            err_msg=spec.column,
        )
    assert len(mapped) == 44


# ─── Step 2: fold-wise FR ────────────────────────────────────────────────────


def test_compute_fold_fr_zero_and_laplace():
    fr_table = pd.DataFrame(
        {
            "factor": ["slope", "slope"],
            "class": [1, 2],
            "area_pct": [50.0, 50.0],
            "FR": [1.0, 1.0],
        }
    )
    train = pd.DataFrame({"slope": [1, 1, 1, 2]})
    maps = compute_fold_fr(train, fr_table, alpha=0.0)
    assert maps["slope"][1] == pytest.approx((3 / 4) / 0.5)
    assert maps["slope"][2] == pytest.approx((1 / 4) / 0.5)

    held = pd.DataFrame({"slope": [1, 1, 1]})
    maps_hold = compute_fold_fr(held, fr_table, alpha=0.0)
    assert maps_hold["slope"][1] == pytest.approx(1.0 / 0.5)
    assert maps_hold["slope"][2] == 0.0  # legacy n_c = 0 → 0

    maps_a = compute_fold_fr(held, fr_table, alpha=1.0)
    # share_c = (n_c + 1) / (3 + 2)
    assert maps_a["slope"][1] == pytest.approx((3 + 1) / (3 + 2) / 0.5)
    assert maps_a["slope"][2] == pytest.approx((0 + 1) / (3 + 2) / 0.5)


def test_foldwise_fr_excludes_held_out_positive():
    """Held-out positive must not contribute to its own fold FR."""
    fr_table = pd.DataFrame(
        {
            "factor": ["f", "f"],
            "class": [1, 2],
            "area_pct": [50.0, 50.0],
            "FR": [0.0, 0.0],
        }
    )
    spec = FeatureSpec("f_fr", "f", "unused.tif")
    # 4 well-separated points (buffer 1000 m). One class-2 positive, rest class 1.
    codes = pd.DataFrame({"f": [1, 1, 1, 2, 1, 1, 1, 2]})
    coords = np.array(
        [
            [0.0, 0.0],
            [5000.0, 0.0],
            [0.0, 5000.0],
            [5000.0, 5000.0],
            [25000.0, 0.0],
            [30000.0, 0.0],
            [25000.0, 5000.0],
            [30000.0, 5000.0],
        ]
    )
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    # Point 3 (class 2, target 1): train positives are the three class-1 points.
    maps = compute_fold_fr(codes.iloc[[0, 1, 2]], fr_table, factor_columns=["f"])
    assert maps["f"][2] == 0.0
    assert maps["f"][1] == pytest.approx(1.0 / 0.5)

    result = foldwise_fr_loocv(
        codes,
        coords,
        y,
        fr_table,
        LogisticRegression,
        {"max_iter": 200, "solver": "lbfgs"},
        (spec,),
        buffer_radius=1000.0,
        alpha=0.0,
    )
    assert result.n_folds == 8
    assert result.skipped_folds == 0
    assert len(result.y_true) == 8
    assert np.isfinite(result.auc)


@pytest.mark.skipif(
    not FR_TABLE.is_file() or not FR_RESULTS_PATH.is_file() or not POINTS.is_file(),
    reason="real FR table / points missing",
)
def test_train_fids_reproduce_table_fr_for_three_factors():
    missing = [s.raster_path for s in FEATURE_SPECS if not s.raster_path.is_file()]
    if missing:
        pytest.skip(f"class rasters missing: {missing[0]}")
    train_fids = load_split_fids(FR_RESULTS_PATH)
    assert len(train_fids) == 15
    positives = load_positives(POINTS, "EPSG:32646", FR_RESULTS_PATH)
    train_pts = positives.loc[positives["fid"].isin(train_fids)]
    assert len(train_pts) == 15
    codes = sample_class_codes(
        train_pts["x"].to_numpy(),
        train_pts["y"].to_numpy(),
        FEATURE_SPECS,
        use_legacy_sampler=True,
    )
    fr_table = load_fr_table(FR_TABLE)
    computed = compute_fold_fr(codes, fr_table, alpha=0.0)
    matched = 0
    for factor in ("rainfall", "slope", "lulc", "ndvi", "gravity"):
        group = fr_table.loc[fr_table["factor"] == factor]
        ok = True
        for _, row in group.iterrows():
            cls = int(row["class"])
            # area_pct rounding inflates FR on tiny classes (e.g. ndvi); 1e-5 is enough
            if not np.isclose(computed[factor][cls], float(row["FR"]), rtol=1e-5, atol=1e-5):
                ok = False
                break
        if ok:
            matched += 1
    assert matched >= 3


# ─── Step 3: region / negative sampling ──────────────────────────────────────


def test_region_negatives_distance_hull_and_seed(tmp_path: Path):
    # 10×10 class raster; valid classes > 0. Pixel size 10 m, origin (0, 100).
    grid = np.ones((10, 10), dtype=np.int32)
    path = tmp_path / "pool.tif"
    _write_raster(path, grid, x0=0.0, y0=100.0, res=10.0)
    # Pixel centres: x=5,15,...,95; y=95,85,...,5
    xs = np.arange(5.0, 100.0, 10.0)
    ys = np.arange(95.0, 0.0, -10.0)
    xx, yy = np.meshgrid(xs, ys)
    pool_x, pool_y = xx.ravel(), yy.ravel()

    pos_xy = np.array([[25.0, 75.0], [35.0, 75.0], [25.0, 65.0]])
    region_buffer_m = 25.0
    min_buf = 15.0
    cx, cy = filter_region_candidates(
        pool_x,
        pool_y,
        pos_xy,
        region_buffer_m=region_buffer_m,
        min_sample_buffer_m=min_buf,
    )
    assert len(cx) > 0
    cand_xy = np.column_stack([cx, cy])
    dmin = np.linalg.norm(cand_xy[:, None, :] - pos_xy[None, :, :], axis=2).min(axis=1)
    assert np.all(dmin >= min_buf - 1e-6)
    hull = buffered_hull(pos_xy, region_buffer_m)
    from shapely.geometry import Point

    assert all(hull.contains(Point(float(x), float(y))) or hull.touches(Point(float(x), float(y))) for x, y in cand_xy)

    n1x, n1y = sample_negatives(cx, cy, 4, seed=7)
    n2x, n2y = sample_negatives(cx, cy, 4, seed=7)
    n3x, n3y = sample_negatives(cx, cy, 4, seed=8)
    np.testing.assert_array_equal(n1x, n2x)
    np.testing.assert_array_equal(n1y, n2y)
    assert not (np.array_equal(n1x, n3x) and np.array_equal(n1y, n3y))

    extent = northward_extent_m(pos_xy[:, 1], n1y)
    assert extent <= region_buffer_m + 1e-6


def test_min_slope_filter(tmp_path: Path):
    pool_x = np.array([0.0, 10.0, 20.0, 30.0])
    pool_y = np.array([0.0, 0.0, 0.0, 0.0])
    pos_xy = np.array([[1000.0, 1000.0]])  # far so distance filter keeps all
    slope = np.array([2.0, 12.0, 8.0, 20.0])
    cx, cy = filter_region_candidates(
        pool_x,
        pool_y,
        pos_xy,
        region_buffer_m=5000.0,
        min_sample_buffer_m=500.0,
        min_slope_deg=10.0,
        slope_values=slope,
    )
    np.testing.assert_array_equal(cx, [10.0, 30.0])


# ─── Step 4: location accuracy / neighbourhood ───────────────────────────────


def test_parse_location_accuracy():
    assert parse_location_accuracy_m("1km") == 1000.0
    assert parse_location_accuracy_m("5km") == 5000.0
    assert parse_location_accuracy_m("10km") == 10_000.0
    assert parse_location_accuracy_m("25 km") == 25_000.0
    assert parse_location_accuracy_m("500m") == 500.0


def test_neighbourhood_modal_and_radius_matching(tmp_path: Path):
    # Centre pixel class 1; everything else class 2.
    arr = np.full((7, 7), 2, dtype=np.int32)
    arr[3, 3] = 1
    path = tmp_path / "nb.tif"
    _write_raster(path, arr, x0=0.0, y0=70.0, res=10.0)
    # Centre of the 7×7 is x=35, y=35
    point = modal_class_at(path, 35.0, 35.0, radius_m=1.0)
    assert point == 1.0
    modal = modal_class_at(path, 35.0, 35.0, radius_m=20.0)
    assert modal == 2.0

    pos_radii = np.array([1000.0, 5000.0, 1000.0, 5000.0, 10_000.0])
    a = assign_neighbour_radii(pos_radii, 5, seed=3)
    b = assign_neighbour_radii(pos_radii, 5, seed=3)
    c = assign_neighbour_radii(pos_radii, 5, seed=4)
    np.testing.assert_array_equal(np.sort(a), np.sort(pos_radii))
    np.testing.assert_array_equal(a, b)
    # Same multiset even if the shuffle differs
    np.testing.assert_array_equal(np.sort(c), np.sort(pos_radii))
    # Ratio-5 tiling preserves the positive distribution
    tiled = assign_neighbour_radii(pos_radii, 15, seed=0)
    vals, counts = np.unique(tiled, return_counts=True)
    pos_vals, pos_counts = np.unique(pos_radii, return_counts=True)
    for v, n in zip(pos_vals, pos_counts):
        assert counts[vals == v][0] == n * 3


def test_vectorized_sampler_matches_legacy_on_synthetic(tmp_path: Path):
    arr = np.arange(1, 10, dtype=np.int32).reshape(3, 3)
    path = tmp_path / "s.tif"
    _write_raster(path, arr, x0=0.0, y0=30.0, res=10.0, nodata=0)
    xs = np.array([5.0, 15.0, 25.0])
    ys = np.array([25.0, 15.0, 5.0])
    fast = sample_raster_vectorized(path, xs, ys)
    sample_raster, _ = __import__(
        "lsi_vlm.clean_benchmark", fromlist=["_extract_helpers"]
    )._extract_helpers()
    legacy = sample_raster(path, xs, ys)
    np.testing.assert_allclose(fast, legacy)


# ─── W1: reporting-bias helpers ──────────────────────────────────────────────


def test_lulc_quotas_exact_per_class():
    pos = np.array([3, 3, 3, 6, 6, 5])
    assert lulc_quotas(pos, 1) == {3: 3, 5: 1, 6: 2}
    assert lulc_quotas(pos, 5) == {3: 15, 5: 5, 6: 10}


def _toy_pool(lulc_by_xy: dict[tuple[float, float], int], extra_cols: dict[str, int] | None = None) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    xy = np.array(list(lulc_by_xy.keys()), dtype=np.float64)
    codes = {"lulc": [lulc_by_xy[(float(x), float(y))] for x, y in xy]}
    extras = extra_cols or {"slope": 1, "ndvi": 2}
    for col, val in extras.items():
        codes[col] = [val] * len(xy)
    return xy[:, 0], xy[:, 1], pd.DataFrame(codes)


def test_matched_negatives_quota_seed_and_growth():
    # Base region: only 1 built-up candidate, 4 forest. Need 2 built-up at ratio 1 with 2 pos.
    base_pts = {
        (0.0, 0.0): 3,
        (10.0, 0.0): 6,
        (20.0, 0.0): 6,
        (30.0, 0.0): 6,
        (40.0, 0.0): 6,
    }
    grown_pts = {
        **base_pts,
        (100.0, 0.0): 3,
        (110.0, 0.0): 3,
        (120.0, 0.0): 3,
    }
    pools = {
        5000.0: _toy_pool(base_pts),
        10000.0: _toy_pool(grown_pts),
    }
    pos_lulc = np.array([3, 3, 6, 6])  # quota at ratio 1: {3: 2, 6: 2}
    a = sample_lulc_matched_negatives(pos_lulc, 1, seed=0, region_pools=pools)
    b = sample_lulc_matched_negatives(pos_lulc, 1, seed=0, region_pools=pools)
    c = sample_lulc_matched_negatives(pos_lulc, 1, seed=1, region_pools=pools)
    counts = np.unique(np.rint(a.codes["lulc"]).astype(int), return_counts=True)
    assert dict(zip(counts[0].tolist(), counts[1].tolist())) == {3: 2, 6: 2}
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.y, b.y)
    assert not (np.array_equal(a.x, c.x) and np.array_equal(a.y, c.y))
    assert a.growth[3] == 10000.0
    assert a.growth[6] == 5000.0
    assert "class 3" in a.notes


def test_builtup_rule_auc_toy():
    # 15/22 pos built-up, 0/22 neg → high AUC (same pattern as GLC vs legacy).
    pos = np.array([3] * 15 + [6] * 7)
    neg = np.array([6] * 22)
    y = np.concatenate([np.ones(22, dtype=int), np.zeros(22, dtype=int)])
    auc = builtup_rule_auc(np.concatenate([pos, neg]), y)
    assert auc == pytest.approx(0.8409, abs=0.01)
    scores = builtup_rule_scores(np.concatenate([pos, neg]))
    assert set(np.unique(scores).tolist()) <= {0.0, 1.0}

    # Matched: same 15/22 built-up in both classes → AUC 0.5.
    matched_neg = np.array([3] * 15 + [6] * 7)
    auc_m = builtup_rule_auc(np.concatenate([pos, matched_neg]), y)
    assert auc_m == pytest.approx(0.5)


def test_feature_drop_removes_columns_from_x():
    specs = (
        FeatureSpec("slope_fr", "slope", "unused.tif"),
        FeatureSpec("lulc_fr", "lulc", "unused.tif"),
        FeatureSpec("ndvi_fr", "ndvi", "unused.tif"),
    )
    codes = pd.DataFrame({"slope": [1, 2], "lulc": [3, 6], "ndvi": [4, 5]})
    no_lulc = specs_without(specs, ["lulc"])
    x = feature_frame(codes, no_lulc)
    assert list(x.columns) == ["slope", "ndvi"]
    assert "lulc" not in x.columns
    no_both = specs_without(specs, ["lulc", "ndvi"])
    x2 = feature_frame(codes, no_both)
    assert list(x2.columns) == ["slope"]
    with pytest.raises(KeyError):
        specs_without(specs, ["not_a_factor"])


def test_stratified_auc_single_class_undefined():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3])
    lulc = np.array([3, 3, 3, 6, 6, 6])
    rec = stratified_auc(y, p, lulc)
    assert rec["builtup"]["undefined"] is False
    assert rec["non_builtup"]["undefined"] is False
    assert rec["builtup"]["n_pos"] == 2
    assert rec["builtup"]["n_neg"] == 1
    assert rec["non_builtup"]["n_pos"] == 1
    assert rec["non_builtup"]["n_neg"] == 2
    assert rec["builtup"]["auc"] == pytest.approx(1.0)

    # All built-up points are positives → stratum undefined.
    y2 = np.array([1, 1, 0, 0])
    p2 = np.array([0.9, 0.8, 0.2, 0.1])
    lulc2 = np.array([3, 3, 6, 6])
    rec2 = stratified_auc(y2, p2, lulc2)
    assert rec2["builtup"]["undefined"] is True
    assert rec2["builtup"]["auc"] is None
    assert rec2["builtup"]["n_pos"] == 2
    assert rec2["builtup"]["n_neg"] == 0
    assert rec2["non_builtup"]["undefined"] is True
    assert rec2["non_builtup"]["n_pos"] == 0
    assert rec2["non_builtup"]["n_neg"] == 2
