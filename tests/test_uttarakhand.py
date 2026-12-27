"""Unit tests for the Uttarakhand study helpers (no network, no large rasters)."""

import numpy as np
import pytest

from uttarakhand.classify import FACTORS, apply_scheme
from uttarakhand.fr import auc, fisher_jenks
from uttarakhand.other_factors import read_ggmplus, usda_texture


def test_auc_perfect_random_and_ties():
    assert auc([3, 4, 5], [0, 1, 2]) == 1.0
    assert auc([0, 1], [2, 3]) == 0.0
    assert auc([1, 1], [1, 1]) == 0.5


def test_fisher_jenks_finds_obvious_groups():
    rng = np.random.default_rng(0)
    centres = [0, 10, 20, 30, 40]
    v = np.concatenate([rng.normal(c, 0.5, 400) for c in centres])
    br = fisher_jenks(v, k=5, n=2000)
    assert len(br) == 4
    for b, (lo, hi) in zip(br, zip(centres, centres[1:])):
        assert lo + 2 < b < hi - 2


def test_usda_texture_groups():
    clay = np.array([5, 15, 30, 55, np.nan], dtype="float32")
    sand = np.array([60, 40, 35, 20, np.nan], dtype="float32")
    silt = 100 - clay - sand
    assert usda_texture(clay, sand, silt).tolist() == [1, 2, 3, 4, 5]


def _factor(key):
    return next(f for f in FACTORS if f.key == key)


def test_breaks_scheme_slope():
    f = _factor("slope")
    v = np.array([0, 14.9, 15, 30, 44.9, 46, np.nan], dtype="float32")
    out = apply_scheme(f, v, {"breaks": f.breaks})
    assert out.tolist() == [1, 1, 2, 3, 4, 5, 0]


def test_categorical_geomorphons_grouped():
    f = _factor("geomorphology")
    v = np.arange(0, 11, dtype="float32")
    out = apply_scheme(f, v, {})
    assert out.tolist() == [0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6]


def test_every_factor_maps_to_registry_raster():
    import lsi_pipeline.feature_registry as reg
    keys = {s.fr_table_key: s.raster_name for s in reg.FEATURE_SPECS}
    assert len(FACTORS) == 17
    for f in FACTORS:
        assert keys[f.key] == f.raster


def test_read_ggmplus_layout(tmp_path):
    a = np.zeros((2500, 2500), dtype=">i2")
    a[0, 0] = 1234  # NW corner = 123.4 mGal
    p = tmp_path / "N25E075.dg"
    p.write_bytes(a.tobytes())
    arr, tr = read_ggmplus(p)
    assert arr[0, 0] == pytest.approx(123.4)
    assert (tr.c, tr.f) == (75, 30)


def test_scar_fr_tables_counts_area_inside_aoi():
    import pandas as pd

    from uttarakhand.scar_transfer import fr_tables, frn

    keys = [f.key for f in FACTORS]
    scheme = {k: {"class_cells": {"1": 1, "2": 1}} for k in keys}
    # 3 of 4 cells are class 1, but every scar falls in class 2
    cells = pd.DataFrame({k: [1, 1, 1, 2] for k in keys})
    scars = pd.DataFrame({k: [2, 2] for k in keys})
    lut = fr_tables(cells, scars, scheme)
    assert lut["slope"][1] == 0.0
    assert lut["slope"][2] == pytest.approx((2 / 2) / (1 / 4))
    assert frn(lut)["slope"] == {1: 0.0, 2: 1.0}


def test_reporting_factors_are_real_factor_keys():
    from uttarakhand.fr import REPORTING_FACTORS

    assert set(REPORTING_FACTORS) <= {f.key for f in FACTORS}


@pytest.fixture
def tiny_state(tmp_path, monkeypatch):
    """A 96 x 96 cell state: every class raster is 1 except slope, which steps west to east."""
    import rasterio
    from rasterio.transform import from_origin

    from uttarakhand import isro_trained as it
    from uttarakhand import paths

    n = 96
    deg = np.repeat(np.array([0.0, 20.0, 30.0, 50.0]), n // 4)[None, :].repeat(n, axis=0).astype("float32")
    slope_cls = np.digitize(deg, _factor("slope").breaks).astype("uint8") + 1
    tr = from_origin(300000, 3400000, 30, 30)

    def write(path, arr):
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype=arr.dtype,
                           crs=paths.CRS, transform=tr) as d:
            d.write(arr, 1)

    monkeypatch.setattr(paths, "MASK_TIF", tmp_path / "mask.tif")
    monkeypatch.setattr(paths, "CLASS_DIR", tmp_path / "classes")
    monkeypatch.setattr(paths, "CONT_DIR", tmp_path / "cont")
    ones = np.ones((n, n), "uint8")
    write(paths.MASK_TIF, ones)
    for f in FACTORS:
        write(paths.CLASS_DIR / f.raster, slope_cls if f.key == "slope" else ones)
    write(paths.CONT_DIR / "slope_deg.tif", deg)
    write(paths.CONT_DIR / "dist_roads_m.tif", np.full((n, n), 500.0, "float32"))
    scheme = {f.key: {"class_cells": {"1": 1}} for f in FACTORS}
    scheme["slope"] = {"class_cells": {str(c): 1 for c in (1, 2, 3, 5)}}
    return it, scheme


def _landslides(it):
    """One landslide on flat ground, three on the steepest quarter."""
    x = 300000 + 30 * (np.array([5, 80, 85, 90]) + 0.5)
    y = 3400000 - 30 * (np.array([50, 20, 50, 80]) + 0.5)
    return it.at_points(x, y)


def test_isro_background_keeps_slope_classes_and_flat_cells(tiny_state):
    it, _ = tiny_state
    bg = it.background()
    assert len(bg) == 16 * 16                         # flat (0 degree) cells are not dropped
    assert set(bg["slope"]) == {1, 2, 3, 5}           # classes, not degrees
    assert set(bg["slope_deg"]) == {0.0, 20.0, 30.0, 50.0}


def test_isro_slope_fr_is_nonzero(tiny_state):
    it, scheme = tiny_state
    lut = it.fr_lut(it.background(), _landslides(it), scheme)["slope"]
    assert lut == pytest.approx({1: 1.0, 2: 0.0, 3: 0.0, 5: 3.0})


def test_isro_no_fit_slope_scores_degrees(tiny_state):
    it, _ = tiny_state
    pos = _landslides(it)
    fit = it.Fit.__new__(it.Fit)                      # the no-fit rules need no trained model
    fit.lut, fit.ml = {f.key: {1: 1.0} for f in FACTORS}, {}
    fit.lutn = fit.lut
    assert fit.scores(pos)["No fit: slope"].tolist() == [0.0, 50.0, 50.0, 50.0]
    nepal = it.add_no_fit(pos.drop(columns=list(it.NO_FIT_RASTERS)))    # the Nepal block's path
    assert nepal["slope"].tolist() == [1, 5, 5, 5]
    assert nepal["slope_deg"].tolist() == [0.0, 50.0, 50.0, 50.0]


def test_no_fit_columns_never_share_a_factor_key():
    from uttarakhand import isro_trained as it
    from uttarakhand.extra_factors import EXTRA_FACTORS

    assert not set(it.NO_FIT_RASTERS) & {f.key for f in FACTORS + EXTRA_FACTORS}
