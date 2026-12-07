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
