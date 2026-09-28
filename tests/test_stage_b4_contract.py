"""B4 contract tests: registry, band names, grid, stack assembly, validation (offline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from lsi_vlm.stage_b.factors import (
    BUILDERS, BandSpec, FactorBuilder, FactorResult, Grid, SourceUnavailable, all_band_specs,
    load_builders, register,
)
from lsi_vlm.stage_b.factors import stack as stack_mod
from lsi_vlm.stage_b.factors import validate as val

EXPECTED_BUILDERS = {"terrain", "rainfall", "earthquake", "faults", "roads",
                     "landcover", "ndvi", "geology", "soil"}


def test_all_builders_registered_with_unique_bands():
    load_builders()
    assert EXPECTED_BUILDERS <= set(BUILDERS)
    names = [b.name for b in all_band_specs()]
    assert len(names) == len(set(names))


def test_settlement_group_holds_lulc_and_roads_only():
    load_builders()
    grouped = {b.name for b in all_band_specs() if b.group == "settlement"}
    assert "dist_roads_m" in grouped
    assert {n for n in grouped if n.startswith("lulc_frac_")}
    assert all(n == "dist_roads_m" or n.startswith("lulc_frac_") for n in grouped)


def test_validation_pairs_refer_to_declared_bands():
    load_builders()
    declared = {b.name for b in all_band_specs()}
    assert set(val.PAIRS) <= declared


def test_grid_from_bounds_and_xy():
    g = Grid.from_bounds(0, 0, 300, 600, "EPSG:32646", 30)
    assert g.shape == (20, 10) and g.bounds == (0, 0, 300, 600)
    x, y = g.xy()
    assert x[0] == 15 and y[0] == 585


class _Toy(FactorBuilder):
    name = "_toy"
    BANDS = (BandSpec("toy_a", "continuous", "-", "synthetic"),
             BandSpec("toy_road", "continuous", "m", "synthetic", group="settlement"))

    def build(self, grid, cache_dir):
        yy, xx = np.mgrid[: grid.height, : grid.width]
        return FactorResult({"toy_a": xx.astype(float), "toy_road": yy.astype(float)}, {"v": 1})


class _Down(FactorBuilder):
    name = "_down"
    BANDS = (BandSpec("down_a", "continuous", "-", "synthetic"),)

    def build(self, grid, cache_dir):
        raise SourceUnavailable("offline")


class _Wrong(FactorBuilder):
    name = "_wrong"
    BANDS = (BandSpec("w", "continuous", "-", "synthetic"),)

    def build(self, grid, cache_dir):
        return FactorResult({"not_w": grid.empty()})


@pytest.fixture
def toy_builders():
    for cls in (_Toy, _Down, _Wrong):
        register(cls)
    yield
    for cls in (_Toy, _Down, _Wrong):
        BUILDERS.pop(cls.name, None)


def test_run_rejects_undeclared_bands(toy_builders, tmp_path):
    with pytest.raises(ValueError, match="declared"):
        _Wrong().run(Grid.from_bounds(0, 0, 90, 90, "EPSG:32646", 30), tmp_path)


def test_build_stack_writes_bands_stats_and_gaps(toy_builders, tmp_path):
    g = Grid.from_bounds(0, 0, 300, 300, "EPSG:32646", 30)
    out = tmp_path / "s.tif"
    stats = stack_mod.build_stack(g, out, ["_toy", "_down"], cache_dir=tmp_path)
    with rasterio.open(out) as src:
        assert src.descriptions == ("toy_a", "toy_road") and src.count == 2
    assert stats["gaps"] == {"_down": "offline"}
    assert stats["bands"][0]["max"] == 9.0
    no_settle = stack_mod.build_stack(g, tmp_path / "n.tif", ["_toy"], ["settlement"], tmp_path)
    assert [b["name"] for b in no_settle["bands"]] == ["toy_a"]


def test_validate_scores_synthetic_pairs(tmp_path):
    h = w = 60
    rng = np.random.default_rng(0)
    elev = rng.uniform(0, 1500, (h, w)).astype(np.float32)
    built = (rng.uniform(size=(h, w)) < 0.2)
    tr = from_origin(0, h * 30, 30, 30)
    kw = dict(driver="GTiff", width=w, height=h, crs="EPSG:32646", transform=tr, dtype="float32")
    ref, new = tmp_path / "ref.tif", tmp_path / "new.tif"
    with rasterio.open(ref, "w", count=2, nodata=-9999, **kw) as d:
        d.write(elev, 1); d.set_band_description(1, "elevation_m")
        d.write(np.where(built, 3, 6).astype(np.float32), 2); d.set_band_description(2, "lulc_class")
    with rasterio.open(new, "w", count=2, **kw) as d:
        d.write(elev + rng.normal(0, 10, (h, w)).astype(np.float32), 1)
        d.set_band_description(1, "elevation_m")
        d.write(built.astype(np.float32) * 0.8 + 0.1, 2); d.set_band_description(2, "lulc_frac_built")
    rows = {r["band"]: r for r in val.validate(new, ref, n=3000)}
    assert rows["elevation_m"]["value"] > 0.99 and rows["elevation_m"]["status"] == "ok"
    assert rows["lulc_frac_built"]["value"] > 0.99
    assert rows["slope_deg"]["status"] == "missing"
