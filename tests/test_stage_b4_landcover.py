"""Offline tests for B4 landcover / NDVI / geology / soil builders."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from lsi_vlm.stage_b.factors.grid import Grid
from lsi_vlm.stage_b.factors.landcover import (
    GLIM_CODE,
    LULC_CLASSES,
    GeologyBuilder,
    LandCoverBuilder,
    NdviBuilder,
    SoilBuilder,
    gkg_to_percent,
    lulc_fractions_from_classes,
    nanmedian_from_paths,
    ndvi_from_dn,
    s2_boa_offset_dn,
    scl_contributes,
)

CRS = "EPSG:32646"


def _tiny_grid(n: int = 3, res: float = 30.0) -> Grid:
    return Grid.from_bounds(0, 0, n * res, n * res, CRS, res)


def _write_tif(path: Path, arr: np.ndarray, res: float, left: float = 0.0, top: float | None = None,
               dtype: str = "uint8", nodata=0, crs: str = CRS) -> Path:
    h, w = arr.shape
    if top is None:
        top = h * res
    transform = from_origin(left, top, res, res)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype=dtype,
        crs=crs, transform=transform, nodata=nodata,
    ) as dst:
        dst.write(arr, 1)
    return path


def test_lulc_block_sum_fractions_known_pattern():
    # 2x2 cells at 30 m ← 6x6 at 10 m.
    cls10 = np.zeros((6, 6), dtype=np.uint8)
    cls10[0:3, 0:3] = 50  # built
    cls10[0:3, 3:6] = 10  # tree + one snow pixel (not a declared band)
    cls10[0, 5] = 70
    cls10[3:6, 0:3] = 10
    cls10[3:6, 3:6] = 80  # water
    frac = lulc_fractions_from_classes(cls10, factor=3)
    assert frac["lulc_frac_built"][0, 0] == pytest.approx(1.0)
    assert frac["lulc_frac_tree"][0, 0] == pytest.approx(0.0)
    assert frac["lulc_frac_tree"][0, 1] == pytest.approx(8 / 9)
    assert frac["lulc_frac_built"][0, 1] == pytest.approx(0.0)
    assert frac["lulc_frac_tree"][1, 0] == pytest.approx(1.0)
    assert frac["lulc_frac_water"][1, 1] == pytest.approx(1.0)
    # All nodata → NaN
    empty = lulc_fractions_from_classes(np.zeros((3, 3), dtype=np.uint8), factor=3)
    assert np.isnan(empty["lulc_frac_tree"][0, 0])


def test_ndvi_ratio_and_processing_baseline_offset():
    b08 = np.array([[4000.0]], dtype=np.float32)
    b04 = np.array([[2000.0]], dtype=np.float32)
    no_off = ndvi_from_dn(b08, b04, 0.0)
    with_off = ndvi_from_dn(b08, b04, 1000.0)
    assert no_off[0, 0] == pytest.approx((4000 - 2000) / (4000 + 2000))
    assert with_off[0, 0] == pytest.approx((3000 - 1000) / (3000 + 1000))
    assert with_off[0, 0] != pytest.approx(no_off[0, 0])

    pre = SimpleNamespace(properties={"s2:processing_baseline": "03.01"})
    post = SimpleNamespace(properties={"s2:processing_baseline": "04.00"})
    already = SimpleNamespace(
        properties={"s2:processing_baseline": "05.09", "earthsearch:boa_offset_applied": True}
    )
    assert s2_boa_offset_dn(pre) == 0.0
    assert s2_boa_offset_dn(post) == 1000.0
    assert s2_boa_offset_dn(already) == 0.0


def test_scl_sliver_does_not_contribute():
    sliver = np.zeros((4, 4), dtype=np.uint8)
    veg = np.full((4, 4), 4, dtype=np.uint8)
    water = np.full((4, 4), 6, dtype=np.uint8)
    assert scl_contributes(sliver) is False
    assert scl_contributes(veg) is True
    assert scl_contributes(water) is True


def test_nanmedian_from_paths(tmp_path):
    a = np.array([[0.2, np.nan], [0.8, 0.1]], dtype=np.float32)
    b = np.array([[0.4, 0.6], [np.nan, 0.3]], dtype=np.float32)
    pa, pb = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(pa, a)
    np.save(pb, b)
    med = nanmedian_from_paths([pa, pb], a.shape)
    assert med[0, 0] == pytest.approx(0.3)
    assert med[0, 1] == pytest.approx(0.6)
    assert med[1, 0] == pytest.approx(0.8)
    assert med[1, 1] == pytest.approx(0.2)


def test_gkg_to_percent():
    assert gkg_to_percent(np.array([[250.0, 0.0]], dtype=np.float32))[0, 0] == pytest.approx(25.0)


def test_landcover_builder_contract_and_fractions(monkeypatch, tmp_path):
    grid = _tiny_grid(2)
    # 10 m map aligned to the 30 m grid: top-left cell all built, rest tree.
    cls10 = np.full((6, 6), 10, dtype=np.uint8)
    cls10[0:3, 0:3] = 50
    src = _write_tif(tmp_path / "wc.tif", cls10, res=10.0, top=60.0)
    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.search_worldcover_hrefs",
        lambda g: [("wc-test", str(src))],
    )
    res = LandCoverBuilder().run(grid, tmp_path)
    assert sorted(res.bands) == sorted(f"lulc_frac_{k}" for k in LULC_CLASSES)
    for arr in res.bands.values():
        assert arr.shape == grid.shape and arr.dtype == np.float32
    assert res.bands["lulc_frac_built"][0, 0] == pytest.approx(1.0)
    assert res.bands["lulc_frac_tree"][0, 1] == pytest.approx(1.0)
    assert res.bands["lulc_frac_tree"][1, 0] == pytest.approx(1.0)


def test_ndvi_builder_skips_slivers_and_respects_offset(monkeypatch, tmp_path):
    grid = _tiny_grid(2)
    h, w = grid.shape

    def fake_item(sid, cloud, tile, baseline="04.00"):
        return SimpleNamespace(
            id=sid,
            properties={
                "eo:cloud_cover": cloud,
                "s2:mgrs_tile": tile,
                "s2:processing_baseline": baseline,
            },
            assets={
                "B04": SimpleNamespace(href="b04"),
                "B08": SimpleNamespace(href="b08"),
                "SCL": SimpleNamespace(href="scl"),
            },
        )

    items = [
        fake_item("sliver-a", 0.0, "46QDL"),
        fake_item("sliver-b", 0.0, "46QDL"),
        fake_item("good-1", 5.0, "46QDL"),
        fake_item("good-2", 6.0, "46QDL"),
    ]
    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.search_s2_items", lambda g, window: items
    )

    def fake_read(item, key, g, resampling):
        if key == "SCL":
            if item.id.startswith("sliver"):
                return np.zeros((h, w), dtype=np.float32)
            return np.full((h, w), 4, dtype=np.float32)
        if key == "B08":
            return np.full((h, w), 4000.0, dtype=np.float32)
        return np.full((h, w), 2000.0, dtype=np.float32)

    monkeypatch.setattr("lsi_vlm.stage_b.factors.landcover.read_s2_asset", fake_read)
    res = NdviBuilder(window="2020-11-01/2021-02-28", per_tile=6).run(grid, tmp_path)
    assert list(res.bands) == ["ndvi"]
    assert res.bands["ndvi"].shape == grid.shape
    # baseline 04.00 → offset 1000 → NDVI = 0.5
    assert res.bands["ndvi"][0, 0] == pytest.approx(0.5, abs=1e-5)
    assert "sliver-a" in res.meta["skipped_empty"]
    assert "good-1" in res.meta["scenes"]
    assert res.meta["contributed_per_tile"]["46QDL"] == 2


def test_ndvi_per_tile_budget_ignores_slivers(monkeypatch, tmp_path):
    grid = _tiny_grid(2)
    h, w = grid.shape
    slivers = [
        SimpleNamespace(
            id=f"sliver-{i}",
            properties={"eo:cloud_cover": 0.0, "s2:mgrs_tile": "46QDL", "s2:processing_baseline": "03.00"},
            assets={"B04": SimpleNamespace(href="x"), "B08": SimpleNamespace(href="x"), "SCL": SimpleNamespace(href="x")},
        )
        for i in range(6)
    ]
    good = SimpleNamespace(
        id="good",
        properties={"eo:cloud_cover": 10.0, "s2:mgrs_tile": "46QDL", "s2:processing_baseline": "03.00"},
        assets={"B04": SimpleNamespace(href="x"), "B08": SimpleNamespace(href="x"), "SCL": SimpleNamespace(href="x")},
    )
    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.search_s2_items",
        lambda g, window: slivers + [good],
    )

    def fake_read(item, key, g, resampling):
        if key == "SCL":
            return np.zeros((h, w), np.float32) if item.id.startswith("sliver") else np.full((h, w), 5, np.float32)
        if key == "B08":
            return np.full((h, w), 3000.0, np.float32)
        return np.full((h, w), 1000.0, np.float32)

    monkeypatch.setattr("lsi_vlm.stage_b.factors.landcover.read_s2_asset", fake_read)
    res = NdviBuilder(per_tile=3).run(grid, tmp_path)
    assert res.meta["scenes"] == ["good"]
    assert res.bands["ndvi"][0, 0] == pytest.approx((3000 - 1000) / (3000 + 1000))


def test_geology_rasterize_xx_codes(monkeypatch, tmp_path):
    monkeypatch.delenv("LSI_GLIM_PATH", raising=False)
    grid = _tiny_grid(3)
    gpkg = tmp_path / "glim.gpkg"
    gdf = gpd.GeoDataFrame(
        {"xx": ["su", "mt"]},
        geometry=[box(0, 0, 50, 90), box(50, 0, 90, 90)],
        crs=CRS,
    )
    gdf.to_file(gpkg)
    monkeypatch.setenv("LSI_GLIM_PATH", str(gpkg))
    res = GeologyBuilder().run(grid, tmp_path)
    arr = res.bands["geology_glim_class"]
    assert arr.shape == grid.shape
    # pixel centres x=15, 45, 75
    assert arr[1, 0] == pytest.approx(GLIM_CODE["su"])
    assert arr[1, 1] == pytest.approx(GLIM_CODE["su"])
    assert arr[1, 2] == pytest.approx(GLIM_CODE["mt"])
    assert res.meta["code_table"][GLIM_CODE["su"]] == "su"


def test_geology_unavailable_without_path(monkeypatch, tmp_path):
    from lsi_vlm.stage_b.factors.base import SourceUnavailable

    monkeypatch.delenv("LSI_GLIM_PATH", raising=False)
    with pytest.raises(SourceUnavailable, match="LSI_GLIM_PATH"):
        GeologyBuilder().run(_tiny_grid(), tmp_path)


def test_soil_builder_converts_gkg_and_warps(monkeypatch, tmp_path):
    grid = _tiny_grid(3)
    gkg = np.full(grid.shape, 250, dtype=np.int16)
    tifs = {}
    for prop in ("clay", "sand", "silt"):
        tifs[prop] = _write_tif(
            tmp_path / f"{prop}.tif", gkg, res=30.0, top=90.0, dtype="int16", nodata=0
        )

    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.fetch_soilgrids_coverage",
        lambda prop, g, cache: tifs[prop],
    )
    res = SoilBuilder().run(grid, tmp_path)
    assert sorted(res.bands) == ["soil_clay_pct", "soil_sand_pct", "soil_silt_pct"]
    assert res.bands["soil_clay_pct"][0, 0] == pytest.approx(25.0)
    assert res.meta["conversion_factor"] == 10.0


def test_all_four_run_contract(monkeypatch, tmp_path):
    grid = _tiny_grid(2)
    cls10 = np.full((6, 6), 10, dtype=np.uint8)
    wc = _write_tif(tmp_path / "wc.tif", cls10, res=10.0, top=60.0)
    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.search_worldcover_hrefs",
        lambda g: [("wc", str(wc))],
    )

    h, w = grid.shape
    item = SimpleNamespace(
        id="s2",
        properties={"eo:cloud_cover": 1.0, "s2:mgrs_tile": "46QDL", "s2:processing_baseline": "03.00"},
        assets={"B04": SimpleNamespace(href="x"), "B08": SimpleNamespace(href="x"), "SCL": SimpleNamespace(href="x")},
    )
    monkeypatch.setattr("lsi_vlm.stage_b.factors.landcover.search_s2_items", lambda g, window: [item])
    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.read_s2_asset",
        lambda item, key, g, resampling: (
            np.full((h, w), 4, np.float32) if key == "SCL"
            else np.full((h, w), 2000.0 if key == "B04" else 4000.0, np.float32)
        ),
    )

    gpkg = tmp_path / "g.gpkg"
    gpd.GeoDataFrame({"xx": ["ss"]}, geometry=[box(-10, -10, 100, 100)], crs=CRS).to_file(gpkg)
    monkeypatch.setenv("LSI_GLIM_PATH", str(gpkg))

    gkg = np.full((2, 2), 400, dtype=np.int16)
    soil = _write_tif(tmp_path / "soil.tif", gkg, res=30.0, top=60.0, dtype="int16")
    monkeypatch.setattr(
        "lsi_vlm.stage_b.factors.landcover.fetch_soilgrids_coverage",
        lambda prop, g, cache: soil,
    )

    for builder in (LandCoverBuilder(), NdviBuilder(), GeologyBuilder(), SoilBuilder()):
        res = builder.run(grid, tmp_path)
        want = [b.name for b in builder.BANDS]
        assert sorted(res.bands) == sorted(want)
        for name, arr in res.bands.items():
            assert arr.shape == grid.shape, name
            assert arr.dtype == np.float32, name
            assert np.isfinite(arr).any(), name
