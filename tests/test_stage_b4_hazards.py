"""Offline tests for B4 hazard builders (rainfall, earthquake, faults, roads)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from shapely.geometry import LineString

from lsi_vlm.stage_b.factors.base import SourceUnavailable
from lsi_vlm.stage_b.factors.grid import Grid
from lsi_vlm.stage_b.factors.hazards import (
    HIGHWAY_TYPES,
    EarthquakeBuilder,
    FaultsBuilder,
    RainfallBuilder,
    RoadsBuilder,
    epanechnikov_density,
)
import lsi_vlm.stage_b.factors.hazards as haz


def _grid() -> Grid:
    # 10 × 20 cells at 30 m, UTM 46N (Aizawl-like CRS, tiny extent).
    return Grid.from_bounds(500_000.0, 2_600_000.0, 500_300.0, 2_600_600.0, "EPSG:32646", 30.0)


def _write_tif(path: Path, arr: np.ndarray, grid: Grid, nodata: float | None = np.nan) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(
        driver="GTiff", height=grid.height, width=grid.width, count=1,
        dtype="float32", crs=grid.crs, transform=grid.transform, nodata=nodata,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.asarray(arr, dtype=np.float32), 1)
    return path


def _to_lonlat(xs, ys, crs="EPSG:32646"):
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return t.transform(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))


@pytest.fixture
def grid() -> Grid:
    return _grid()


def test_highway_list_excludes_foot_paths():
    assert "footway" not in HIGHWAY_TYPES
    assert "path" not in HIGHWAY_TYPES
    assert "steps" not in HIGHWAY_TYPES
    assert "motorway" in HIGHWAY_TYPES and "track" in HIGHWAY_TYPES


def test_rainfall_mean_of_two_years(grid, tmp_path, monkeypatch):
    y1 = _write_tif(tmp_path / "y1.tif", np.full(grid.shape, 1000.0), grid)
    y2 = _write_tif(tmp_path / "y2.tif", np.full(grid.shape, 2000.0), grid)
    lookup = {1991: y1, 1992: y2}

    def fake_fetch(year, cache_dir, bounds_wgs84):
        return lookup[year]

    monkeypatch.setattr(haz, "fetch_chirps_year", fake_fetch)
    res = RainfallBuilder(year_start=1991, year_end=1992).run(grid, tmp_path)
    arr = res.bands["rainfall_mm"]
    assert arr.dtype == np.float32 and arr.shape == grid.shape
    np.testing.assert_allclose(arr, 1500.0, atol=1e-3)
    assert res.meta["years"] == [1991, 1992]
    assert res.meta["aggregation"] == "nanmean of annual totals"


def test_rainfall_nanmean_skips_nodata(grid, tmp_path, monkeypatch):
    a = np.full(grid.shape, 1000.0, dtype=np.float32)
    a[0, 0] = np.nan
    y1 = _write_tif(tmp_path / "y1.tif", a, grid)
    y2 = _write_tif(tmp_path / "y2.tif", np.full(grid.shape, 2000.0), grid)
    lookup = {2000: y1, 2001: y2}
    monkeypatch.setattr(haz, "fetch_chirps_year", lambda year, *a, **k: lookup[year])
    arr = RainfallBuilder(2000, 2001).run(grid, tmp_path).bands["rainfall_mm"]
    assert arr[0, 0] == pytest.approx(2000.0, abs=1e-3)
    assert arr[1, 1] == pytest.approx(1500.0, abs=1e-3)


def test_rainfall_source_unavailable(grid, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(haz, "fetch_chirps_year", boom)
    with pytest.raises(SourceUnavailable, match="CHIRPS"):
        RainfallBuilder(1991, 1991).build(grid, tmp_path)


def test_epanechnikov_one_event_at_centre(grid):
    xs, ys = grid.xy()
    cx, cy = float(xs[len(xs) // 2]), float(ys[len(ys) // 2])
    h = 50_000.0
    dens = epanechnikov_density(np.array([[cx, cy]]), grid, h)
    expected = (2.0 / np.pi) / (h * h) * 1.0e10
    # Tiny grid << bandwidth, so the field is almost flat at K(0).
    np.testing.assert_allclose(dens, expected, rtol=1e-4)
    far = epanechnikov_density(np.array([[cx + 2 * h, cy]]), grid, h)
    np.testing.assert_allclose(far, 0.0, atol=1e-6)


def test_earthquake_run_contract(grid, tmp_path, monkeypatch):
    xs, ys = grid.xy()
    lon, lat = _to_lonlat(float(xs[5]), float(ys[10]))
    monkeypatch.setattr(haz, "fetch_usgs_events", lambda *a, **k: [(lon, lat)])
    res = EarthquakeBuilder(radius_m=50_000.0, end_date="2020-01-01").run(grid, tmp_path)
    arr = res.bands["eq_density"]
    assert set(res.bands) == {"eq_density"}
    assert arr.dtype == np.float32 and arr.shape == grid.shape
    assert res.meta["event_count"] == 1
    assert res.meta["kernel"] == "epanechnikov_2d"
    assert res.meta["min_magnitude"] == 4.0
    h = 50_000.0
    expected = (2.0 / np.pi) / (h * h) * 1.0e10
    assert float(arr.mean()) == pytest.approx(expected, rel=1e-3)


def test_earthquake_source_unavailable(grid, tmp_path, monkeypatch):
    monkeypatch.setattr(
        haz, "fetch_usgs_events",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("dns")),
    )
    with pytest.raises(SourceUnavailable, match="USGS"):
        EarthquakeBuilder(end_date="2020-01-01").build(grid, tmp_path)


def _write_line_geojson(path: Path, line_xy: LineString, crs="EPSG:32646") -> Path:
    xy = np.asarray(line_xy.coords, dtype=float)
    lon, lat = _to_lonlat(xy[:, 0], xy[:, 1], crs=crs)
    coords = np.column_stack([np.atleast_1d(lon), np.atleast_1d(lat)]).tolist()
    fc = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "LineString", "coordinates": coords},
        }],
    }
    path.write_text(json.dumps(fc), encoding="utf-8")
    return path


def test_faults_distance_to_known_line(grid, tmp_path, monkeypatch):
    xs, ys = grid.xy()
    y_line = float(ys[grid.height // 2])
    line = LineString([(float(xs[0]) - 50.0, y_line), (float(xs[-1]) + 50.0, y_line)])
    geojson = _write_line_geojson(tmp_path / "faults.geojson", line)
    monkeypatch.setattr(haz, "fetch_gem_faults", lambda cache_dir: geojson)
    pad = 400.0
    res = FaultsBuilder(pad_m=pad).run(grid, tmp_path)
    dist = res.bands["dist_faults_m"]
    assert dist.dtype == np.float32 and dist.shape == grid.shape
    assert res.meta["capped"] is False, res.meta
    assert float(dist.min()) <= grid.res, res.meta
    expected = np.minimum(np.abs(ys[:, None] - y_line) + np.zeros((1, grid.width)), pad)
    np.testing.assert_allclose(dist, expected, atol=grid.res * 1.5)


def test_faults_capped_when_none_in_pad(grid, tmp_path, monkeypatch):
    empty = {
        "type": "FeatureCollection",
        "features": [],
    }
    path = tmp_path / "empty.geojson"
    path.write_text(json.dumps(empty), encoding="utf-8")
    monkeypatch.setattr(haz, "fetch_gem_faults", lambda cache_dir: path)
    pad = 120.0
    res = FaultsBuilder(pad_m=pad).run(grid, tmp_path)
    np.testing.assert_allclose(res.bands["dist_faults_m"], pad, atol=1e-3)
    assert res.meta["capped"] is True


def test_roads_distance_and_density(grid, tmp_path, monkeypatch):
    xs, ys = grid.xy()
    x_line = float(xs[0])
    line = LineString([(x_line, float(ys[-1]) - 50.0), (x_line, float(ys[0]) + 50.0)])
    lon, lat = _to_lonlat(*np.array(line.coords).T)
    coords = list(zip(np.atleast_1d(lon), np.atleast_1d(lat)))
    monkeypatch.setattr(haz, "fetch_osm_highways", lambda *a, **k: [coords])
    pad = 400.0
    res = RoadsBuilder(pad_m=pad).run(grid, tmp_path)
    dist = res.bands["dist_roads_m"]
    assert dist.dtype == np.float32
    assert float(dist.min()) <= grid.res, res.meta
    expected = np.minimum(np.abs(xs[None, :] - x_line) + np.zeros((grid.height, 1)), pad)
    np.testing.assert_allclose(dist, expected, atol=grid.res * 1.5)
    assert res.meta["capped"] is False
    assert res.meta["n_ways"] == 1
    assert res.meta["road_km_per_km2"] > 0
    assert 0.0 <= res.meta["frac_within_1km"] <= 1.0
    assert res.meta["highway_types"] == list(HIGHWAY_TYPES)


def test_roads_empty_is_capped(grid, tmp_path, monkeypatch):
    monkeypatch.setattr(haz, "fetch_osm_highways", lambda *a, **k: [])
    pad = 90.0
    res = RoadsBuilder(pad_m=pad).run(grid, tmp_path)
    np.testing.assert_allclose(res.bands["dist_roads_m"], pad, atol=1e-3)
    assert res.meta["capped"] is True
    assert res.meta["road_km_per_km2"] == pytest.approx(0.0)


def test_declared_band_names_unchanged():
    assert RainfallBuilder.BANDS[0].name == "rainfall_mm"
    assert EarthquakeBuilder.BANDS[0].name == "eq_density"
    assert FaultsBuilder.BANDS[0].name == "dist_faults_m"
    assert RoadsBuilder.BANDS[0].name == "dist_roads_m"
    assert RoadsBuilder.BANDS[0].group == "settlement"
