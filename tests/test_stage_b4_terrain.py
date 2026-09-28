"""Offline tests for TerrainBuilder (synthetic DEM, mocked fetch)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from lsi_vlm.stage_b.factors.base import SourceUnavailable
from lsi_vlm.stage_b.factors.grid import Grid
from lsi_vlm.stage_b.factors import terrain as terrain_mod
from lsi_vlm.stage_b.factors.terrain import (
    TerrainBuilder,
    crop_pad,
    derive_terrain,
    expand_grid,
    horn_slope_aspect,
    riley_tri,
)


RES = 30.0


def _plane_x(h: int, w: int, dz_dx: float = 1.0) -> np.ndarray:
    """z = dz_dx * x, x = column index * RES (plane dipping west when dz_dx > 0)."""
    cols = np.arange(w, dtype=np.float64) * RES
    return np.broadcast_to(cols * dz_dx, (h, w)).copy()


def test_horn_slope_of_known_plane():
    dem = _plane_x(21, 21, dz_dx=1.0)
    slope, sin_a, cos_a = horn_slope_aspect(dem, RES)
    interior = slope[2:-2, 2:-2]
    assert float(np.mean(interior)) == pytest.approx(45.0, abs=0.05)
    # Downhill is west: aspect 270° / -π/2 → sin = -1, cos = 0.
    assert float(np.mean(sin_a[2:-2, 2:-2])) == pytest.approx(-1.0, abs=0.02)
    assert float(np.mean(cos_a[2:-2, 2:-2])) == pytest.approx(0.0, abs=0.02)


def test_aspect_zero_on_flat():
    dem = np.full((9, 9), 100.0, dtype=np.float32)
    slope, sin_a, cos_a = horn_slope_aspect(dem, RES)
    assert float(np.max(np.abs(slope))) < 1e-5
    assert np.all(sin_a == 0.0) and np.all(cos_a == 0.0)


def test_riley_tri_spike_and_flat():
    flat = np.ones((7, 7), dtype=np.float64) * 50.0
    assert float(riley_tri(flat).max()) == pytest.approx(0.0, abs=1e-6)
    spike = flat.copy()
    spike[3, 3] = 53.0
    # Centre vs 8 neighbours of 50: sqrt(8 * 9) = 6√2; neighbours see the spike too.
    tri = riley_tri(spike)
    assert float(tri[3, 3]) == pytest.approx(math.sqrt(8.0 * 9.0), abs=1e-5)
    assert float(tri[3, 4]) == pytest.approx(3.0, abs=1e-5)


def test_flow_acc_on_east_draining_ramp():
    h = w = 16
    dem = np.tile((np.arange(w)[::-1] * 5.0), (h, 1)).astype(np.float64)
    bands = derive_terrain(dem, RES, channel_threshold_m2=RES * RES * 3)
    cell = RES * RES
    log_acc = bands["flow_acc_log10_m2"]
    # Interior row, each column j collects j+1 cells from its west.
    got = 10 ** float(log_acc[h // 2, w - 2])
    expect = (w - 1) * cell  # columns 0..w-2 plus itself at w-2 → w-1 cells
    assert got == pytest.approx(expect, rel=0.05)


def test_twi_higher_in_valley_than_on_ridges():
    h, w = 24, 24
    mid = w // 2
    cols = np.abs(np.arange(w) - mid).astype(np.float64)
    dem = np.broadcast_to(cols * 8.0, (h, w)).copy()
    bands = derive_terrain(dem, RES, channel_threshold_m2=RES * RES * 4)
    twi = bands["twi"]
    assert float(np.nanmean(twi[:, mid])) > float(np.nanmean(twi[:, 1])) + 0.5


def test_dist_drainage_from_known_centre_channel():
    h, w = 20, 21
    mid = w // 2
    cols = np.abs(np.arange(w) - mid).astype(np.float64)
    dem = np.broadcast_to(cols * 12.0, (h, w)).copy()
    # High enough that only the valley floor (many contributing cells) is channel.
    bands = derive_terrain(dem, RES, channel_threshold_m2=RES * RES * 25)
    dist = bands["dist_drainage_m"]
    assert float(np.nanmean(dist[:, mid])) < RES * 0.6
    assert float(np.nanmean(dist[:, 1])) > 5 * RES


def test_distance_transform_of_a_known_line():
    """dist_drainage_m is EDT × res to channel cells; check the metric on a line."""
    inv = np.ones((9, 11), dtype=np.uint8)
    inv[:, 4] = 0  # channel down column 4
    dist = distance_transform_edt(inv) * RES
    assert float(dist[4, 4]) == 0.0
    assert float(dist[4, 6]) == pytest.approx(2 * RES)
    assert float(dist[4, 0]) == pytest.approx(4 * RES)


def test_priority_flood_fills_a_pit():
    dem = np.full((9, 9), 10.0, dtype=np.float64)
    dem[4, 4] = 0.0
    valid = np.ones(dem.shape, dtype=np.uint8)
    filled = terrain_mod._priority_flood(dem, valid, 1e-4)
    assert filled[4, 4] >= 10.0


def test_expand_and_crop_roundtrip():
    g = Grid.from_bounds(0, 0, 300, 600, "EPSG:32646", 30)
    p = expand_grid(g, 3)
    assert p.width == g.width + 6 and p.height == g.height + 6
    arr = np.arange(p.height * p.width, dtype=np.float32).reshape(p.shape)
    cropped = crop_pad(arr, 3)
    assert cropped.shape == g.shape
    assert cropped[0, 0] == arr[3, 3]


def test_run_passes_contract_on_tiny_grid(monkeypatch, tmp_path):
    grid = Grid.from_bounds(0, 0, 24 * RES, 20 * RES, "EPSG:32646", RES)
    builder = TerrainBuilder(pad_m=2 * RES, channel_threshold_m2=RES * RES * 3)

    def fake_fetch(pgrid, cache_dir):
        yy, xx = np.indices(pgrid.shape, dtype=np.float64)
        dem = (np.abs(xx - pgrid.width / 2) * 4.0 + yy * 0.3).astype(np.float32)
        return dem, {"item_ids": ["synthetic"], "licence": "test"}

    monkeypatch.setattr(terrain_mod, "fetch_copernicus_dem", fake_fetch)
    res = builder.run(grid, tmp_path)
    want = sorted(b.name for b in TerrainBuilder.BANDS)
    assert sorted(res.bands) == want
    for name, arr in res.bands.items():
        assert arr.shape == grid.shape
        assert arr.dtype == np.float32
        assert np.isfinite(arr).any(), name
    assert res.meta["channel_threshold_m2"] == RES * RES * 3
    assert res.meta["pad_px"] == 2
    assert res.meta["item_ids"] == ["synthetic"]


def test_source_unavailable_when_fetch_fails(monkeypatch, tmp_path):
    grid = Grid.from_bounds(0, 0, 5 * RES, 5 * RES, "EPSG:32646", RES)

    def boom(pgrid, cache_dir):
        raise SourceUnavailable("offline")

    monkeypatch.setattr(terrain_mod, "fetch_copernicus_dem", boom)
    with pytest.raises(SourceUnavailable, match="offline"):
        TerrainBuilder(pad_m=0).build(grid, tmp_path)
