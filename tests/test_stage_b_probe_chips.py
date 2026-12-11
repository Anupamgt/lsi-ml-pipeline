"""Offline tests for the B0 probe and chip helpers (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from sklearn.metrics import roc_auc_score

from lsi_vlm.stage_b import b0_probe as bp
from lsi_vlm.stage_b import chips


def test_fold_pca_ignores_the_held_out_point():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(30, 8))
    test_a = rng.normal(size=(1, 8))
    test_b = test_a * 100.0  # wildly different held-out point
    tr_a, _ = bp.fold_pca(train, test_a, 5)
    tr_b, _ = bp.fold_pca(train, test_b, 5)
    assert np.allclose(tr_a, tr_b)  # transform of the training fold is unchanged
    assert tr_a.shape == (30, 5)


def test_loocv_probe_finds_planted_signal():
    rng = np.random.default_rng(1)
    n = 60
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    emb = rng.normal(size=(n, 16))
    emb[:, 0] += 3.0 * y  # signal in one dimension
    xy = rng.uniform(0, 1e6, size=(n, 2))  # far apart: buffer never excludes neighbours
    prob = bp.loocv_probe(emb, y, xy, radius=1000.0, max_k=10, c=1.0)
    assert roc_auc_score(y, prob) > 0.75  # PCA is unsupervised, so one signal dim is diluted


def test_loocv_probe_is_chance_without_signal():
    rng = np.random.default_rng(2)
    n = 80
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    prob = bp.loocv_probe(rng.normal(size=(n, 16)), y, rng.uniform(0, 1e6, (n, 2)), 1000.0, 10, 1.0)
    assert abs(roc_auc_score(y, prob) - 0.5) < 0.2


def _row(enc, method, aucs, lo=0.4):
    return bp.ProbeRow(enc, method, "matched", 5, "all_22", aucs, float(np.mean(aucs)), 0.0,
                       [lo, 0.9], 0.01, 22, 110)


RULE = {"primary": {"design": "matched", "ratio": 5, "subset": "all_22"},
        "go_auc": 0.65, "weak_auc": 0.55, "go_rf_gain": 0.03}


def test_decide_go_weak_nogo():
    base = _row("-", "rf_fr", [0.50, 0.52, 0.51])
    go = bp.decide([_row("e", "probe_lr", [0.70, 0.68, 0.72], lo=0.55), base,
                    _row("e", "rf_fr_plus_emb", [0.50, 0.52, 0.51])], RULE)
    assert go["e"]["verdict"] == "GO"
    rf_go = bp.decide([_row("e", "probe_lr", [0.5, 0.5, 0.5]), base,
                       _row("e", "rf_fr_plus_emb", [0.54, 0.56, 0.55])], RULE)
    assert rf_go["e"]["verdict"] == "GO"
    weak = bp.decide([_row("e", "probe_lr", [0.58, 0.60, 0.59]), base,
                      _row("e", "rf_fr_plus_emb", [0.51, 0.52, 0.51])], RULE)
    assert weak["e"]["verdict"].startswith("WEAK")
    nogo = bp.decide([_row("e", "probe_lr", [0.49, 0.51, 0.50]), base,
                      _row("e", "rf_fr_plus_emb", [0.51, 0.52, 0.51])], RULE)
    assert nogo["e"]["verdict"] == "NO-GO"


def test_decide_ignores_post_event_sensitivity_row():
    rows = [_row("e", "probe_lr", [0.70, 0.68, 0.72], lo=0.55), _row("-", "rf_fr", [0.5] * 3),
            _row("e", "rf_fr_plus_emb", [0.5] * 3),
            bp.ProbeRow("e", "probe_lr", "matched", 5, "all_22_no_post_event",
                        [0.4, 0.4, 0.4], 0.4, 0.0, [0.2, 0.6], 0.5, 5, 110)]
    assert bp.decide(rows, RULE)["e"]["verdict"] == "GO"


def test_decide_requires_ci_above_half_for_go():
    rows = [_row("e", "probe_lr", [0.70, 0.66, 0.68], lo=0.45), _row("-", "rf_fr", [0.5] * 3),
            _row("e", "rf_fr_plus_emb", [0.5] * 3)]
    assert bp.decide(rows, RULE)["e"]["verdict"].startswith("WEAK")


def test_cut_chip_is_boundless_and_manifest_check(tmp_path):
    path = tmp_path / "comp.tif"
    data = np.ones((7, 300, 300), dtype=np.int16)
    with rasterio.open(path, "w", driver="GTiff", dtype="int16", count=7, width=300, height=300,
                       crs="EPSG:32646", transform=from_origin(0, 9000, 30, 30), nodata=-1) as dst:
        dst.write(data)
    with rasterio.open(path) as src:
        inside = chips.cut_chip(src, 4500, 4500)
        edge = chips.cut_chip(src, 100, 4500)
    assert inside.shape == (7, 224, 224) and (inside >= 0).all()
    assert (edge < 0).any()  # outside the raster is filled with -1
    man = pd.DataFrame({"point_id": ["a", "b"], "target": [1, 0], "valid_fraction": [1.0, 0.5]})
    with pytest.raises(RuntimeError, match="below"):
        chips.check_manifest(man)
    chips.check_manifest(man.assign(valid_fraction=[1.0, 0.99]))


def test_json_default_handles_numpy_ints():
    import json

    payload = {"n": np.int64(17), "dates": {"2016-02-04": np.int64(22)}}
    out = json.loads(json.dumps(payload, default=bp._json_default))
    assert out == {"n": 17, "dates": {"2016-02-04": 22}}


def test_orbit_sliver_scl_does_not_consume_per_tile_budget():
    """R133 granules can have ~0% eo:cloud_cover yet SCL=0 on the AOI.

    Capping per MGRS tile *before* reading SCL was dropping the R090 46QDL
    scenes that actually cover the southern quarter of the B0 grid.
    Empty SCL must not count against PER_TILE_SCENES.
    """
    h, w = 8, 8
    sliver = np.zeros((h, w), dtype=np.uint8)  # nodata on AOI
    good = np.full((h, w), 4, dtype=np.uint8)  # vegetation
    # Three empty scenes (would exhaust the old pre-read cap of 3) then one good.
    tiles = ["46QDL"] * 4
    scls = [sliver, sliver, sliver, good]
    filled = np.zeros((h, w), dtype=bool)
    contributed: dict[str, int] = {}
    used: list[int] = []
    for i, (tile, scl) in enumerate(zip(tiles, scls)):
        if contributed.get(tile, 0) >= chips.PER_TILE_SCENES:
            continue
        take = chips.contributing_take(scl, filled)
        if not take.any():
            continue
        filled |= take
        contributed[tile] = contributed.get(tile, 0) + 1
        used.append(i)
    assert used == [3]
    assert filled.all()
    assert chips.contributing_take(sliver, np.zeros((h, w), dtype=bool)).sum() == 0
    for cls in chips.SCL_VALID:
        arr = np.full((2, 2), cls, dtype=np.uint8)
        assert chips.contributing_take(arr, np.zeros((2, 2), dtype=bool)).all()
