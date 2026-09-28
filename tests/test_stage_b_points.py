"""Tests for the Stage B point-set exporter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lsi_vlm.stage_b.points import point_id

REPO = Path(__file__).resolve().parents[1]
SETS = REPO / "data" / "benchmark_points" / "b0_point_sets.csv"


def test_point_id_is_stable_to_one_metre():
    assert point_id(487400.24, 2620421.86) == point_id(487400.49, 2620421.51)
    assert point_id(487400.0, 2620421.0) != point_id(487402.0, 2620421.0)


@pytest.mark.skipif(not SETS.exists(), reason="point sets not built")
def test_b0_point_sets_schema_and_balance():
    d = pd.read_csv(SETS)
    need = {"point_id", "design", "ratio", "seed", "x", "y", "target", "lulc",
            "fid", "location_accuracy_m", "event_date"}
    assert need <= set(d.columns)
    for (design, ratio, seed), g in d.groupby(["design", "ratio", "seed"]):
        assert g.target.sum() == 22
        assert (g.target == 0).sum() == 22 * ratio
        if design == "matched":
            pos = g[g.target == 1].lulc.value_counts()
            neg = g[g.target == 0].lulc.value_counts()
            assert (neg == pos * ratio).all(), (design, ratio, seed)
    assert d[d.target == 0].location_accuracy_m.isna().all()


@pytest.mark.skipif(not SETS.exists(), reason="point sets not built")
def test_b0_matched_ratio1_reproduces_w1_exports():
    d = pd.read_csv(SETS)
    for s in range(3):
        old = pd.read_csv(SETS.parent / f"matched_ratio1_seed{s}.csv")
        new = d[(d.design == "matched") & (d.ratio == 1) & (d.seed == s)].reset_index(drop=True)
        assert np.allclose(old[["x", "y"]].to_numpy(), new[["x", "y"]].to_numpy())
        assert (old.target.to_numpy() == new.target.to_numpy()).all()
