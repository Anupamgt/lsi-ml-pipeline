"""Post-hoc B0 confound check (NOT pre-registered): urban context at chip scale.

B0 matched negatives on land cover at the point, but the chips span ~6.7 km. This
check asks whether the probes still beat chance once negatives are also matched
on the built-up share of the surrounding chip window:

1. ``nb_built`` = share of LULC class 3 (Build-up) in the 224 x 224 px (30 m) window
   around each point, from the study-area LULC class raster.
2. Rule AUC of ``nb_built`` on the original matched ratio-5 sets.
3. Re-matched sets: for each positive, 5 negatives from the 722 negative locations
   that already have embeddings, with the same point LULC and the closest
   ``nb_built`` (seeded, without replacement). Rerun the B0 probe on them.

    python -m lsi_vlm.stage_b.b0_context_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import roc_auc_score

from lsi_vlm.stage_b import b0_probe as bp
from lsi_vlm.stats import bootstrap_auc_ci

REPO = Path(__file__).resolve().parents[2]
LULC = REPO / "final_maps" / "sonker_17" / "S17_16_LULC_classes.tif"
HALF = 112
BUILTUP = 3


def neighbourhood_built(points: pd.DataFrame, lulc_path: Path = LULC, half: int = HALF) -> np.ndarray:
    with rasterio.open(lulc_path) as src:
        lu = src.read(1)
        out = []
        for p in points.itertuples():
            r, c = src.index(p.x, p.y)
            w = lu[max(r - half, 0): r + half, max(c - half, 0): c + half]
            v = w[w > 0]
            out.append(float((v == BUILTUP).mean()) if v.size else np.nan)
    return np.asarray(out)


def rematch(pos: pd.DataFrame, negpool: pd.DataFrame, ratio: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    picks = []
    for p in pos.sample(frac=1, random_state=seed).itertuples():
        cand = negpool[(negpool.lulc == p.lulc) & ~negpool.point_id.isin(used)].copy()
        cand["d"] = (cand.nb_built - p.nb_built).abs() + rng.uniform(0, 1e-6, len(cand))
        ch = cand.nsmallest(ratio, "d")
        used |= set(ch.point_id)
        picks.append(ch.drop(columns="d"))
    return pd.concat([pos, *picks], ignore_index=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(REPO / "outputs_vlm" / "stage_b" / "b0_context_check.md"))
    args = ap.parse_args(argv)
    sets = pd.read_csv(REPO / "data" / "benchmark_points" / "b0_point_sets.csv")
    uniq = sets.drop_duplicates("point_id").reset_index(drop=True)
    uniq["nb_built"] = neighbourhood_built(uniq)
    nb = dict(zip(uniq.point_id, uniq.nb_built))
    emb = {n: dict(zip(z["point_id"], z["embedding"])) for n in ("prithvi", "clay")
           for z in [np.load(REPO / "outputs_vlm" / "stage_b" / f"embeddings_{n}.npz", allow_pickle=True)]}

    rows = []
    matched = sets[(sets.design == "matched") & (sets.ratio == 5)]
    for s in range(3):
        g = matched[matched.seed == s]
        rows.append({"design": "matched (B0)", "subset": "all_22", "seed": s,
                     "nb_rule_auc": roc_auc_score(g.target, g.point_id.map(nb)),
                     "nb_gap": g[g.target == 1].point_id.map(nb).mean() - g[g.target == 0].point_id.map(nb).mean()})
    pos_all, negpool = uniq[uniq.target == 1], uniq[uniq.target == 0]
    for subset, pos in (("all_22", pos_all), ("le_5km", pos_all[pos_all.location_accuracy_m <= 5000])):
        for s in range(3):
            g = rematch(pos, negpool, 5, s)
            y, xy = g.target.to_numpy(), g[["x", "y"]].to_numpy(float)
            row = {"design": "rematched (LULC + nb_built)", "subset": subset, "seed": s,
                   "nb_rule_auc": roc_auc_score(y, g.nb_built),
                   "nb_gap": g[y == 1].nb_built.mean() - g[y == 0].nb_built.mean()}
            for n in ("prithvi", "clay"):
                e = np.stack([emb[n][pid] for pid in g.point_id])
                prob = bp.loocv_probe(e, y, xy, 1000.0, 10, 1.0)
                _, lo, hi = bootstrap_auc_ci(y, prob, n_boot=2000)
                row[f"{n}_auc"], row[f"{n}_ci"] = roc_auc_score(y, prob), [lo, hi]
            rows.append(row)
    df = pd.DataFrame(rows)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, list):
            return f"[{v[0]:.2f}, {v[1]:.2f}]"
        return str(v)

    lines = ["# B0 post-hoc confound check: urban context at chip scale", "",
             "**Not pre-registered.** B0 matched negatives on land cover at the point; chips span "
             "~6.7 km. `nb_built` = Build-up share of the 224 x 224 px window (LULC class raster).", "",
             "| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.to_dict("records"):
        lines.append("| " + " | ".join(fmt(r.get(c)) if r.get(c) is not None and r.get(c) == r.get(c) else "" for c in df.columns) + " |")
    lines += ["", "Reading: on the B0 matched sets, `nb_built` alone (an unfitted rule, like the built-up "
              "rule) scores higher than either probe, so the B0 GO can be explained by urban context. "
              "After re-matching on `nb_built` (gap not fully closed: the negative pool is thin in very "
              "built-up surroundings), the probes fall to CIs that include 0.5."]
    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
