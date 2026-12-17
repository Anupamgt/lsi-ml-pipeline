"""Is the ISRO-trained model learning landslide conditions, or memorising where landslides are?

Four tests on the same data, factors and models as ``isro_trained`` (default: the 17 factors
plus aspect, curvature and local relief):

1. Label shuffle (null): "landslides" are random state cells; 10 km block CV should give ~0.5.
2. Distance decay: train on 2023, score 2014+2017 landslides binned by distance to the nearest
   training landslide. Memorisation shows as AUC falling towards 0.5 far from training data.
3. Location-only models: RF/XGB on x, y alone, and on the four smooth regional factors
   (gravity, earthquake, rainfall, fault distance). If these match the full model, the model
   is mostly learning *where*, not *why*.
4. Block-size sweep: block CV with 2-50 km blocks for the full model and the x, y model.
   Real skill levels off as blocks grow; memorised location keeps falling.

    python -m uttarakhand.robustness                 # all four tests
    python -m uttarakhand.robustness --tests 1 2     # a subset
    python -m uttarakhand.robustness --add           # 17 factors only

Writes ``outputs_uttarakhand/robustness/*.csv`` and
``results/uttarakhand/model_improvement/robustness.md``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from uttarakhand import isro_trained as it
from uttarakhand import paths
from uttarakhand.fr import auc
from uttarakhand.scar_transfer import models

DEM4 = ["aspect", "plan_curv", "profile_curv", "local_relief"]
SMOOTH = ["gravity", "earthquake", "rainfall", "faults_dist"]
OUT = paths.OUT / "robustness"
MD = paths.RESULTS / "model_improvement" / "robustness.md"
DIST_BINS = [250, 1000, 5000, 10000, np.inf]
BLOCKS_KM = [2, 5, 10, 25, 50]
N_SHUFFLE = 3


# ----------------------------------------------------------------------------- fitters
class SubsetFit:
    """ML models on a subset of FR features (no FR sum, no no-fit rules)."""

    def __init__(self, keys, bg, pos, scheme, rng):
        self.keys = keys
        self.lut = it.fr_lut(bg, pos, scheme)
        neg = it.negatives(bg, pos, rng)
        X = np.r_[self.X(pos), self.X(neg)]
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.ml = {k: m.fit(X, y) for k, m in models().items() if k != "lr"}

    def X(self, df):
        return np.column_stack([df[k].map(self.lut[k]).fillna(0.0).values for k in self.keys])

    def scores(self, df):
        X = self.X(df)
        return {k.upper(): m.predict_proba(X)[:, 1] for k, m in self.ml.items()}


class CoordFit:
    """RF/XGB on the coordinates only."""

    def __init__(self, bg, pos, scheme, rng):
        neg = it.negatives(bg, pos, rng)
        X = np.r_[pos[["x", "y"]].values, neg[["x", "y"]].values]
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.ml = {k: m.fit(X, y) for k, m in models().items() if k != "lr"}

    def scores(self, df):
        return {k.upper(): m.predict_proba(df[["x", "y"]].values)[:, 1] for k, m in self.ml.items()}


def full_fit(bg, pos, scheme, rng):
    return it.Fit(bg, pos, scheme, rng)


def rows_for(fit, pos, bg, **meta):
    st, sb = fit.scores(pos), fit.scores(bg)
    return [dict(meta, model=k, n=len(pos), auc=round(auc(st[k], sb[k]), 3)) for k in st]


def block_cv(bg, pos, scheme, fitter, block_m, rng, **meta):
    def block(df):
        return np.floor(df.x / block_m).astype(np.int64) * 100003 + np.floor(df.y / block_m).astype(np.int64)
    ub = np.unique(np.r_[block(bg), block(pos)])
    fold_of = dict(zip(ub, rng.permutation(len(ub)) % it.N_FOLDS))
    bf, pf = block(bg).map(fold_of).values, block(pos).map(fold_of).values
    rows = []
    for k in range(it.N_FOLDS):
        if (pf == k).sum() == 0 or (bf == k).sum() == 0:
            continue
        fit = fitter(bg[bf != k], pos[pf != k], scheme, rng)
        rows += rows_for(fit, pos[pf == k], bg[bf == k], fold=k + 1, **meta)
    return rows


def mean_auc(rows):
    df = pd.DataFrame(rows)
    keys = [c for c in df.columns if c not in ("fold", "n", "auc")]
    return (df.groupby(keys, sort=False).agg(n=("n", "sum"), auc=("auc", "mean"), auc_sd=("auc", "std"))
              .round(3).reset_index())


# ----------------------------------------------------------------------------- tests
def test_shuffle(bg, isro, scheme):
    rows = []
    for rep in range(N_SHUFFLE):
        rng = np.random.default_rng(1000 + rep)
        idx = rng.choice(len(bg), len(isro), replace=False)
        fake = bg.iloc[idx].reset_index(drop=True)
        rest = bg.drop(bg.index[idx]).reset_index(drop=True)
        rows += block_cv(rest, fake, scheme, full_fit, it.BLOCK_M, rng, test="1 shuffle", repeat=rep + 1)
        print(f"  shuffle repeat {rep + 1} done", flush=True)
    out = mean_auc(rows)
    return out.groupby(["test", "model"], sort=False).agg(auc=("auc", "mean"), auc_sd=("auc", "std")).round(3).reset_index()


def test_distance(bg, isro, scheme):
    rng = np.random.default_rng(it.SEED)
    tr, te = isro[isro.year == 2023], isro[isro.year < 2023]
    te = it.drop_near(te, tr)
    tree = cKDTree(tr[["x", "y"]].values)
    d, _ = tree.query(te[["x", "y"]].values)
    db, _ = tree.query(bg[["x", "y"]].values)
    fit = it.Fit(bg, tr, scheme, rng)
    sb = fit.scores(bg)
    st = fit.scores(te)
    rows = []
    lo = 0.0
    for hi in DIST_BINS:
        m = (d > lo) & (d <= hi)
        lab = f"{lo / 1000:g}-{hi / 1000:g} km" if np.isfinite(hi) else f"> {lo / 1000:g} km"
        mb = (db > lo) & (db <= hi)
        for k in st:
            if m.sum() >= 10:
                rows.append(dict(test="2 distance", bin=lab, model=k, n=int(m.sum()),
                                 auc=round(auc(st[k][m], sb[k]), 3),
                                 auc_same_dist_bg=round(auc(st[k][m], sb[k][mb]), 3)))
        lo = hi
    return pd.DataFrame(rows)


def test_location(bg, isro, scheme):
    rows = []
    for name, fitter in (("full model", full_fit),
                         ("x, y only", CoordFit),
                         ("4 smooth regional factors", lambda b, p, s, r: SubsetFit(SMOOTH, b, p, s, r)),
                         ("all but the 4 smooth factors",
                          lambda b, p, s, r: SubsetFit([k for k in it.KEYS if k not in SMOOTH], b, p, s, r))):
        rng = np.random.default_rng(it.SEED)
        rows += block_cv(bg, isro, scheme, fitter, it.BLOCK_M, rng, test="3 location", features=name)
        # back-in-time split too
        tr, te = isro[isro.year == 2023], it.drop_near(isro[isro.year < 2023], isro[isro.year == 2023])
        fit = fitter(bg, tr, scheme, rng)
        rows += rows_for(fit, te, bg, test="3 location (back in time)", features=name, fold=0)
        print(f"  location: {name} done", flush=True)
    out = mean_auc(rows)
    return out[~out.model.str.startswith("No fit")]


def test_blocks(bg, isro, scheme):
    rows = []
    for km in BLOCKS_KM:
        for name, fitter in (("full model", full_fit), ("x, y only", CoordFit)):
            rng = np.random.default_rng(it.SEED)
            rows += block_cv(bg, isro, scheme, fitter, km * 1000.0, rng, test="4 blocks",
                             block_km=km, features=name)
        print(f"  blocks {km} km done", flush=True)
    out = mean_auc(rows)
    return out[~out.model.str.startswith("No fit")]


# ----------------------------------------------------------------------------- report
def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    fmt = lambda v: "–" if isinstance(v, float) and np.isnan(v) else (
        f"{v:.3f}" if isinstance(v, float) and not float(v).is_integer() else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def report(res: dict[str, pd.DataFrame], factors: str) -> None:
    md = ["# Robustness tests: is the model memorising landslide locations?", "",
          f"ISRO-trained models, {factors}. Generated by `python -m uttarakhand.robustness`.", ""]
    if "1" in res:
        md += ["## 1. Label shuffle (random cells as 'landslides', 10 km block CV)", "",
               f"Mean of {N_SHUFFLE} repeats; should be about 0.50.", "",
               md_table(res["1"]), ""]
    if "2" in res:
        r2 = res["2"][~res["2"].model.str.startswith("No fit")]
        n = r2.groupby("bin", sort=False).n.first()
        md += ["## 2. AUC by distance to the nearest training landslide", "",
               "Trained on 2023, tested on 2014+2017 (> 250 m from training).", ""]
        for col, what in (("auc", "Background: all state cells."),
                          ("auc_same_dist_bg", "Background: only state cells at the same distance from "
                                               "the training landslides (controls for region).")):
            w = r2.pivot_table(index=["bin"], columns="model", values=col, sort=False)
            md += [what, "", md_table(w.assign(n=n).reset_index()), ""]
    if "3" in res:
        w = res["3"].pivot_table(index="features", columns=["test", "model"], values="auc", sort=False)
        w.columns = [f"{t.replace('3 location', '').strip(' ()') or '10 km blocks'}: {m}" for t, m in w.columns]
        md += ["## 3. What do location-only models score?", "",
               md_table(w.reset_index()), ""]
    if "4" in res:
        w = res["4"].pivot_table(index="block_km", columns=["features", "model"], values="auc", sort=False)
        w.columns = [f"{f}: {m}" for f, m in w.columns]
        md += ["## 4. Block-size sweep (5-fold block CV)", "",
               md_table(w.reset_index()), ""]
    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main(tests: list[str], add: bool) -> None:
    if add:
        it.add_factors(DEM4)
    OUT.mkdir(parents=True, exist_ok=True)
    scheme = it.load_scheme()
    bg, isro = it.background(), it.isro_points()
    funcs = {"1": test_shuffle, "2": test_distance, "3": test_location, "4": test_blocks}
    res = {}
    for t in tests:
        t0 = time.time()
        print(f"test {t} ...", flush=True)
        res[t] = funcs[t](bg, isro, scheme)
        res[t].to_csv(OUT / f"test{t}.csv", index=False)
        print(res[t].to_string(index=False))
        print(f"test {t}: {time.time() - t0:.0f} s", flush=True)
    for t in "1234":
        if t not in res and (OUT / f"test{t}.csv").exists():
            res[t] = pd.read_csv(OUT / f"test{t}.csv")
    report(res, "17 factors + aspect, curvature, local relief (21)" if add else "17 factors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", default=["1", "2", "3", "4"], choices=["1", "2", "3", "4"])
    ap.add_argument("--add", action=argparse.BooleanOptionalAction, default=True,
                    help="include the 4 DEM factors (default); --no-add for the 17 factors only")
    a = ap.parse_args()
    main(a.tests, a.add)
