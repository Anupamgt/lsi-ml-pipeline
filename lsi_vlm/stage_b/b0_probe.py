"""B0 go/no-go probe: do frozen EO-encoder embeddings carry susceptibility signal?

For every B0 point set (design x ratio x seed) and subset, run the clean
benchmark's buffered LOOCV (1 km) with:

(a) embedding -> StandardScaler -> PCA (<= 10, fit inside each fold) -> L2 LR;
(b) RF on fold-wise FR, with and without the per-fold PCA dims appended.

Only the matched design counts for the decision (VLM_KICKOFF.md §6 B0). The
decision rule lives in ``configs/vlm_stage_b.yaml`` and is printed above the
results.

    python -m lsi_vlm.stage_b.b0_probe
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from lsi_vlm import clean_benchmark as cb
from lsi_vlm.stats import bootstrap_auc_ci, permutation_auc_pvalue

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
BUILTUP = 3


@dataclass
class ProbeRow:
    encoder: str
    method: str  # probe_lr | rf_fr | rf_fr_plus_emb | builtup_rule
    design: str
    ratio: int
    subset: str
    seed_aucs: list[float]
    auc_mean: float
    auc_sd: float
    ci_median_seed: list[float]
    p_median_seed: float
    n_pos: int
    n_neg: int


def train_mask(xy: np.ndarray, i: int, radius: float) -> np.ndarray:
    return np.linalg.norm(xy - xy[i], axis=1) > radius


def fold_pca(emb_train: np.ndarray, emb_test: np.ndarray, max_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Scaler + PCA fit on the training fold only; returns (train, test) components."""
    scaler = StandardScaler().fit(emb_train)
    k = int(min(max_k, emb_train.shape[0] - 1, emb_train.shape[1]))
    pca = PCA(n_components=k, random_state=0).fit(scaler.transform(emb_train))
    return pca.transform(scaler.transform(emb_train)), pca.transform(scaler.transform(emb_test))


def loocv_probe(emb: np.ndarray, y: np.ndarray, xy: np.ndarray, radius: float,
                max_k: int, c: float) -> np.ndarray:
    prob = np.full(len(y), np.nan)
    for i in range(len(y)):
        tr = train_mask(xy, i, radius)
        if len(np.unique(y[tr])) < 2:
            continue
        ztr, zte = fold_pca(emb[tr], emb[i:i + 1], max_k)
        model = LogisticRegression(C=c, max_iter=5000).fit(ztr, y[tr])
        prob[i] = model.predict_proba(zte)[0, 1]
    return prob


def loocv_rf_fr(codes: pd.DataFrame, y: np.ndarray, xy: np.ndarray, fr_table: pd.DataFrame,
                specs, rf_params: dict[str, Any], radius: float,
                emb: np.ndarray | None = None, max_k: int = 10) -> np.ndarray:
    """Fold-wise FR RF (as in the clean benchmark), optionally plus fold PCA dims."""
    keys = [s.fr_table_key for s in specs]
    cols = [s.column for s in specs]
    prob = np.full(len(y), np.nan)
    for i in range(len(y)):
        tr = np.where(train_mask(xy, i, radius))[0]
        if len(np.unique(y[tr])) < 2:
            continue
        fr_maps = cb.compute_fold_fr(codes.iloc[tr[y[tr] == 1]], fr_table, factor_columns=keys)
        xtr = cb.map_codes_to_fr(codes.iloc[tr], fr_maps, specs)[cols].to_numpy(float)
        xte = cb.map_codes_to_fr(codes.iloc[i:i + 1], fr_maps, specs)[cols].to_numpy(float)
        if emb is not None:
            ztr, zte = fold_pca(emb[tr], emb[i:i + 1], max_k)
            xtr, xte = np.hstack([xtr, ztr]), np.hstack([xte, zte])
        model = RandomForestClassifier(**rf_params).fit(xtr, y[tr])
        prob[i] = model.predict_proba(xte)[0, 1]
    return prob


def summarise(encoder: str, method: str, design: str, ratio: int, subset: str,
              runs: list[tuple[np.ndarray, np.ndarray]], n_boot: int, n_perm: int) -> ProbeRow:
    aucs = [float(roc_auc_score(y[~np.isnan(p)], p[~np.isnan(p)])) for y, p in runs]
    med = int(np.argsort(aucs)[len(aucs) // 2])
    y, p = runs[med]
    ok = ~np.isnan(p)
    _, lo, hi = bootstrap_auc_ci(y[ok], p[ok], n_boot=n_boot)
    pval = permutation_auc_pvalue(y[ok], p[ok], n_perm=n_perm)
    return ProbeRow(encoder, method, design, ratio, subset, [round(a, 4) for a in aucs],
                    float(np.mean(aucs)), float(np.std(aucs)), [lo, hi], float(pval),
                    int((y == 1).sum()), int((y == 0).sum()))


def decide(rows: list[ProbeRow], rule: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Apply the pre-registered rule per encoder on the primary matched cell."""
    prim = rule["primary"]
    out: dict[str, dict[str, Any]] = {}
    for enc in sorted({r.encoder for r in rows if r.encoder != "-"}):
        def cell(method: str) -> ProbeRow | None:
            return next((r for r in rows if r.encoder in (enc, "-") and r.method == method
                         and r.design == prim["design"] and r.ratio == prim["ratio"]
                         and r.subset == prim["subset"]), None)

        probe, base, plus = cell("probe_lr"), cell("rf_fr"), cell("rf_fr_plus_emb")
        gains = ([a - b for a, b in zip(plus.seed_aucs, base.seed_aucs)]
                 if plus is not None and base is not None else [])
        rf_gain_all = bool(gains) and all(g >= rule["go_rf_gain"] for g in gains)
        auc = probe.auc_mean if probe else float("nan")
        if (probe and auc >= rule["go_auc"] and probe.ci_median_seed[0] > 0.5) or rf_gain_all:
            verdict = "GO"
        elif probe and auc >= rule["weak_auc"]:
            verdict = "WEAK (go; B1 weights the factor branch over imagery)"
        else:
            verdict = "NO-GO"
        out[enc] = {"verdict": verdict, "probe_auc": auc,
                    "probe_ci": probe.ci_median_seed if probe else None,
                    "rf_gain_per_seed": [round(g, 4) for g in gains]}
    return out


def run(config: Path) -> tuple[list[ProbeRow], dict[str, Any]]:
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))["b0"]
    ccfg = cb.load_clean_config(REPO / cfg["clean_benchmark_config"])
    study = cb.apply_study_config(cb.load_study_config(ccfg.study_config, repo_root=REPO))
    import lsi_pipeline.feature_registry as reg

    specs = tuple(reg.FEATURE_SPECS)
    fr_table = cb.load_fr_table(study.fr_table)
    rf_params = dict(cb.model_params_pair(ccfg)["rf"][1])
    rf_params["n_estimators"] = int(cfg["rf_n_estimators"])
    sets = pd.read_csv(REPO / cfg["point_sets"])
    embs: dict[str, dict[str, np.ndarray]] = {}
    for name, path in cfg["embeddings"].items():
        if (REPO / path).exists():
            z = np.load(REPO / path, allow_pickle=True)
            embs[name] = dict(zip(z["point_id"], z["embedding"]))
    if not embs:
        raise FileNotFoundError("no embeddings found; run the Kaggle B0 kernel first")

    uniq = sets.drop_duplicates("point_id").reset_index(drop=True)
    codes_all = cb.sample_class_codes(uniq.x.to_numpy(), uniq.y.to_numpy(), specs)
    codes_by_id = {pid: codes_all.iloc[i] for i, pid in enumerate(uniq.point_id)}

    radius, max_k, c = float(cfg["buffer_radius_m"]), int(cfg["pca_max_components"]), float(cfg["lr_c"])
    rows: list[ProbeRow] = []
    groups = sets.groupby(["design", "ratio"])
    for (design, ratio), g in groups:
        for subset, max_m in cfg["subsets"].items():
            keep = lambda s: s[(s.target == 0) | (s.location_accuracy_m <= max_m)] if max_m else s
            per_seed = [keep(gs).reset_index(drop=True) for _, gs in g.groupby("seed")]
            ys = [s.target.to_numpy() for s in per_seed]
            xys = [s[["x", "y"]].to_numpy(float) for s in per_seed]
            rule = [(y, (s.lulc.to_numpy() == BUILTUP).astype(float)) for y, s in zip(ys, per_seed)]
            rows.append(summarise("-", "builtup_rule", design, ratio, subset, rule, cfg["n_boot"], cfg["n_perm"]))
            for enc, table in embs.items():
                em = [np.stack([table[pid] for pid in s.point_id]) for s in per_seed]
                runs = [(y, loocv_probe(e, y, xy, radius, max_k, c)) for y, xy, e in zip(ys, xys, em)]
                rows.append(summarise(enc, "probe_lr", design, ratio, subset, runs, cfg["n_boot"], cfg["n_perm"]))
                logger.info("%s probe %s r%d %s: %.3f", enc, design, ratio, subset, rows[-1].auc_mean)
            if design in cfg["rf_designs"] and ratio in cfg["rf_ratios"]:
                codes = [pd.DataFrame([codes_by_id[pid] for pid in s.point_id]).reset_index(drop=True)
                         for s in per_seed]
                base = [(y, loocv_rf_fr(cd, y, xy, fr_table, specs, rf_params, radius))
                        for y, xy, cd in zip(ys, xys, codes)]
                rows.append(summarise("-", "rf_fr", design, ratio, subset, base, cfg["n_boot"], cfg["n_perm"]))
                for enc, table in embs.items():
                    em = [np.stack([table[pid] for pid in s.point_id]) for s in per_seed]
                    plus = [(y, loocv_rf_fr(cd, y, xy, fr_table, specs, rf_params, radius, e, max_k))
                            for y, xy, cd, e in zip(ys, xys, codes, em)]
                    rows.append(summarise(enc, "rf_fr_plus_emb", design, ratio, subset, plus,
                                          cfg["n_boot"], cfg["n_perm"]))
                    logger.info("%s rf+emb %s r%d %s: %.3f", enc, design, ratio, subset, rows[-1].auc_mean)
    return rows, cfg


def render(rows: list[ProbeRow], cfg: dict[str, Any], verdicts: dict[str, Any]) -> str:
    rule = cfg["decision"]
    prim = rule["primary"]
    lines = [
        "# B0 frozen-encoder probe (Aizawl)", "",
        "## Pre-registered decision rule", "",
        f"Primary cell: design `{prim['design']}` (LULC-matched), ratio {prim['ratio']}, subset `{prim['subset']}`, "
        "mean over seeds 0-2. Only the matched track counts.", "",
        f"- **GO**: probe AUC >= {rule['go_auc']} with median-seed bootstrap CI lower bound > 0.5, "
        f"or RF + embedding PCs beats RF on fold-wise FR by >= {rule['go_rf_gain']} on every seed.",
        f"- **WEAK**: {rule['weak_auc']} <= probe AUC < {rule['go_auc']} (go; B1 weights the factor branch).",
        f"- **NO-GO**: otherwise (about 0.5). Stop and discuss before B1.", "",
        "## Verdict", "",
    ]
    for enc, v in verdicts.items():
        lines.append(f"- **{enc}: {v['verdict']}**. Probe AUC {v['probe_auc']:.3f}, "
                     f"CI {v['probe_ci']}, RF gain per seed {v['rf_gain_per_seed']}")
    lines += ["", "## Results", "",
              "| Encoder | Method | Design | Ratio | Subset | AUC mean ± sd | Seeds | Median-seed 95% CI | p | n pos/neg |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r.design != "matched", r.ratio, r.subset, r.method, r.encoder)):
        lines.append(f"| {r.encoder} | {r.method} | {r.design} | {r.ratio} | {r.subset} | "
                     f"{r.auc_mean:.3f} ± {r.auc_sd:.3f} | {r.seed_aucs} | "
                     f"[{r.ci_median_seed[0]:.2f}, {r.ci_median_seed[1]:.2f}] | {r.p_median_seed:.3f} | "
                     f"{r.n_pos}/{r.n_neg} |")
    lines += ["", "Buffered LOOCV (1 km); PCA and scaler fit inside each fold. `le_5km` keeps "
              "positives with location accuracy <= 5 km and all negatives of the set. "
              "`region` = unmatched hull + 5 km negatives (reported-event control track; "
              "expect high AUC from towns)."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="B0 frozen-encoder probe")
    p.add_argument("--config", default="configs/vlm_stage_b.yaml")
    args = p.parse_args(argv)
    rows, cfg = run(REPO / args.config)
    verdicts = decide(rows, cfg["decision"])
    md = render(rows, cfg, verdicts)
    (REPO / cfg["output_md"]).parent.mkdir(parents=True, exist_ok=True)
    (REPO / cfg["output_md"]).write_text(md, encoding="utf-8")
    (REPO / cfg["output_json"]).write_text(
        json.dumps({"rows": [asdict(r) for r in rows], "verdicts": verdicts}, indent=2),
        encoding="utf-8")
    logger.info("Verdicts: %s", {k: v["verdict"] for k, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
