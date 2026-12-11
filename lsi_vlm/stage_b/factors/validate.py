"""Validate a B4 stack against the Aizawl reference stack (``aizawl_stack.tif``).

The reference holds six continuous bands and fifteen class bands (Sonker
reclassifications). A rebuilt continuous band is compared with Pearson and
Spearman correlation where the reference is continuous, and with Spearman
against the ordinal class code otherwise (the sign depends on how classes were
numbered, so |rho| is what matters). Categorical bands use Cramer's V; the
built-up fraction is scored by AUC against ``lulc_class == 3``.

    python -m lsi_vlm.stage_b.factors.validate --stack outputs_vlm/stage_b/b4_stack_aizawl.tif \
        --reference outputs_vlm/aizawl_stack.tif --out outputs_vlm/stage_b/b4_validation.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

# new band -> (reference band, method). "pearson" also reports Spearman.
PAIRS: dict[str, tuple[str, str]] = {
    "elevation_m": ("elevation_m", "pearson"),
    "slope_deg": ("slope_dem_deg", "pearson"),
    "rainfall_mm": ("rainfall_mm", "pearson"),
    "tri": ("tri_class", "spearman"),
    "twi": ("twi_class", "spearman"),
    "spi": ("spi_class", "spearman"),
    "sti": ("sti_class", "spearman"),
    "dist_drainage_m": ("drainage_dist_class", "spearman"),
    "dist_faults_m": ("faults_dist_class", "spearman"),
    "dist_roads_m": ("roads_dist_class", "spearman"),
    "eq_density": ("earthquake_class", "spearman"),
    "ndvi": ("ndvi_class", "spearman"),
    "soil_clay_pct": ("soil_class", "spearman"),
    "geology_glim_class": ("geology_class", "cramers_v"),
    "lulc_frac_built": ("lulc_class", "auc_built"),
}
# Pass bars for the report (|rho|, V or AUC). Below the bar is flagged, not failed:
# a class band with one class (geology, roads) cannot correlate with anything.
BARS = {"pearson": 0.9, "spearman": 0.3, "cramers_v": 0.3, "auc_built": 0.8}
BUILTUP_CLASS = 3


def cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    table = pd.crosstab(a, b).to_numpy()
    if min(table.shape) < 2:
        return float("nan")
    chi2 = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def sample(stack: Path, reference: Path, n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    with rasterio.open(stack) as s, rasterio.open(reference) as r:
        if (s.crs, s.transform, s.shape) != (r.crs, r.transform, r.shape):
            raise ValueError("stack and reference grids differ; build with --like <reference>")
        new = {d: s.read(i + 1) for i, d in enumerate(s.descriptions)}
        ref = {d: r.read(i + 1).astype(np.float64) for i, d in enumerate(r.descriptions)}
        ref_nodata = r.nodata
    rng = np.random.default_rng(seed)
    idx = rng.choice(next(iter(new.values())).size, size=min(n, next(iter(new.values())).size),
                     replace=False)
    nd = pd.DataFrame({k: v.ravel()[idx] for k, v in new.items()})
    rd = pd.DataFrame({k: v.ravel()[idx] for k, v in ref.items()})
    if ref_nodata is not None:
        rd = rd.mask(rd == ref_nodata)
    return nd, rd


def validate(stack: Path, reference: Path, n: int = 200_000, seed: int = 0) -> list[dict]:
    nd, rd = sample(stack, reference, n, seed)
    rows = []
    for band, (ref_band, method) in PAIRS.items():
        if band not in nd or ref_band not in rd:
            rows.append({"band": band, "reference": ref_band, "method": method, "status": "missing"})
            continue
        ok = nd[band].notna() & rd[ref_band].notna()
        a, b = nd.loc[ok, band].to_numpy(), rd.loc[ok, ref_band].to_numpy()
        row = {"band": band, "reference": ref_band, "method": method, "n": int(ok.sum()),
               "ref_unique": int(np.unique(b).size)}
        if row["ref_unique"] < 2 or np.unique(a).size < 2:
            row.update(value=float("nan"), status="undefined (constant band)")
        elif method == "pearson":
            row.update(value=float(pearsonr(a, b)[0]), spearman=float(spearmanr(a, b)[0]))
        elif method == "spearman":
            row.update(value=float(spearmanr(a, b)[0]))
        elif method == "cramers_v":
            row.update(value=cramers_v(a.astype(int), b.astype(int)))
        elif method == "auc_built":
            row.update(value=float(roc_auc_score((b == BUILTUP_CLASS).astype(int), a)))
        if "status" not in row:
            score = abs(row["value"]) if method != "auc_built" else row["value"]
            row["status"] = "ok" if score >= BARS[method] else "below bar (check)"
        rows.append(row)
    return rows


def render(rows: list[dict], stack: Path, reference: Path) -> str:
    lines = ["# B4 validation against the Aizawl stack", "",
             f"Stack: `{stack}`  ", f"Reference: `{reference}`", "",
             "| New band | Reference | Method | Value | Spearman | n | Ref classes | Status |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r.get("value")
        vs = f"{v:.3f}" if isinstance(v, float) and np.isfinite(v) else "-"
        sp = f"{r['spearman']:.3f}" if "spearman" in r else ""
        lines.append(f"| {r['band']} | {r['reference']} | {r['method']} | {vs} | {sp} | "
                     f"{r.get('n', '')} | {r.get('ref_unique', '')} | {r['status']} |")
    lines += ["", f"Bars: {BARS}. Class-band comparisons use |rho| (class numbering "
              "direction varies). Constant reference bands (e.g. one geology or road class) "
              "cannot be validated this way and are reported as undefined."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate a B4 stack against aizawl_stack.tif")
    p.add_argument("--stack", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=200_000)
    args = p.parse_args(argv)
    rows = validate(Path(args.stack), Path(args.reference), args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows, Path(args.stack), Path(args.reference)), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(render(rows, Path(args.stack), Path(args.reference)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
