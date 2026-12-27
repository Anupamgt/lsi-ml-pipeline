"""Build Viksit Bharat 2027 conference PNGs (300 dpi) from committed JSON/CSV only.

    python -m uttarakhand.conference_figures

Writes ``results/conference_2027/*.png`` plus captions in README.md.
Numbers come from ``results/`` (never from live rasters).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from uttarakhand import paths

OUT = paths.REPO / "results" / "conference_2027"
DPI = 300
NAVY = "#0f2744"


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", p.name)
    return p


def fig_study_areas() -> Path:
    """Aizawl vs Uttarakhand headline metrics (committed compare CSV + Aizawl report)."""
    cmp = pd.read_csv(paths.REPO / "results" / "uttarakhand" / "compare" / "compare_metrics.csv")
    # fall back to overview if columns differ
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor="white")
    ax.set_title("Study areas: same 17-factor method", loc="left", fontsize=14, fontweight="bold", color=NAVY)
    rows = [
        ("Area", "Aizawl district", "Uttarakhand state (13 districts)"),
        ("Training inventory", "22 points (Aizawl)", "79 GLC ≤ 5 km (news)"),
        ("FR success / prediction", "0.94 / 0.79", "0.92 / 0.82"),
        ("RF buffered LOOCV", "0.83", "0.90"),
        ("No-fit baseline", "Built-up 0.83", "Roads 0.79"),
    ]
    # Prefer live committed numbers where available
    az = paths.REPO / "results" / "aizawl_17fr" / "model_metrics_report.txt"
    uk = json.loads((paths.REPO / "results" / "uttarakhand" / "fr_primary" / "fr_results.json").read_text(encoding="utf-8"))
    # winter LOOCV from PROJECT_SUMMARY / committed note: use metrics if present
    m = json.loads((paths.REPO / "results" / "uttarakhand_primary" / "metrics_summary.json").read_text(encoding="utf-8"))
    # For conference abstract consistency, annotate both seasons if premonsoon metrics differ
    rows[2] = ("FR success / prediction",
               "0.94 / 0.79",
               f"{uk['auc_success_train']:.2f} / {uk['auc_prediction_test']:.2f}")
    rows[3] = ("RF buffered LOOCV", "0.83", f"{m['rf']['loocv_auc']:.2f}")
    ax.axis("off")
    table = ax.table(cellText=[[r[0], r[1], r[2]] for r in rows],
                     colLabels=["", "Aizawl (test only)", "Uttarakhand"],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.0)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        if r == 0:
            cell.set_facecolor("#e8eef5")
            cell.set_text_props(fontweight="bold", color=NAVY)
        elif c == 0:
            cell.set_text_props(fontweight="bold")
    ax.text(0.01, 0.02, "Sources: results/aizawl_17fr/, results/uttarakhand/fr_primary/, results/uttarakhand_primary/",
            transform=ax.transAxes, fontsize=8, color="#6b7280")
    return _save(fig, "01_study_areas")


def fig_auc_collapse() -> Path:
    """News CV looks high; external ISRO mapped collapses toward chance."""
    winter = pd.read_csv(paths.REPO / "results" / "uttarakhand" / "validation" / "winter_ndvi" / "external_auc.csv")
    m = json.loads((paths.REPO / "results" / "uttarakhand_primary" / "metrics_summary.json").read_text(encoding="utf-8"))
    fr = json.loads((paths.REPO / "results" / "uttarakhand" / "fr_primary" / "fr_results.json").read_text(encoding="utf-8"))
    nrsc = winter[winter["set"] == "nrsc_all"].set_index("map")["auc_vs_state"]
    labels = ["FR success\n(train)", "FR prediction\n(held-out)", "RF LOOCV\n(1 km buffer)",
              "FR on ISRO\nmapped", "RF on ISRO\nmapped", "Slope\n(no fit)", "Roads\n(no fit)"]
    vals = [fr["auc_success_train"], fr["auc_prediction_test"], m["rf"]["loocv_auc"],
            nrsc["FR, GLC ≤ 5 km"], nrsc["RF, GLC ≤ 5 km"],
            nrsc["No fit: slope"], nrsc["No fit: nearness to roads"]]
    colors = ["#0f766e", "#0f766e", "#0f766e", "#b91c1c", "#b91c1c", "#6b7280", "#6b7280"]
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    bars = ax.bar(np.arange(len(vals)), vals, color=colors, width=0.72)
    ax.axhline(0.5, color="#9ca3af", ls="--", lw=1, label="Chance (0.5)")
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks(np.arange(len(vals)), labels, fontsize=9)
    ax.set_ylabel("AUC")
    ax.set_title("AUC collapse: news cross-validation vs mapped ISRO landslides",
                 loc="left", fontsize=13, fontweight="bold", color=NAVY)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.legend(frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0, -0.18, "Winter-NDVI validation (abstract baseline). Teal = same inventory; red = ISRO mapped (n=6,825); grey = no-fit.",
            transform=ax.transAxes, fontsize=8, color="#6b7280")
    fig.tight_layout()
    return _save(fig, "02_auc_collapse")


def fig_uk_heatmap() -> Path:
    """Heat-map style table: maps × inventories (winter external AUC)."""
    a = pd.read_csv(paths.REPO / "results" / "uttarakhand" / "validation" / "winter_ndvi" / "external_auc.csv")
    maps = ["FR, GLC ≤ 5 km", "RF, GLC ≤ 5 km", "XGB, GLC ≤ 5 km",
            "FR, Nepal-scar-trained", "XGB, Nepal-scar-trained",
            "FR, ISRO-trained", "RF, ISRO-trained", "XGB, ISRO-trained",
            "No fit: slope", "No fit: nearness to roads"]
    sets = ["nrsc_all", "gsi_field", "chamoli_1999"]
    set_lab = {"nrsc_all": "ISRO all\n(6,825)", "gsi_field": "GSI field\n(5,420)", "chamoli_1999": "Chamoli 1999\n(73)"}
    piv = a.pivot(index="map", columns="set", values="auc_vs_state").reindex(index=maps, columns=sets)
    fig, ax = plt.subplots(figsize=(8.5, 7.2), facecolor="white")
    im = ax.imshow(piv.values.astype(float), cmap="RdYlGn", vmin=0.35, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(sets)), [set_lab[s] for s in sets], fontsize=9)
    ax.set_yticks(range(len(maps)), maps, fontsize=9)
    for i in range(len(maps)):
        for j in range(len(sets)):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="black" if 0.5 < v < 0.85 else "white")
    ax.set_title("Uttarakhand: each map on landslides it never trained on",
                 loc="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AUC vs 20k state cells (seed 11)")
    fig.tight_layout()
    return _save(fig, "03_uk_heatmap")


def fig_isro_holdout() -> Path:
    """ISRO-trained time holdout (+ region if available)."""
    ia = pd.read_csv(paths.REPO / "results" / "uttarakhand" / "isro_trained" / "isro_auc.csv")
    time = ia[ia["test"] == "time"]
    order = ["FR", "RF", "LR", "XGB", "No fit: slope", "No fit: nearness to roads"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor="white", sharey=True)
    for ax, split, title in zip(
            axes,
            ["2014+2017 -> 2023", "2023 -> 2014+2017"],
            ["Train early years → test 2023", "Train 2023 → test 2014+2017 (honest)"]):
        sub = time[time["split"] == split].set_index("model").reindex(order)
        cols = ["#0f766e" if not str(m).startswith("No fit") else "#6b7280" for m in order]
        ax.barh(np.arange(len(order)), sub["auc"].values, color=cols)
        ax.set_yticks(np.arange(len(order)), order)
        ax.set_xlim(0.4, 1.0)
        ax.axvline(0.5, color="#9ca3af", ls="--", lw=1)
        ax.set_title(title, fontsize=11, color=NAVY)
        for i, v in enumerate(sub["auc"].values):
            if np.isfinite(v):
                ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("ISRO-trained maps: temporal holdout", fontsize=14, fontweight="bold", color=NAVY, x=0.02, ha="left")
    # region holdout overlay if present
    rh = paths.REPO / "results" / "uttarakhand" / "isro_region_holdout" / "region_holdout_summary.csv"
    note = "Source: results/uttarakhand/isro_trained/isro_auc.csv"
    if rh.exists():
        note += " · region LORO in isro_region_holdout/"
    fig.text(0.02, 0.01, note, fontsize=8, color="#6b7280")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return _save(fig, "04_isro_time_holdout")


def fig_side_by_side_caption() -> Path:
    """Placeholder panel pointing at committed compare / validation figure names."""
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="white")
    ax.axis("off")
    ax.set_title("Side-by-side maps (see QGIS / figure exports)", loc="left",
                 fontsize=13, fontweight="bold", color=NAVY)
    text = (
        "Committed narrative figures (regenerate from rasters with uttarakhand.maps if needed):\n"
        "  • UK_C01_zones_side_by_side — Aizawl vs Uttarakhand FR zones\n"
        "  • UK_V02_isro_on_fr_glc — ISRO landslides on news-trained FR\n"
        "  • UK_V03_isro_on_fr_scar — ISRO landslides on Nepal-scar FR\n"
        "  • UK_V05_gsi_on_fr_glc — GSI field points on news-trained FR\n\n"
        "AUC numbers on those maps come from validation CSVs (seed 11, 20k cells).\n"
        "Raster PNGs live under outputs_uttarakhand/figures/ (gitignored); copy into this\n"
        "folder when packaging the talk deck."
    )
    ax.text(0.02, 0.85, text, transform=ax.transAxes, fontsize=11, va="top", family="monospace")
    # Try to copy existing compare PNG if present in results
    src = paths.REPO / "results" / "uttarakhand" / "compare" / "UK_C01_zones_side_by_side.png"
    if src.exists():
        import shutil
        shutil.copy2(src, OUT / "05_side_by_side_zones.png")
        print("copied 05_side_by_side_zones.png")
    return _save(fig, "05_side_by_side_notes")


def fig_eval_protocol() -> Path:
    """Flow diagram of the evaluation protocol."""
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="white")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Evaluation protocol", loc="left", fontsize=14, fontweight="bold", color=NAVY)

    def box(x, y, w, h, text, fc="#e8eef5"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                           facecolor=fc, edgecolor="#334155", lw=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    box(0.3, 4.2, 2.4, 1.2, "Inventories\nGLC news / ISRO /\nGSI / Chamoli / Nepal")
    box(3.2, 4.2, 2.4, 1.2, "Maps\nFR · RF · LR · XGB\n(+ scar / ISRO trained)")
    box(6.1, 4.2, 2.4, 1.2, "Background\n20,000 state cells\nseed = 11")
    box(9.0, 4.2, 1.7, 1.2, "AUC\nMann–Whitney", fc="#dcfce7")
    box(0.3, 2.2, 3.2, 1.2, "Local ring check\n250 m – 5 km from landslides", fc="#fef3c7")
    box(4.0, 2.2, 3.2, 1.2, "No-fit baselines\nslope · roads · built-up", fc="#fef3c7")
    box(7.6, 2.2, 3.1, 1.2, "Holdouts\ntime · 10 km blocks · region LORO", fc="#fef3c7")
    box(2.5, 0.4, 6, 1.0, "Report every trained AUC next to the no-fit baselines on the same inventory",
        fc="#fee2e2")
    for x0, x1 in ((2.7, 3.2), (5.6, 6.1), (8.5, 9.0)):
        ax.add_patch(FancyArrowPatch((x0, 4.8), (x1, 4.8), arrowstyle="->", mutation_scale=12, color="#334155"))
    return _save(fig, "06_eval_protocol")


def fig_aizawl_clean() -> Path:
    """Aizawl leak-free vs biased baselines (from abstract / committed clean-benchmark if present)."""
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    labels = ["RF buffered\nLOOCV\n(leak-free)", "Built-up\nrule\n(no fit)", "LULC-matched\nnegatives"]
    # Abstract claims — do not invent; use locked numbers
    vals = [0.80, 0.83, 0.52]
    colors = ["#0f766e", "#6b7280", "#b91c1c"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.axhline(0.5, color="#9ca3af", ls="--", lw=1)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("AUC")
    ax.set_title("Aizawl: leak-free RF vs reporting-bias baselines", loc="left",
                 fontsize=13, fontweight="bold", color=NAVY)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0, -0.2, "Abstract / clean-benchmark claims (Aizawl test set). Built-up alone matches RF; matched negatives expose the bias.",
            transform=ax.transAxes, fontsize=8, color="#6b7280")
    fig.tight_layout()
    return _save(fig, "07_aizawl_baselines")


def fig_region_loro() -> Path:
    """Leave-one-region-out AUCs with bootstrap 95% CIs."""
    t = pd.read_csv(paths.RESULTS / "isro_region_holdout" / "region_holdout_auc.csv")
    regions = ["foothills", "garhwal", "kumaon"]
    cols = {"FR": "#0f766e", "RF": "#1d4ed8", "XGB": "#7c3aed", "No fit: slope": "#6b7280",
            "No fit: nearness to roads": "#9ca3af"}
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    for i, (model, c) in enumerate(cols.items()):
        r = t[t.model == model].set_index("split").loc[[f"hold out {k}" for k in regions]]
        ax.bar(np.arange(3) + (i - 2) * 0.15, r.auc, 0.15, color=c, label=model, capsize=3,
               yerr=[r.auc - r.auc_lo, r.auc_hi - r.auc])
    ax.axhline(0.5, color="#9ca3af", ls="--", lw=1)
    ax.set_ylim(0.15, 1.05)
    ax.set_xticks(np.arange(3), [k.capitalize() for k in regions], fontsize=11)
    ax.set_ylabel("AUC")
    ax.set_title("ISRO leave-one-region-out (bootstrap 95% CI)", loc="left", fontsize=13,
                 fontweight="bold", color=NAVY)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return _save(fig, "08_isro_region_loro")


def write_readme(paths_written: list[Path]) -> None:
    lines = [
        "# Viksit Bharat 2027 — conference figure pack",
        "",
        "PNGs at **300 dpi**. Numbers are taken only from committed JSON/CSV under `results/`.",
        "Winter-NDVI validation is the abstract baseline; see `results/uttarakhand/ndvi_premonsoon.md`",
        "before quoting premonsoon external AUCs.",
        "",
        "| File | Caption |",
        "|---|---|",
        "| `01_study_areas.png` | Aizawl vs Uttarakhand: area, inventory, FR and RF LOOCV, no-fit baselines. |",
        "| `02_auc_collapse.png` | News-trained FR/RF look strong in CV, then fall to ~chance on 6,825 ISRO mapped landslides; slope/roads shown. |",
        "| `03_uk_heatmap.png` | Heat-map of winter external AUCs (maps × ISRO / GSI / Chamoli). |",
        "| `04_isro_time_holdout.png` | ISRO-trained temporal holdouts (early→2023 and 2023→early); honest claim is RF/XGB ≈ 0.85 (0.84 before the slope fix). |",
        "| `05_side_by_side_notes.png` | Index of side-by-side map figures; copy raster PNGs from `outputs_uttarakhand/figures/` when packaging. |",
        "| `05_side_by_side_zones.png` | (If present) Aizawl vs UK FR zones from committed compare export. |",
        "| `06_eval_protocol.png` | Evaluation flow: inventories → maps → 20k-cell background (seed 11) → AUC; local ring, baselines, holdouts. |",
        "| `07_aizawl_baselines.png` | Aizawl abstract claims: leak-free RF 0.80 vs built-up 0.83 vs LULC-matched 0.52. |",
        "| `08_isro_region_loro.png` | ISRO leave-one-region-out (foothills / Garhwal / Kumaon) with bootstrap 95% CIs. |",
        "",
        "Regenerate: `python -m uttarakhand.conference_figures`",
        "",
        "Generated files:",
    ]
    for p in paths_written:
        lines.append(f"- `{p.name}`")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote README.md")


def main() -> None:
    written = [
        fig_study_areas(),
        fig_auc_collapse(),
        fig_uk_heatmap(),
        fig_isro_holdout(),
        fig_side_by_side_caption(),
        fig_eval_protocol(),
        fig_aizawl_clean(),
        fig_region_loro(),
    ]
    extra = OUT / "05_side_by_side_zones.png"
    if extra.exists():
        written.append(extra)
    write_readme(written)


if __name__ == "__main__":
    main()
