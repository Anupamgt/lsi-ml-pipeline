"""Compare the Uttarakhand LSI run with the original Aizawl (Mizoram) run.

    python -m uttarakhand.compare_aizawl

Reads only saved result files: the Aizawl 17-factor FR table/JSON, ML metrics and
clean benchmark from the main checkout, and the Uttarakhand curated results. Writes
CSVs, four figures and ``comparison.md`` to ``outputs_uttarakhand/compare/``.

Per-factor AUCs are computed the same way for both areas from the class tables:
positives are the landslide counts per class (all points), background is the class
area share, and each class is scored by its FR (fitted on the training split). They are
in-sample and a little optimistic, but like for like.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from uttarakhand import paths

MAIN = Path(r"C:\Users\sharm\lsi-ml-pipeline-1")
AZ_TABLE = MAIN / "data" / "fr_class_table_17factor.csv"
AZ_JSON = MAIN / "data" / "fr_results_17factor.json"
AZ_ML = MAIN / "results" / "aizawl_17fr" / "model_metrics_report.txt"
AZ_CLEAN = MAIN / "outputs_vlm" / "clean_benchmark" / "clean_benchmark.json"
AZ_ZONES = Path(r"C:\Users\sharm\LSI_btp_sikkim_replication\01_processed\lsi_fr_zones_5_30m.tif")
AZ_POINTS = MAIN / "final_maps" / "Aizawl_Points_UTM.gpkg"
AZ_BOUNDARY = MAIN / "final_maps" / "AIZWAL.shp"
AZ_CRS = "EPSG:32646"

RES = paths.REPO / "results" / "uttarakhand"
UK_TABLE = RES / "fr_primary" / "fr_class_table_17factor.csv"
UK_JSON = RES / "fr_primary" / "fr_results.json"
UK_METRICS = RES / "dashboard" / "metrics.csv"
UK_ZONES_CSV = RES / "fr_primary" / "zone_summary.csv"
UK_ZONES = paths.REPO / "outputs_uttarakhand" / "fr_primary" / "LSI_zones_5.tif"
UK_POINTS = paths.REPO / "outputs_uttarakhand" / "fr_primary" / "landslide_points.gpkg"
UK_BOUNDARY = paths.REPO / "outputs_uttarakhand" / "boundary" / "uttarakhand_boundary.gpkg"

OUT = paths.REPO / "outputs_uttarakhand" / "compare"
NAVY = "#1f3864"
AZ_COL, UK_COL = "#7c3aed", "#0f766e"
ZONE_COLORS = ["#1a9850", "#a6d96a", "#fee08b", "#fc8d59", "#d73027"]
ZONE_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
FACTOR_NAMES = {
    "rainfall": "Rainfall", "earthquake": "Earthquake", "slope": "Slope", "altitude": "Altitude",
    "drainage_dist": "Dist. drainage", "tri": "TRI", "geomorphology": "Geomorphology",
    "geology": "Geology", "soil": "Soil", "gravity": "Gravity", "faults_dist": "Dist. faults",
    "sti": "STI", "twi": "TWI", "spi": "SPI", "roads_dist": "Dist. roads", "lulc": "LULC", "ndvi": "NDVI",
}


# ----------------------------------------------------------------------------- tables
def class_auc(t: pd.DataFrame) -> float:
    """AUC of ranking by class FR: landslide class counts vs class area shares."""
    p = t["N_i_all"].to_numpy(float)
    q = t["area_pct"].to_numpy(float)
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    p, q, s = p / p.sum(), q / q.sum(), t["FR"].to_numpy(float)
    gt = (s[:, None] > s[None, :]).astype(float) + 0.5 * (s[:, None] == s[None, :])
    return float(p @ gt @ q)


def factor_table(az: pd.DataFrame, uk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in uk["factor"].unique():
        row = {"factor": f, "name": FACTOR_NAMES.get(f, f)}
        for tag, t in (("aizawl", az), ("uttarakhand", uk)):
            t = t[t["factor"] == f]
            row[f"{tag}_auc"] = round(class_auc(t), 3)
            row[f"{tag}_classes_ge5pct"] = int((t["area_pct"] >= 5).sum())
            row[f"{tag}_largest_class_pct"] = round(float(t["area_pct"].max()), 1)
            row[f"{tag}_max_fr"] = round(float(t["FR"].max()), 2)
            top = t.loc[t["FR"].idxmax()]
            row[f"{tag}_top_class"] = re.sub(r"\s*\[src.*", "", str(top["label"]))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["aizawl_degenerate"] = df["aizawl_largest_class_pct"] >= 90
    df["uttarakhand_degenerate"] = df["uttarakhand_largest_class_pct"] >= 90
    return df


def builtup_rows(az: pd.DataFrame, uk: pd.DataFrame) -> pd.DataFrame:
    """Share of points vs area in built-up / near roads; AUC of the no-fit 'built-up' rule."""
    rows = []
    for tag, t, n in (("Aizawl", az, 22), ("Uttarakhand", uk, 79)):
        lu = t[(t["factor"] == "lulc") & (t["class"] == 3)].iloc[0]
        p, q = lu["N_i_all"] / n, lu["area_pct"] / 100
        rd = t[(t["factor"] == "roads_dist") & (t["class"] == 1)].iloc[0]
        rows.append({
            "study": tag, "n_points": n,
            "builtup_points_pct": round(100 * p, 1), "builtup_area_pct": round(100 * q, 2),
            "builtup_rule_auc": round(0.5 + 0.5 * (p - q), 3),
            "nearest_road_class": rd["label"], "road_class_points_pct": round(100 * rd["N_i_all"] / n, 1),
            "road_class_area_pct": round(float(rd["area_pct"]), 1),
            "road_rule_auc": round(0.5 + 0.5 * (rd["N_i_all"] / n - rd["area_pct"] / 100), 3),
        })
    return pd.DataFrame(rows)


def az_ml() -> dict[str, float]:
    txt = AZ_ML.read_text(encoding="utf-8")
    out = {}
    for model, key in (("RF", "RANDOM FOREST"), ("LR", "LOGISTIC REGRESSION"), ("XGB", "XGBOOST")):
        block = txt[txt.index(key):]
        out[model] = float(re.search(r"LOOCV AUC\s+\(buffered, r=1km\) : ([0-9.]+)", block).group(1))
    return out


def metrics_table(azj: dict, ukj: dict) -> pd.DataFrame:
    ml = az_ml()
    m = pd.read_csv(UK_METRICS)
    uk = m[m["row_id"].str.startswith("glc5-")].set_index("model")
    ukall = m[m["row_id"].str.startswith("glcall-")].set_index("model")
    a = azj["auc"]
    rows = [
        ("FR success (training points)", a["train_mannwhitney"], ukj["auc_success_train"], None),
        ("FR prediction (held-out 30%)", a["holdout_mannwhitney"], ukj["auc_prediction_test"], None),
        ("RF buffered LOOCV (1 km)", ml["RF"], uk.loc["RF", "loocv"], ukall.loc["RF", "loocv"]),
        ("LR buffered LOOCV (1 km)", ml["LR"], uk.loc["LR", "loocv"], ukall.loc["LR", "loocv"]),
        ("XGB buffered LOOCV (1 km)", ml["XGB"], uk.loc["XGB", "loocv"], ukall.loc["XGB", "loocv"]),
    ]
    df = pd.DataFrame(rows, columns=["metric", "aizawl", "uttarakhand", "uttarakhand_all_points"])
    for c in ("aizawl", "uttarakhand", "uttarakhand_all_points"):
        df[c] = df[c].astype(float).round(3)
    df["difference"] = (df["uttarakhand"] - df["aizawl"]).round(3)
    return df


def zones_table(azj: dict) -> pd.DataFrame:
    uk = pd.read_csv(UK_ZONES_CSV)
    n_uk = uk["landslides_all"].sum()
    rows = []
    for i, z in enumerate(azj["zones"]):
        rows.append({"zone": ZONE_NAMES[i],
                     "aizawl_area_pct": round(z["area_pct"], 1),
                     "aizawl_landslides_pct": round(z["ls_capture_pct_all"], 1),
                     "uttarakhand_area_pct": round(uk.loc[i, "area_pct"], 1),
                     "uttarakhand_landslides_pct": round(100 * uk.loc[i, "landslides_all"] / n_uk, 1)})
    df = pd.DataFrame(rows)
    for tag in ("aizawl", "uttarakhand"):
        df[f"{tag}_density_ratio"] = (df[f"{tag}_landslides_pct"] / df[f"{tag}_area_pct"]).round(2)
    return df


def overview(azj: dict, ukj: dict) -> pd.DataFrame:
    az_pts = gpd.read_file(AZ_POINTS)
    acc = az_pts["location_accuracy"].astype(str).str.lower().value_counts().to_dict()
    uk_pts = gpd.read_file(UK_POINTS)
    uk_acc = (uk_pts["accuracy_m"] <= 1000).sum()
    uk_area = gpd.read_file(UK_BOUNDARY).to_crs(paths.CRS).area.sum() / 1e6
    return pd.DataFrame([
        ("Area (km²)", f"{azj['meta']['S_area_km2']:,.0f}", f"{uk_area:,.0f}"),
        ("Projection", AZ_CRS, paths.CRS),
        ("FR grid", "30 m", "30 m (ML on 240 m)"),
        ("Landslide points used", str(azj["meta"]["n_points"]), str(ukj["n_landslides"])),
        ("Train / test split", f"{azj['meta']['n_train']} / {azj['meta']['n_test']}",
         f"{ukj['n_train']} / {ukj['n_test']}"),
        ("Points located to ≤ 1 km", str(acc.get("1km", 0)), str(int(uk_acc))),
        ("Point density (per 1,000 km²)", f"{1000 * azj['meta']['n_points'] / azj['meta']['S_area_km2']:.1f}",
         f"{1000 * ukj['n_landslides'] / uk_area:.1f}"),
        ("Class scheme", "Sonker (Sikkim) bins, reused", "Quantiles or fixed bins set for the state"),
        ("External check", "none", "12,356 mapped landslides, Far-West Nepal"),
    ], columns=["item", "aizawl", "uttarakhand"])


# ----------------------------------------------------------------------------- figures
def _scale_bar(ax, km, x0, y0, h):
    for i in range(len(km) - 1):
        a, b = km[i] * 1000, km[i + 1] * 1000
        ax.add_patch(Rectangle((x0 + a, y0), b - a, h, facecolor="black" if i % 2 == 0 else "white",
                               edgecolor="black", lw=0.8, zorder=10))
    for k in km:
        ax.text(x0 + k * 1000, y0 + 1.6 * h, f"{k}", ha="center", va="bottom", fontsize=7.5, zorder=10)
    ax.text(x0 + km[-1] * 500, y0 - 0.8 * h, "km", ha="center", va="top", fontsize=7.5, zorder=10)


def _north(ax, x=0.90, y=0.84):
    ax.annotate("", xy=(x, y + 0.09), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", width=2.2, headwidth=9, headlength=9))
    ax.text(x, y + 0.105, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=12,
            fontweight="bold")


def _zone_panel(ax, tif, step, boundary, pts, crs, km, ttl, sub, bar_at=(0.05, 0.04)):
    with rasterio.open(tif) as r:
        z = r.read(1)[::step, ::step].astype(float)
        nod = r.nodata
        b = r.bounds
    z[(z < 1) | (z > 5) | (z == nod)] = np.nan
    ax.imshow(z, cmap=ListedColormap(ZONE_COLORS), vmin=0.5, vmax=5.5, interpolation="nearest",
              extent=(b.left, b.right, b.bottom, b.top))
    gpd.read_file(boundary).to_crs(crs).boundary.plot(ax=ax, color="#1f2937", lw=1.0)
    p = pts.to_crs(crs)
    ax.scatter(p.geometry.x, p.geometry.y, marker="^", s=22, c="#111111", edgecolors="white",
               linewidths=0.5, zorder=12)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#9ca3af")
    _north(ax)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    _scale_bar(ax, km, x0 + bar_at[0] * (x1 - x0), y0 + bar_at[1] * (y1 - y0), 0.012 * (y1 - y0))
    ax.set_title(ttl, fontsize=12.5, fontweight="bold", color=NAVY, loc="left")
    ax.text(0, -0.02, sub, transform=ax.transAxes, fontsize=8.5, color="#4b5563", va="top")


def fig_maps(azj, ukj, zones):
    fig = plt.figure(figsize=(13, 8.2), facecolor="white")
    fig.text(0.04, 0.965, "FR susceptibility zones, same method in both areas", fontsize=16,
             fontweight="bold", color=NAVY, va="top")
    fig.text(0.04, 0.925, "17-factor Frequency Ratio, 5 Jenks zones; triangles are the landslide points. "
             "Each map in its own UTM zone (grid north); the areas differ ~15-fold in size.",
             fontsize=9.5, color="#4b5563", va="top")
    ax1 = fig.add_axes((0.04, 0.10, 0.26, 0.76))
    ax2 = fig.add_axes((0.33, 0.10, 0.50, 0.76))
    va, vu = zones.iloc[4], zones.iloc[4]
    _zone_panel(ax1, AZ_ZONES, 4, AZ_BOUNDARY, gpd.read_file(AZ_POINTS), AZ_CRS, (0, 10, 20),
                "Aizawl, Mizoram", f"{azj['meta']['n_points']} points · Very high: "
                f"{va.aizawl_area_pct:.0f}% of area, {va.aizawl_landslides_pct:.0f}% of points",
                bar_at=(0.58, 0.05))
    _zone_panel(ax2, UK_ZONES, 12, UK_BOUNDARY, gpd.read_file(UK_POINTS), paths.CRS, (0, 25, 50, 100),
                "Uttarakhand", f"{ukj['n_landslides']} points · Very high: "
                f"{vu.uttarakhand_area_pct:.0f}% of area, {vu.uttarakhand_landslides_pct:.0f}% of points")
    handles = [Patch(facecolor=c, edgecolor="#6b7280", label=n) for c, n in zip(ZONE_COLORS, ZONE_NAMES)]
    handles.append(plt.Line2D([], [], marker="^", ls="", color="#111111", markeredgecolor="white",
                              markersize=8, label="Landslide point"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.845, 0.84), frameon=False,
               title="Susceptibility", title_fontproperties={"weight": "bold"}, fontsize=9)
    return _save(fig, "UK_C01_zones_side_by_side")


def fig_factor_auc(ft):
    d = ft.sort_values("uttarakhand_auc")
    fig, ax = plt.subplots(figsize=(9, 7.6), facecolor="white")
    y = np.arange(len(d))
    ax.axvline(0.5, color="#9ca3af", lw=1, ls="--")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.plot([r.aizawl_auc, r.uttarakhand_auc], [i, i], color="#d1d5db", lw=2, zorder=1)
    ax.scatter(d.aizawl_auc, y, s=[28 if g else 60 for g in d.aizawl_degenerate], color=AZ_COL,
               zorder=3, label="Aizawl", marker="o",
               facecolors=[("white" if g else AZ_COL) for g in d.aizawl_degenerate])
    ax.scatter(d.uttarakhand_auc, y, s=60, color=UK_COL, zorder=3, label="Uttarakhand", marker="D")
    ax.set_yticks(y, d.name)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("Single-factor AUC (rank by class FR; 0.5 = no skill)")
    ax.legend(loc="lower right", frameon=False)

    ax.set_title("How well each factor alone separates landslide points from the area",
                 fontsize=12.5, fontweight="bold", color=NAVY, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.01, 0.012, "Hollow circle: in Aizawl one class covers ≥ 90% of the area, so the factor "
             "barely varies there.", fontsize=8.5, color="#4b5563")
    return _save(fig, "UK_C02_factor_auc")


def fig_fr_profiles(az, uk):
    facs = [("slope", "Slope class (Sonker bins)"), ("lulc", "Land cover"),
            ("roads_dist", "Distance to roads"), ("drainage_dist", "Distance to drainage"),
            ("ndvi", "NDVI class"), ("rainfall", "Rainfall (local quintiles)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), facecolor="white")
    for ax, (f, ttl) in zip(axes.flat, facs):
        ta, tu = az[az.factor == f], uk[uk.factor == f]
        if f == "lulc":
            names = {1: "Water", 2: "Snow/ice", 3: "Built-up", 4: "Barren", 5: "Agric.", 6: "Forest",
                     7: "Shrub/grass"}
            cls = sorted(set(ta["class"]) | set(tu["class"]))
            lab = [names[c] for c in cls]
        else:
            cls = sorted(set(ta["class"]) | set(tu["class"]))
            lab = [re.sub(r"\s*\((Sonker)\)|\s*\[src.*|Q(\d) .*", lambda m: f"Q{m.group(2)}" if m.group(2)
                          else "", str(tu.set_index("class")["label"].get(c, ta.set_index("class")["label"].get(c, c))))
                   for c in cls]
        fa = [ta.set_index("class")["FR"].get(c, np.nan) for c in cls]
        fu = [tu.set_index("class")["FR"].get(c, np.nan) for c in cls]
        x = np.arange(len(cls))
        ax.bar(x - 0.2, fa, 0.4, color=AZ_COL, label="Aizawl")
        ax.bar(x + 0.2, fu, 0.4, color=UK_COL, label="Uttarakhand")
        ax.axhline(1, color="#6b7280", lw=0.8, ls="--")
        ax.set_xticks(x, lab, rotation=30, ha="right", fontsize=8)
        ax.set_title(ttl, fontsize=10.5, fontweight="bold", color=NAVY, loc="left")
        ax.set_yscale("symlog", linthresh=2)
        top = np.nanmax(fa + fu)
        ticks = [t for t in (0, 0.5, 1, 2, 5, 10, 20, 50, 100, 300) if t <= top * 1.05] or [0, 1]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("FR (1 = no preference)")
    axes[1, 0].set_ylabel("FR (1 = no preference)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Where the landslide points sit, by class: Frequency Ratio in each area",
                 x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=NAVY)
    fig.text(0.01, 0.005, "Log-scaled above FR 2. Aizawl's slope and drainage classes carry Sonker "
             "labels but were stretched to the local value range, so their physical units differ.",
             fontsize=8, color="#4b5563")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    return _save(fig, "UK_C03_fr_profiles")


def fig_capture(azj, zones):
    fig, ax = plt.subplots(figsize=(7.2, 6.2), facecolor="white")
    for tag, col, auc in (("aizawl", AZ_COL, azj["auc"]["all_landslides_mannwhitney"]),
                          ("uttarakhand", UK_COL, None)):
        a = np.r_[0, np.cumsum(zones[f"{tag}_area_pct"].to_numpy()[::-1])]
        p = np.r_[0, np.cumsum(zones[f"{tag}_landslides_pct"].to_numpy()[::-1])]
        lab = tag.capitalize()
        ax.plot(a, p, "-o", color=col, lw=2.2, label=lab)
        ax.annotate(f"{p[1]:.0f}% of points in {a[1]:.0f}% of area", (a[1], p[1]),
                    textcoords="offset points", xytext=(8, -14 if tag == "uttarakhand" else 6),
                    fontsize=8.5, color=col)
    ax.plot([0, 100], [0, 100], color="#9ca3af", ls="--", lw=1)
    ax.set_xlabel("Cumulative % of area (Very high zone first)")
    ax.set_ylabel("Cumulative % of landslide points")
    ax.set_xlim(0, 100), ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Zone capture curve", fontsize=12.5, fontweight="bold", color=NAVY, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return _save(fig, "UK_C04_zone_capture")


def _save(fig, name):
    out = OUT / f"{name}.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out.name)
    return out


# ----------------------------------------------------------------------------- report
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    az, uk = pd.read_csv(AZ_TABLE), pd.read_csv(UK_TABLE)
    azj = json.loads(AZ_JSON.read_text(encoding="utf-8"))
    ukj = json.loads(UK_JSON.read_text(encoding="utf-8"))
    clean = json.loads(AZ_CLEAN.read_text(encoding="utf-8")) if AZ_CLEAN.exists() else None

    ov, mt, ft = overview(azj, ukj), metrics_table(azj, ukj), factor_table(az, uk)
    zt, bu = zones_table(azj), builtup_rows(az, uk)
    for name, df in (("overview", ov), ("metrics", mt), ("factor_auc", ft), ("zones", zt), ("builtup", bu)):
        df.to_csv(OUT / f"compare_{name}.csv", index=False)
    fig_maps(azj, ukj, zt)
    fig_factor_auc(ft)
    fig_fr_profiles(az, uk)
    fig_capture(azj, zt)
    (OUT / "summary.json").write_text(json.dumps({
        "factor_auc_spearman": round(float(ft["aizawl_auc"].corr(ft["uttarakhand_auc"], method="spearman")), 3),
        "aizawl_degenerate_factors": ft.loc[ft.aizawl_degenerate, "factor"].tolist(),
        "uttarakhand_degenerate_factors": ft.loc[ft.uttarakhand_degenerate, "factor"].tolist(),
        "clean_benchmark_available": clean is not None,
    }, indent=2), encoding="utf-8")
    print(md_table(mt)), print(md_table(ft)), print(md_table(zt)), print(md_table(bu)), print(md_table(ov))
    print((OUT / "summary.json").read_text())


if __name__ == "__main__":
    main()
