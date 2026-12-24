"""Publication maps in the BTP-I presentation style (graticule, scale bar, north arrow).

Rasters are warped to geographic coordinates at ~250 m for display only; every number
on the maps comes from the 30 m analysis. Output: ``outputs_uttarakhand/figures/*.png`` and
300 dpi JPEGs in ``figures/jpg/``, plus multi-panel figures (``UK_P0*``) as in the paper.

    python -m uttarakhand.maps            # all figures
    python -m uttarakhand.maps zones      # only the susceptibility maps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LightSource  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.transform import from_origin, rowcol  # noqa: E402
from rasterio.vrt import WarpedVRT  # noqa: E402

from uttarakhand import paths  # noqa: E402
from uttarakhand.classify import FACTORS  # noqa: E402

NAVY = "#1f3864"
ZONE_COLORS = ["#1a9850", "#a6d96a", "#fee08b", "#fc8d59", "#d73027"]
ZONE_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
SEQ5 = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]
DISPLAY_RES = 0.0025  # degrees (~250 m)
W, S, E, N = 77.45, 28.6, 81.15, 31.55

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

# Factor-specific palettes (categorical ones by class id)
PALETTES = {
    "altitude": ["#b8d4a0", "#8db87a", "#c9a66b", "#8b6a47", "#f2f2f2"],
    "slope": ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"],
    "rainfall": ["#eff3ff", "#bdd7e7", "#6baed6", "#3182bd", "#08519c"],
    "ndvi": ["#a50026", "#f46d43", "#fee08b", "#a6d96a", "#1a9850"],
    "faults_dist": ["#67000d", "#cb181d", "#fb6a4a", "#fcbba1", "#fff5f0"],
    "roads_dist": ["#252525", "#636363", "#969696", "#cccccc", "#f7f7f7"],
    "drainage_dist": ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#f7fbff"],
    "gravity": ["#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"],
    "earthquake": ["#fff5eb", "#fdbe85", "#fd8d3c", "#d94701", "#8c2d04"],
}
CAT_COLORS = {
    "lulc": {1: "#3182bd", 2: "#e0f3f8", 3: "#e31a1c", 4: "#bdbdbd", 5: "#fdbf6f", 6: "#238b45", 7: "#b2df8a"},
    "soil": {1: "#fee391", 2: "#d8b365", 3: "#a6611a", 4: "#5e3c99", 5: "#d9d9d9"},
    "geomorphology": {1: "#ffffcc", 2: "#e31a1c", 3: "#fd8d3c", 4: "#fed976", 5: "#a1dab4", 6: "#2c7fb8"},
    "geology": {1: "#ffffb3", 2: "#fdb462", 3: "#fccde5", 4: "#80b1d3", 5: "#fb8072", 6: "#e78ac3",
                7: "#b3de69", 8: "#bc80bd", 9: "#ccebc5", 10: "#8dd3c7", 11: "#bebada", 12: "#f0f0f0"},
}


# ----------------------------------------------------------------------------- data access
_STATE = None


def state_4326() -> gpd.GeoDataFrame:
    global _STATE
    if _STATE is None:
        _STATE = gpd.read_file(paths.BOUNDARY_GPKG).to_crs(4326)
    return _STATE


def display_grid():
    w = int(round((E - W) / DISPLAY_RES))
    h = int(round((N - S) / DISPLAY_RES))
    return from_origin(W, N, DISPLAY_RES, DISPLAY_RES), w, h


def state_mask_display() -> np.ndarray:
    tr, w, h = display_grid()
    return rasterize([(state_4326().union_all(), 1)], out_shape=(h, w), transform=tr,
                     fill=0, dtype="uint8").astype(bool)


def to_display(tif: Path, nearest: bool = True) -> np.ndarray:
    tr, w, h = display_grid()
    with rasterio.open(tif) as s:
        nd = s.nodata
        with WarpedVRT(s, crs="EPSG:4326", transform=tr, width=w, height=h,
                       resampling=Resampling.nearest if nearest else Resampling.average,
                       src_nodata=nd, nodata=np.nan, dtype="float32") as v:
            a = v.read(1)
    if nd is not None:
        a[a == nd] = np.nan
    a[~state_mask_display()] = np.nan
    return a


def points_4326(gpkg: Path, layer=None) -> gpd.GeoDataFrame:
    return gpd.read_file(gpkg, layer=layer).to_crs(4326)


# ----------------------------------------------------------------------------- furniture
def base_axes(fig, rect=(0.08, 0.10, 0.62, 0.80)):
    ax = fig.add_axes(rect)
    lat0 = (S + N) / 2
    ax.set_xlim(W, E)
    ax.set_ylim(S, N)
    ax.set_aspect(1 / np.cos(np.deg2rad(lat0)))
    ax.set_xticks(np.arange(78, 81.1, 1.0))
    ax.set_yticks(np.arange(29, 31.6, 0.5))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}°E")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}°N")
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    for t in ax.get_yticklabels():
        t.set_rotation(90)
        t.set_va("center")
    ax.grid(color="#8a8fa8", lw=0.5, ls="--", alpha=0.7)
    for sp in ax.spines.values():
        sp.set_color("#1f2937")
        sp.set_linewidth(1.2)
    return ax


def outline(ax, districts: bool = True):
    if districts:
        gpd.read_file(paths.DISTRICTS_GPKG).to_crs(4326).boundary.plot(ax=ax, color="#4b5563", lw=0.35)
    state_4326().boundary.plot(ax=ax, color="#1f2937", lw=1.2)


def north_arrow(ax, x=0.93, y=0.80):
    ax.annotate("", xy=(x, y + 0.11), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", width=2.5, headwidth=10, headlength=10))
    ax.text(x, y + 0.13, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13, fontweight="bold")


def scale_bar(ax, km=(0, 25, 50, 100), x0=W + 0.12, y0=N - 0.17):
    """Alternating black/white bar; lengths converted at the bar's latitude."""
    deg_per_km = 1 / (111.32 * np.cos(np.deg2rad(y0)))
    h = 0.035
    for i in range(len(km) - 1):
        a, b = km[i], km[i + 1]
        ax.add_patch(Rectangle((x0 + a * deg_per_km, y0), (b - a) * deg_per_km, h,
                               facecolor="black" if i % 2 == 0 else "white",
                               edgecolor="black", lw=0.8, zorder=10))
    for k in km:
        ax.text(x0 + k * deg_per_km, y0 + h + 0.025, f"{k}", ha="center", va="bottom", fontsize=8, zorder=10)
    ax.text(x0 + km[-1] / 2 * deg_per_km, y0 - 0.03, "km", ha="center", va="top", fontsize=8, zorder=10)


def plot_points(ax, pts, label, marker="^", size=34, color="#111111", edge="white"):
    ax.scatter(pts.geometry.x, pts.geometry.y, marker=marker, s=size, c=color, edgecolors=edge,
               linewidths=0.6, zorder=12, label=label)


def title(fig, text, sub=None):
    fig.text(0.08, 0.955, text, fontsize=17, fontweight="bold", color=NAVY, va="top")
    if sub:
        fig.text(0.08, 0.915, sub, fontsize=9.5, color="#4b5563", va="top")


JPG_DIR = paths.FIG_DIR / "jpg"


def save(fig, name):
    """PNG (220 dpi, dashboard) and JPEG (300 dpi, report/paper) of every map."""
    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    JPG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / f"{name}.png"
    fig.savefig(out, dpi=220, facecolor="white")
    fig.savefig(JPG_DIR / f"{name}.jpg", dpi=300, facecolor="white", pil_kwargs={"quality": 92})
    plt.close(fig)
    print("wrote", out.name, "+ jpg")
    return out


# ----------------------------------------------------------------------------- figures
def class_map(arr, colors: dict[int, str], labels: dict[int, str], name, ttl, sub=None,
              stats: dict[int, str] | None = None, pts=None, pts_label="Landslide",
              pts_style: dict | None = None):
    fig = plt.figure(figsize=(10.5, 7.6))
    title(fig, ttl, sub)
    ax = base_axes(fig)
    ids = sorted(k for k in colors if np.any(arr == k))
    cmap = ListedColormap([colors[k] for k in ids])
    remap = np.full(arr.shape, np.nan)
    for i, k in enumerate(ids):
        remap[arr == k] = i
    ax.imshow(remap, extent=(W, E, S, N), cmap=cmap, vmin=-0.5, vmax=len(ids) - 0.5,
              interpolation="nearest", zorder=1)
    outline(ax)
    style = pts_style or {}
    if pts is not None:
        plot_points(ax, pts, pts_label, **style)
    north_arrow(ax)
    scale_bar(ax)
    # legend panel on the right
    lx = 0.72
    fig.text(lx, 0.86, "Class", fontsize=10, fontweight="bold", color=NAVY)
    if stats:
        fig.text(0.985, 0.86, "Area · FR", fontsize=10, fontweight="bold", color=NAVY, ha="right")
    y = 0.82
    for k in ids:
        fig.patches.append(Rectangle((lx, y - 0.012), 0.028, 0.026, transform=fig.transFigure,
                                     facecolor=colors[k], edgecolor="#555", lw=0.6))
        fig.text(lx + 0.037, y, labels.get(k, str(k)), fontsize=8.6, va="center")
        if stats and k in stats:
            fig.text(0.985, y - 0.03, stats[k], fontsize=8.2, va="center", ha="right", color="#4b5563")
            y -= 0.035
        y -= 0.048
    if pts is not None:
        glyph = "●" if style.get("marker") == "o" else "▲"
        fig.text(lx + 0.014, y, glyph, fontsize=10 if glyph == "▲" else 7, va="center", ha="center",
                 color=style.get("color", "#111111"))
        fig.text(lx + 0.037, y, f"{pts_label} (n = {len(pts):,})", fontsize=8.6, va="center")
    return save(fig, name)


def study_area():
    dem = to_display(paths.CONT_DIR / "elevation_m.tif", nearest=False)
    inv = points_4326(paths.INVENTORY_GPKG)
    prim = inv[inv.accuracy_m <= 5000]
    rest = inv[~(inv.accuracy_m <= 5000)]
    fig = plt.figure(figsize=(10.5, 7.6))
    title(fig, "Study area: Uttarakhand",
          "Copernicus GLO-30 elevation with hillshade · 13 districts · NASA GLC landslides")
    ax = base_axes(fig)
    ls = LightSource(azdeg=315, altdeg=45)
    filled = np.where(np.isfinite(dem), dem, np.nanmin(dem))
    rgb = ls.shade(filled, cmap=plt.get_cmap("terrain"), vert_exag=0.02, blend_mode="soft",
                   vmin=0, vmax=7000)
    rgb[~np.isfinite(dem)] = 1.0
    ax.imshow(rgb, extent=(W, E, S, N), zorder=1)
    outline(ax)
    d = gpd.read_file(paths.DISTRICTS_GPKG).to_crs(4326)
    for _, r in d.iterrows():
        p = r.geometry.representative_point()
        ax.text(p.x, p.y, r.district, fontsize=6.5, ha="center", color="#111", zorder=11,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.6))
    plot_points(ax, rest, "GLC, accuracy > 5 km", marker="o", size=12, color="#9ca3af", edge="#374151")
    plot_points(ax, prim, "GLC, accuracy ≤ 5 km")
    north_arrow(ax)
    scale_bar(ax)
    sm = plt.cm.ScalarMappable(cmap="terrain", norm=plt.Normalize(0, 7000))
    cax = fig.add_axes([0.74, 0.50, 0.02, 0.32])
    fig.colorbar(sm, cax=cax, label="Elevation (m)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    st = paths.OUT / "fr_primary" / "fr_results.json"
    facts = ["LOCATION 28.7°–31.5° N, 77.6°–81.0° E", "AREA ≈ 53,418 km²",
             "RELIEF ≈ 200 m (Terai) to 7,816 m (Nanda Devi)",
             f"INVENTORY {len(inv)} GLC points; {len(prim)} with ≤ 5 km accuracy"]
    y = 0.42
    for f in facts:
        fig.text(0.74, y, f, fontsize=8.2, color=NAVY)
        y -= 0.04
    return save(fig, "UK_00_study_area")


def factor_maps(tag="primary"):
    scheme = json.loads((paths.OUT / "class_scheme.json").read_text(encoding="utf-8"))
    tab = pd.read_csv(paths.OUT / f"fr_{tag}" / "fr_class_table_17factor.csv")
    pts = points_4326(paths.OUT / f"fr_{tag}" / "landslide_points.gpkg")
    for i, f in enumerate(FACTORS, start=1):
        arr = to_display(paths.CLASS_DIR / f.raster)
        sub = tab[tab.factor == f.key].set_index("class")
        labels = {int(k): str(v) for k, v in sub.label.items()}
        if f.key in CAT_COLORS:
            colors = CAT_COLORS[f.key]
        else:
            pal = PALETTES.get(f.key, SEQ5)
            colors = {k: pal[k - 1] for k in range(1, 6)}
        # trim long quantile labels to "a – b unit"
        if f.kind == "quantile":
            labels = {k: v.split("[", 1)[-1].rstrip("]").replace(" to ", " – ") for k, v in labels.items()}
        stats = {int(k): f"{r.area_pct:.2f}% · FR {r.FR:.2f}" for k, r in sub.iterrows()}
        class_map(arr, colors, labels, f"UK_F{i:02d}_{f.key}", f.title.split(" (")[0],
                  f"{f.title} · {scheme[f.key]['source']} · 30 m, EPSG:32644", stats, pts)


def zones_map(tif: Path, name: str, ttl: str, sub: str, pts, pts_label="Landslide", pts_style=None):
    arr = to_display(tif)
    colors = {k: c for k, c in zip(range(1, 6), ZONE_COLORS)}
    labels = dict(zip(range(1, 6), ZONE_NAMES))
    return class_map(arr, dict(reversed(list(colors.items()))), labels, name, ttl, sub,
                     None, pts, pts_label, pts_style)


def ml_zone_raster(model: str, tag="primary") -> Path:
    """Rasterise the classified ML grid CSV (240 m lattice) to a GeoTIFF for mapping."""
    d = paths.REPO / "results" / f"uttarakhand_{tag}" / "susceptibility_classified.csv"
    df = pd.read_csv(d)
    col = next(c for c in df.columns if c.lower().startswith(model.lower()) and "class" in c.lower())
    names = {n.lower(): i + 1 for i, n in enumerate(ZONE_NAMES)}
    z = df[col].map(lambda v: names.get(str(v).strip().lower(), v)).astype(float).fillna(0).astype("uint8")
    step = 240.0
    L, B, R, T = paths.BOUNDS
    w, h = int((R - L) / step), int((T - B) / step)
    arr = np.zeros((h, w), "uint8")
    r, c = rowcol(from_origin(L, T, step, step), df.x.values, df.y.values)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    arr[r[ok], c[ok]] = z.values[ok]
    out = paths.OUT / f"ml_{tag}" / f"{model}_zones_240m.tif"
    with rasterio.open(out, "w", driver="GTiff", dtype="uint8", count=1, width=w, height=h,
                       crs=paths.CRS, transform=from_origin(L, T, step, step), nodata=0,
                       compress="deflate") as dst:
        dst.write(arr, 1)
    return out


def susceptibility_maps(tag="primary"):
    pts = points_4326(paths.OUT / f"fr_{tag}" / "landslide_points.gpkg")
    res = json.loads((paths.OUT / f"fr_{tag}" / "fr_results.json").read_text(encoding="utf-8"))
    zones_map(paths.OUT / f"fr_{tag}" / "LSI_zones_5.tif", f"UK_Z01_FR_LSI_{tag}",
              "Landslide susceptibility: Frequency Ratio (17 factors)",
              f"LSI = ΣFRn · Jenks zones · success AUC {res['auc_success_train']:.2f} · "
              f"prediction AUC {res['auc_prediction_test']:.2f}", pts)
    metrics = paths.REPO / "results" / f"uttarakhand_{tag}" / "metrics_summary.json"
    m = json.loads(metrics.read_text(encoding="utf-8")) if metrics.exists() else {}
    for key, nice in (("rf", "Random Forest"), ("lr", "Logistic Regression"), ("xgb", "XGBoost")):
        tif = paths.OUT / f"ml_{tag}" / f"{key}_zones_240m.tif"
        if not tif.exists():
            continue
        a = m.get(key, {}).get("loocv_auc")
        sub = (f"{nice} on 17 FR features · 240 m grid · quantile zones"
               + (f" · buffered LOOCV AUC {a:.2f}" if a else ""))
        zones_map(tif, f"UK_Z0{['rf', 'lr', 'xgb'].index(key) + 2}_{key}_{tag}",
                  f"Landslide susceptibility: {nice}", sub, pts)


def variant_maps(tag="primary"):
    """Physical-factors ablation and the Nepal-scar-trained variant (see scar_transfer.py)."""
    pts = points_4326(paths.OUT / f"fr_{tag}" / "landslide_points.gpkg")
    ph = paths.OUT / f"fr_{tag}_phys"
    if (ph / "fr_results.json").exists():
        r = json.loads((ph / "fr_results.json").read_text(encoding="utf-8"))
        zones_map(ph / "LSI_zones_5.tif", f"UK_Z05_FR_phys_{tag}",
                  "Susceptibility: FR, physical factors only (15)",
                  f"roads and land cover dropped · success AUC {r['auc_success_train']:.2f} · "
                  f"prediction AUC {r['auc_prediction_test']:.2f} · Nepal scars AUC "
                  f"{r.get('auc_external_nepal', float('nan')):.2f}", pts)
    sc = paths.OUT / "scar_transfer"
    if (sc / "scar_results.json").exists():
        r = json.loads((sc / "scar_results.json").read_text(encoding="utf-8"))
        cv = r["nepal_cv_auc"]
        zones_map(sc / "LSI_zones_5.tif", "UK_Z06_FR_scar_trained",
                  "Susceptibility: FR trained on mapped scars (Far-West Nepal)",
                  f"{r['n_scars']:,} scars · Nepal spatial-CV AUC {cv['fr']['mean']:.2f} · "
                  f"AUC at Uttarakhand GLC points {r['uk_glc']['primary']['auc_fr']:.2f}", pts)
        zones_map(sc / "xgb_zones_240m.tif", "UK_Z07_XGB_scar_trained",
                  "Susceptibility: XGBoost trained on mapped scars",
                  f"240 m grid · quantile zones · Nepal spatial-CV AUC {cv['xgb']['mean']:.2f} · "
                  f"AUC at Uttarakhand GLC points {r['ml']['xgb']['primary']['auc']:.2f}", pts)


DOTS = {"marker": "o", "size": 2.5, "color": "#111827", "edge": "none"}


def isro_maps():
    """Maps trained on the ISRO NRSC inventory (isro_trained.py), with the ISRO landslides."""
    d = paths.OUT / "isro_trained"
    gp = paths.INV_DIR / "external_inventories.gpkg"
    if not (d / "isro_results.json").exists() or not gp.exists():
        return
    g = gpd.read_file(gp, layer="landslides")
    pts = g[g["set"].str.startswith("nrsc_")].to_crs(4326)
    auc = pd.read_csv(d / "isro_auc.csv")

    def a(model, split):
        r = auc[(auc.model == model) & (auc.split == split)].auc
        return f"{r.iloc[0]:.2f}" if len(r) else "n/a"
    for i, (key, f, nice) in enumerate((("FR", "LSI_zones_5.tif", "Frequency Ratio (17 factors)"),
                                        ("RF", "rf_zones_240m.tif", "Random Forest"),
                                        ("LR", "lr_zones_240m.tif", "Logistic Regression"),
                                        ("XGB", "xgb_zones_240m.tif", "XGBoost")), start=8):
        if not (d / f).exists():
            continue
        grid = "30 m · Jenks zones" if key == "FR" else "240 m grid · quantile zones"
        zones_map(d / f, f"UK_Z{i:02d}_{key.lower()}_isro_trained",
                  f"Susceptibility: {nice}, ISRO-trained",
                  f"{grid} · AUC trained 2023 → tested 2014+2017 {a(key, '2023 -> 2014+2017')} · "
                  f"10 km block CV {a(key, '10 km block CV (mean of 5)')}",
                  pts, "ISRO landslide", DOTS)


def gsi_map(tag="primary"):
    """GSI field-validated landslides over the main FR map (validation, not training)."""
    gp = paths.INV_DIR / "gsi_landslides.gpkg"
    if not gp.exists():
        return
    pts = points_4326(gp, "gsi_landslides")
    # the set scored in validate_external: unique points inside the state boundary
    pts = pts[~pts.duplicate_xy.astype(bool) & pts.within(state_4326().union_all())]
    v = sorted((paths.OUT / "validation").glob("*/external_auc.csv"), key=lambda p: p.stat().st_mtime)
    sub = "GSI Bhusanket inventory, never used in training"
    if v:
        e = pd.read_csv(v[-1])
        e = e[(e["set"] == "gsi_field") & (e["map"] == "FR, GLC ≤ 5 km")]
        if len(e):
            sub += f" · AUC of this map {e.auc_vs_state.iloc[0]:.2f}"
    zones_map(paths.OUT / f"fr_{tag}" / "LSI_zones_5.tif", "UK_V05_gsi_on_fr_glc",
              "Validation: GSI field-validated landslides on the FR map", sub,
              pts, "GSI landslide", {**DOTS, "color": "#1d4ed8"})


def panels():
    """Multi-panel figures as in the paper: the 17 factors (a)-(q) and the susceptibility maps."""
    from PIL import Image, ImageDraw, ImageFont

    def grid(names, out, cols, label_start="a"):
        ims = [Image.open(JPG_DIR / f"{n}.jpg").convert("RGB") for n in names if (JPG_DIR / f"{n}.jpg").exists()]
        if not ims:
            return
        w = 1400
        ims = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in ims]
        h = max(im.height for im in ims)
        rows = -(-len(ims) // cols)
        sheet = Image.new("RGB", (cols * w, rows * h), "white")
        try:
            font = ImageFont.truetype("arialbd.ttf", 54)
        except OSError:
            font = ImageFont.load_default()
        dr = ImageDraw.Draw(sheet)
        for k, im in enumerate(ims):
            x, y = (k % cols) * w, (k // cols) * h
            sheet.paste(im, (x, y))
            dr.text((x + 20, y + 14), f"({chr(ord(label_start) + k)})", fill="black", font=font)
        sheet.save(JPG_DIR / f"{out}.jpg", quality=90, dpi=(300, 300))
        print("wrote", f"{out}.jpg", f"({len(ims)} panels)")
    grid([f"UK_F{i:02d}_{f.key}" for i, f in enumerate(FACTORS, start=1)], "UK_P01_factor_maps", cols=3)
    grid(["UK_Z01_FR_LSI_primary", "UK_Z02_rf_primary", "UK_Z03_lr_primary", "UK_Z04_xgb_primary"],
         "UK_P02_susceptibility_glc", cols=2)
    grid(["UK_Z08_fr_isro_trained", "UK_Z09_rf_isro_trained", "UK_Z10_lr_isro_trained",
          "UK_Z11_xgb_isro_trained"], "UK_P03_susceptibility_isro", cols=2)
    grid(["UK_Z05_FR_phys_primary", "UK_Z06_FR_scar_trained", "UK_Z07_XGB_scar_trained"],
         "UK_P04_susceptibility_variants", cols=3)


def nepal_check(tag="primary"):
    """Zoom on the Far-West Nepal external test strip: FR zones vs mapped scars."""
    nep = paths.INV_DIR / "FarWestNepal_validation.gpkg"
    if not nep.exists():
        return
    global W, S, E, N
    old = (W, S, E, N)
    W, S, E, N = 79.9, 28.85, 81.15, 30.05
    try:
        tif = paths.OUT / f"fr_{tag}" / "LSI_FRn_sum.tif"
        # the zones raster is masked to the state, so rebuild zones on the fly from LSI
        res = json.loads((paths.OUT / f"fr_{tag}" / "fr_results.json").read_text(encoding="utf-8"))
        tr, w, h = display_grid()
        ls = points_4326(nep, "landslides")
        fig = plt.figure(figsize=(10.5, 7.6))
        title(fig, "External check: Far-West Nepal mapped landslides",
              f"{len(ls):,} Google-Earth-mapped scars (Muñoz-Torrero Manchado et al. 2020, CC BY 4.0) · "
              f"never used in training · AUC {res.get('auc_external_nepal', float('nan')):.2f}")
        ax = base_axes(fig)
        ax.set_xticks(np.arange(80, 81.2, 0.5))
        ax.set_yticks(np.arange(29, 30.1, 0.5))
        with rasterio.open(tif) as s:
            _ = s  # LSI inside the state only; Nepal side shown with scar density
        aoi = gpd.read_file(nep, layer="aoi").to_crs(4326)
        aoi.boundary.plot(ax=ax, color="#2563eb", lw=1.0, label="Nepal mapping AOI")
        ax.scatter(ls.geometry.x, ls.geometry.y, s=1.2, c="#b91c1c", alpha=0.5, lw=0, zorder=5)
        outline(ax)
        north_arrow(ax)
        scale_bar(ax, km=(0, 10, 20, 40), x0=W + 0.05, y0=N - 0.08)
        ax.legend(handles=[Line2D([], [], color="#2563eb", lw=1, label="Nepal mapping AOI"),
                           Line2D([], [], marker="o", ls="", color="#b91c1c", ms=3, label="Mapped landslide")],
                  loc="lower left", fontsize=8)
        save(fig, f"UK_V01_nepal_external_{tag}")
    finally:
        W, S, E, N = old


def export_styles(tag="primary") -> None:
    """Layer list + paletted styles for uttarakhand/qgis_project.py (runs in QGIS's Python)."""
    tab = pd.read_csv(paths.OUT / f"fr_{tag}" / "fr_class_table_17factor.csv")
    layers = []
    for i, f in enumerate(FACTORS, start=1):
        sub = tab[tab.factor == f.key]
        colors = CAT_COLORS.get(f.key) or {k: PALETTES.get(f.key, SEQ5)[k - 1] for k in range(1, 6)}
        layers.append({"group": "17 factor classes", "name": f"{i:02d} {f.title}",
                       "path": str(paths.CLASS_DIR / f.raster),
                       "classes": [[int(r["class"]), colors.get(int(r["class"]), "#999999"),
                                    f"{r.label} (FR {r.FR:.2f})"] for _, r in sub.iterrows()]})
    zone_cls = [[k, c, n] for k, c, n in zip(range(1, 6), ZONE_COLORS, ZONE_NAMES)]
    layers.append({"group": "Susceptibility", "name": "FR LSI zones (17 factors)",
                   "path": str(paths.OUT / f"fr_{tag}" / "LSI_zones_5.tif"), "classes": zone_cls})
    for key, nice in (("rf", "Random Forest"), ("lr", "Logistic Regression"), ("xgb", "XGBoost")):
        p = paths.OUT / f"ml_{tag}" / f"{key}_zones_240m.tif"
        if p.exists():
            layers.append({"group": "Susceptibility", "name": f"{nice} zones (240 m)", "path": str(p),
                           "classes": zone_cls, "visible": False})
    for name, p in (("FR zones, physical factors only", paths.OUT / f"fr_{tag}_phys" / "LSI_zones_5.tif"),
                    ("FR zones, Nepal-scar trained", paths.OUT / "scar_transfer" / "LSI_zones_5.tif"),
                    ("XGBoost zones, Nepal-scar trained (240 m)",
                     paths.OUT / "scar_transfer" / "xgb_zones_240m.tif")):
        if p.exists():
            layers.append({"group": "Susceptibility variants", "name": name, "path": str(p),
                           "classes": zone_cls, "visible": False})
    isro = paths.OUT / "isro_trained"
    for name, f, vis in (("FR zones, ISRO-trained (30 m)", "LSI_zones_5.tif", True),
                         ("Random Forest zones, ISRO-trained (240 m)", "rf_zones_240m.tif", False),
                         ("XGBoost zones, ISRO-trained (240 m)", "xgb_zones_240m.tif", False),
                         ("Logistic Regression zones, ISRO-trained (240 m)", "lr_zones_240m.tif", False)):
        if (isro / f).exists():
            layers.append({"group": "Susceptibility, ISRO-trained", "name": name, "path": str(isro / f),
                           "classes": zone_cls, "visible": vis})
    # model-improvement branch: 21-factor ISRO-trained run (python -m uttarakhand.isro_trained
    # --add aspect plan_curv profile_curv local_relief --ml-res 30) and the candidate factors
    imp = paths.OUT / "isro_trained_plus_aspect_plan_curv_profile_curv_local_relief"
    grp = "Susceptibility, ISRO-trained, 21 factors"
    for name, f in (("FR zones, 21 factors (30 m)", "LSI_zones_5.tif"),
                    ("Random Forest zones, 21 factors (30 m)", "rf_zones_30m.tif"),
                    ("XGBoost zones, 21 factors (30 m)", "xgb_zones_30m.tif"),
                    ("Logistic Regression zones, 21 factors (30 m)", "lr_zones_30m.tif"),
                    ("Random Forest zones, 21 factors (240 m)", "rf_zones_240m.tif"),
                    ("XGBoost zones, 21 factors (240 m)", "xgb_zones_240m.tif"),
                    ("Logistic Regression zones, 21 factors (240 m)", "lr_zones_240m.tif")):
        if (imp / f).exists():
            layers.append({"group": grp, "name": name, "path": str(imp / f),
                           "classes": zone_cls, "visible": False})
    extra_scheme = paths.OUT / "class_scheme_extra.json"
    if extra_scheme.exists():
        from uttarakhand.extra_factors import EXTRA_FACTORS

        sch = json.loads(extra_scheme.read_text(encoding="utf-8"))
        fr_tab = None
        for d in (paths.OUT / ("isro_trained_plus_aspect_plan_curv_profile_curv_local_relief"
                               "_rx1day_rx3day_heavy_days"), imp):
            if (d / "fr_class_table_isro.csv").exists():
                fr_tab = pd.read_csv(d / "fr_class_table_isro.csv")
                break
        aspect_cols = ["#d1d5db", "#2563eb", "#0891b2", "#16a34a", "#ca8a04",
                       "#dc2626", "#c026d3", "#7c3aed", "#475569"]
        for i, f in enumerate(EXTRA_FACTORS, start=1):
            if f.key not in sch or not Path(f.raster).exists():
                continue
            labs = sch[f.key]["labels"]
            cols = aspect_cols if f.key == "aspect" else SEQ5
            cls = []
            for c in sorted(int(k) for k in sch[f.key]["class_cells"]):
                lab = labs[c - 1] if c - 1 < len(labs) else f"class {c}"
                if fr_tab is not None:
                    hit = fr_tab[(fr_tab.factor == f.key) & (fr_tab["class"] == c)]
                    if len(hit):
                        lab += f" (ISRO FR {hit.FR.iloc[0]:.2f})"
                cls.append([c, cols[(c - 1) % len(cols)], lab])
            layers.append({"group": "Candidate factors (model improvement)",
                           "name": f"X{i:02d} {f.title}", "path": f.raster, "classes": cls, "visible": False})
    ext_gpkg = paths.INV_DIR / "external_inventories.gpkg"
    ext_vectors = [
        {"name": f"ISRO NRSC landslides {y}", "style": st,
         "path": f"{ext_gpkg}|layername=landslides|subset=\"set\" = 'nrsc_{y}'"}
        for y, st in (("2023", "isro23"), ("2017", "isro17"), ("2014", "isro14"))
    ] + [{"name": "Chamoli 1999 earthquake landslides (IIT Roorkee)", "style": "chamoli",
          "path": f"{ext_gpkg}|layername=landslides|subset=\"set\" = 'chamoli_1999'"}] if ext_gpkg.exists() else []
    gsi_gpkg = paths.INV_DIR / "gsi_landslides.gpkg"  # python -m uttarakhand.gsi_layer
    if gsi_gpkg.exists():
        ext_vectors = [{"name": "GSI field-validated landslides (Bhusanket)", "style": "gsi",
                        "path": f"{gsi_gpkg}|layername=gsi_landslides"}] + ext_vectors
    spec = {
        "project": str(paths.OUT / "Uttarakhand_LSI.qgz"),
        "crs": paths.CRS,
        "dem": str(paths.CONT_DIR / "elevation_m.tif"),
        "lsi": str(paths.OUT / f"fr_{tag}" / "LSI_FRn_sum.tif"),
        "vectors": [
            {"name": "Uttarakhand boundary", "path": str(paths.BOUNDARY_GPKG), "style": "outline"},
            {"name": "Districts", "path": str(paths.DISTRICTS_GPKG), "style": "districts"},
            {"name": "Landslides (GLC, <= 5 km)", "path": str(paths.OUT / f"fr_{tag}" / "landslide_points.gpkg"),
             "style": "triangles"},
            {"name": "Landslides (GLC, all)", "path": str(paths.INVENTORY_GPKG), "style": "dots"},
            {"name": "Far-West Nepal mapped scars (external test)",
             "path": str(paths.INV_DIR / "FarWestNepal_validation.gpkg") + "|layername=landslides",
             "style": "scars"},
        ] + ext_vectors,
        "rasters": layers,
    }
    (paths.OUT / "qgis_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print("wrote qgis_spec.json")


def main(which: list[str]) -> None:
    todo = which or ["study", "factors", "zones", "variants", "isro", "gsi", "nepal", "panels", "styles"]
    if "styles" in todo:
        export_styles()
    if "study" in todo:
        study_area()
    if "factors" in todo:
        factor_maps()
    if "zones" in todo:
        susceptibility_maps()
    if "variants" in todo:
        variant_maps()
    if "isro" in todo:
        isro_maps()
    if "gsi" in todo:
        gsi_map()
    if "nepal" in todo:
        nepal_check()
    if "panels" in todo:
        panels()


if __name__ == "__main__":
    main(sys.argv[1:])
