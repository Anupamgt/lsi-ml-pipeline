"""Validate the inventory and the susceptibility maps against published inventories.

    python -m uttarakhand.validate_external            # writes outputs_uttarakhand/validation/
    python -m uttarakhand.validate_external --tag premonsoon

Independent inventories (none were used for training):

* ISRO NRSC seasonal landslide inventories for Uttarakhand, 2014 / 2017 / 2023, mapped from
  Resourcesat-2 LISS-IV + CartoDEM (Bhuvan disaster portal, WMS layers
  ``disaster:UK_SLIM_2014_GCS``, ``disaster:UK_SLIM_2017``, ``disaster:LS_UTTARAKHAND_2023``).
  Polygons are minimum bounding boxes; the centroid is used.
* Joshi et al. (IIT Roorkee), polygon inventory of the 1999 Mw 6.6 Chamoli earthquake
  landslides, Zenodo 10.5281/zenodo.15647406, CC BY 4.0.
* Rainfall-induced landslides in the Himalayan region (Zenodo 10.5281/zenodo.20084989,
  CC BY 4.0), points clipped to the state; points within 1 km of a GLC point are dropped,
  since that dataset reuses news-based catalogues.

Raw files stay in ``$LSI_UK_DATA/ext_inventories`` (not committed). Every map is scored by
AUC against 20,000 random cells of the state and against "local" cells 250 m to 5 km from
the set's landslides, which controls for where each inventory was mapped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import lsi_pipeline.config as cfg  # noqa: F401
from uttarakhand import paths
from uttarakhand.fr import auc, sample
from uttarakhand.ml_eval import classes_from_rasters, features_from_classes, fr_lookup

EXT = paths.DATA / "ext_inventories"
N_BG = 20000
SEED = 11
SOURCES = {
    "nrsc_2014": dict(file=EXT / "bhuvan" / "UK_SLIM_2014_GCS.json", year="2014",
                      cite="ISRO NRSC seasonal landslide inventory 2014 (Bhuvan)",
                      url="https://bhuvan-app1.nrsc.gov.in/disaster/usrtasks/landslide/landslide.php",
                      licence="NRSC Bhuvan, free to view; not redistributed"),
    "nrsc_2017": dict(file=EXT / "bhuvan" / "UK_SLIM_2017.json", year="2017",
                      cite="ISRO NRSC seasonal landslide inventory 2017 (Bhuvan)",
                      url="https://bhuvan-app1.nrsc.gov.in/disaster/usrtasks/landslide/landslide.php",
                      licence="NRSC Bhuvan, free to view; not redistributed"),
    "nrsc_2023": dict(file=EXT / "bhuvan" / "LS_UTTARAKHAND_2023.json", year="2023",
                      cite="ISRO NRSC landslide inventory 2023 (Bhuvan)",
                      url="https://bhuvan-app1.nrsc.gov.in/disaster/usrtasks/landslide/landslide.php",
                      licence="NRSC Bhuvan, free to view; not redistributed"),
    "chamoli_1999": dict(file=EXT / "chamoli1999" / "Landslide_chamoli.shp", year="1999",
                         cite="Joshi, Vashistha & Siva Subramanian (IIT Roorkee), 1999 Chamoli earthquake",
                         url="https://doi.org/10.5281/zenodo.15647406", licence="CC BY 4.0"),
    "gsi_field": dict(file=EXT / "gsi" / "GSI_Landslide_Inventory_2026-12-11.xlsx", year="to 2025",
                      cite="GSI field-validated landslide inventory, Uttarakhand (Bhusanket, NLFC)",
                      url="https://bhusanket.gsi.gov.in/",
                      licence="GSI Bhusanket public download; not redistributed"),
    "himalaya_rain": dict(file=EXT / "himalaya_rain2026" / "landslide.shp", year="2007-2024",
                          cite="Rainfall-induced landslides in the Himalayan region (Zenodo 2026)",
                          url="https://doi.org/10.5281/zenodo.20084989", licence="CC BY 4.0"),
}


def state():
    return gpd.read_file(paths.BOUNDARY_GPKG).to_crs(paths.CRS).union_all()


def load_sets(glc: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    st = state()
    out = {}
    for key, s in SOURCES.items():
        if not s["file"].exists():
            print("missing", s["file"])
            continue
        if s["file"].suffix == ".xlsx":  # GSI export: 4 title rows, then a header row
            x = pd.read_excel(s["file"], header=4)
            lat = pd.to_numeric(x["LATITUDE"], errors="coerce")
            lon = pd.to_numeric(x["LONGITUDE"], errors="coerce")
            x = x[lat.between(28, 32) & lon.between(77, 82)]
            x = x.drop_duplicates(["LATITUDE", "LONGITUDE"])
            g = gpd.GeoDataFrame({"Triggering": (x["MATERIAL INVOLVED"].astype(str) + " "
                                                 + x["MOVEMENT TYPE"].astype(str)).values},
                                 geometry=gpd.points_from_xy(lon[x.index], lat[x.index]), crs=4326)
        else:
            g = gpd.read_file(s["file"])
        g = g.to_crs(paths.CRS)
        g["geometry"] = g.geometry.centroid if (g.geom_type != "Point").any() else g.geometry
        g = g[g.within(st)].copy()
        if key == "himalaya_rain":
            d, _ = cKDTree(np.c_[glc.geometry.x, glc.geometry.y]).query(np.c_[g.geometry.x, g.geometry.y])
            g = g[d > 1000]
        trig = next((c for c in ("Triggering", "Triggrd_by") if c in g), None)
        out[key] = gpd.GeoDataFrame({"set": key, "trigger": g[trig].astype(str) if trig else "",
                                     "geometry": g.geometry.values}, crs=paths.CRS)
    out["nrsc_all"] = pd.concat([out[k] for k in ("nrsc_2014", "nrsc_2017", "nrsc_2023") if k in out],
                                ignore_index=True).assign(set="nrsc_all")
    return out


def random_in_state(n: int, seed: int) -> np.ndarray:
    st = state()
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = st.bounds
    pts = []
    while len(pts) < n:
        x, y = rng.uniform(minx, maxx, 4 * n), rng.uniform(miny, maxy, 4 * n)
        ok = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=paths.CRS).within(st).values
        pts.extend(zip(x[ok], y[ok]))
    return np.array(pts[:n])


class Scorer:
    """Every map's score at given coordinates (continuous where the map has it)."""

    def __init__(self):
        o = paths.OUT
        self.rasters = {
            "FR, GLC ≤ 5 km": o / "fr_primary" / "LSI_FRn_sum.tif",
            "FR, GLC all points": o / "fr_all" / "LSI_FRn_sum.tif",
            "FR, physical factors only": o / "fr_primary_phys" / "LSI_FRn_sum.tif",
            "FR, Nepal-scar-trained": o / "scar_transfer" / "LSI_FRn_sum.tif",
            "RF, Nepal-scar-trained": o / "scar_transfer" / "rf_prob_240m.tif",
            "LR, Nepal-scar-trained": o / "scar_transfer" / "lr_prob_240m.tif",
            "XGB, Nepal-scar-trained": o / "scar_transfer" / "xgb_prob_240m.tif",
            # trained on the ISRO NRSC sets: in-sample on nrsc_*, independent on every other set
            "FR, ISRO-trained": o / "isro_trained" / "LSI_FRn_sum.tif",
            "RF, ISRO-trained": o / "isro_trained" / "rf_prob_240m.tif",
            "XGB, ISRO-trained": o / "isro_trained" / "xgb_prob_240m.tif",
        }
        res = paths.REPO / "results" / "uttarakhand_primary"
        self.fr = fr_lookup(pd.read_csv(o / "fr_primary" / "fr_class_table_17factor.csv"))
        self.scaler = joblib.load(res / "scaler.pkl")
        self.models = {f"{k.upper()}, GLC ≤ 5 km": joblib.load(res / f"{k}_model.pkl")
                       for k in ("rf", "lr", "xgb") if (res / f"{k}_model.pkl").exists()}

    def __call__(self, xy: np.ndarray) -> dict[str, np.ndarray]:
        x, y = xy[:, 0], xy[:, 1]
        out = {}
        for name, tif in self.rasters.items():
            if tif.exists():
                v = sample(tif, x, y).astype(float)
                v[(v <= -9998) | ~np.isfinite(v)] = np.nan
                if "prob" in tif.name:
                    v[v == 0] = np.nan  # 240 m grid cells outside the stride
                out[name] = v
        X = features_from_classes(classes_from_rasters(x, y), self.fr)
        ok = np.isfinite(X).all(1)
        for name, m in self.models.items():
            p = np.full(len(X), np.nan)
            if ok.any():  # none of the points may have all 17 classes (e.g. outside the state)
                p[ok] = m.predict_proba(self.scaler.transform(X[ok]))[:, 1]
            out[name] = p
        c = paths.CONT_DIR
        out["No fit: nearness to roads"] = -sample(c / "dist_roads_m.tif", x, y).astype(float)
        out["No fit: built-up land"] = (sample(c / "lulc_class.tif", x, y) == 3).astype(float)
        out["No fit: slope"] = sample(c / "slope_deg.tif", x, y).astype(float)
        return out


def zone_share(xy: np.ndarray, tif: Path) -> dict[str, float]:
    z = sample(tif, xy[:, 0], xy[:, 1])
    z = z[(z >= 1) & (z <= 5)]
    return {"very_high_pct": round(100 * float(np.mean(z == 5)), 1),
            "high_or_very_high_pct": round(100 * float(np.mean(z >= 4)), 1)}


def main(tag: str) -> None:
    out_dir = paths.OUT / "validation" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    glc = gpd.read_file(paths.OUT / "fr_primary" / "landslide_points.gpkg").to_crs(paths.CRS)
    sets = load_sets(glc)
    gpd.GeoDataFrame(pd.concat([g for k, g in sets.items() if k != "nrsc_all"], ignore_index=True),
                     crs=paths.CRS).to_file(
        paths.INV_DIR / "external_inventories.gpkg", layer="landslides", driver="GPKG")

    score = Scorer()
    bg = random_in_state(N_BG, SEED)
    s_bg = score(bg)
    pool = random_in_state(200_000, SEED + 1)

    rows, zrows, invrows = [], [], []
    for key, g in sets.items():
        xy = np.c_[g.geometry.x, g.geometry.y]
        meta = SOURCES.get(key, dict(year="2014, 2017, 2023", cite="ISRO NRSC inventories combined",
                                     url=SOURCES["nrsc_2014"]["url"], licence=SOURCES["nrsc_2014"]["licence"]))
        invrows.append({"set": key, "n_in_state": len(g), "year": meta["year"], "source": meta["cite"],
                        "url": meta["url"], "licence": meta["licence"]})
        d, _ = cKDTree(xy).query(pool)
        local = pool[(d >= 250) & (d <= 5000)][:N_BG]
        s_pos, s_loc = score(xy), score(local)
        for name in s_pos:
            rows.append({"set": key, "map": name, "n": int(np.isfinite(s_pos[name]).sum()),
                         "auc_vs_state": round(auc(s_pos[name], s_bg[name]), 3),
                         "auc_vs_local_5km": round(auc(s_pos[name], s_loc[name]), 3)})
        for zname, tif in (("FR, GLC ≤ 5 km", paths.OUT / "fr_primary" / "LSI_zones_5.tif"),
                           ("FR, Nepal-scar-trained", paths.OUT / "scar_transfer" / "LSI_zones_5.tif")):
            zrows.append({"set": key, "map": zname, **zone_share(xy, tif)})
        print(key, len(g), "done")

    # write the main tables now, so a failure in the extra checks below cannot lose them
    pd.DataFrame(rows).to_csv(out_dir / "external_auc.csv", index=False)
    pd.DataFrame(zrows).to_csv(out_dir / "external_zones.csv", index=False)
    pd.DataFrame(invrows).to_csv(out_dir / "external_inventories.csv", index=False)

    # GLC points vs NRSC: are the news points near mapped landslides?
    nrsc = sets["nrsc_all"]
    tree = cKDTree(np.c_[nrsc.geometry.x, nrsc.geometry.y])
    dg, _ = tree.query(np.c_[glc.geometry.x, glc.geometry.y])
    db, _ = tree.query(bg)
    near = []
    for km in (0.5, 1, 2, 5, 10):
        near.append({"within_km": km, "glc_points_pct": round(100 * float(np.mean(dg <= km * 1000)), 1),
                     "random_points_pct": round(100 * float(np.mean(db <= km * 1000)), 1)})
    near_df = pd.DataFrame(near)
    near_df.attrs["median_km"] = (float(np.median(dg) / 1000), float(np.median(db) / 1000))

    # NRSC 2023 by trigger: road-cut ("Anthropogenic") vs rainfall
    trig = []
    n23 = sets.get("nrsc_2023")
    if n23 is not None:
        for t, g in n23.groupby("trigger"):
            if len(g) < 30:
                continue
            xy = np.c_[g.geometry.x, g.geometry.y]
            s = score(xy)
            trig.append({"trigger": t, "n": len(g),
                         **{m: round(auc(s[m], s_bg[m]), 3) for m in
                            ("FR, GLC ≤ 5 km", "FR, Nepal-scar-trained", "No fit: nearness to roads")}})

    # no-fit baselines on the training points and on the Far-West Nepal scars
    rules = [m for m in s_bg if m.startswith("No fit")]
    base = {m: {"rule": m.removeprefix("No fit: ")} for m in rules}
    s_glc = score(np.c_[glc.geometry.x, glc.geometry.y])
    nep = paths.INV_DIR / "FarWestNepal_validation.gpkg"
    s_np = s_nn = None
    if nep.exists():
        ls = gpd.read_file(nep, layer="landslides").to_crs(paths.CRS)
        aoi = gpd.read_file(nep, layer="aoi").to_crs(paths.CRS).union_all()
        rng = np.random.default_rng(SEED)
        x0, y0, x1, y1 = aoi.bounds
        x, y = rng.uniform(x0, x1, 4 * N_BG), rng.uniform(y0, y1, 4 * N_BG)
        ok = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=paths.CRS).within(aoi).values
        nbg = np.c_[x[ok], y[ok]][:N_BG]
        s_np, s_nn = score(np.c_[ls.geometry.x, ls.geometry.y]), score(nbg)
    nrsc_xy = np.c_[sets["nrsc_all"].geometry.x, sets["nrsc_all"].geometry.y]
    s_nr = score(nrsc_xy)
    for m in rules:
        base[m]["uk_glc5"] = round(auc(s_glc[m], s_bg[m]), 3)
        base[m]["isro_mapped"] = round(auc(s_nr[m], s_bg[m]), 3)
        if s_np is not None:
            base[m]["nepal_ext"] = round(auc(s_np[m], s_nn[m]), 3)
    pd.DataFrame(base.values()).to_csv(out_dir / "nofit_baselines.csv", index=False)

    auc_df, zone_df, inv_df = pd.DataFrame(rows), pd.DataFrame(zrows), pd.DataFrame(invrows)
    auc_df.to_csv(out_dir / "external_auc.csv", index=False)
    zone_df.to_csv(out_dir / "external_zones.csv", index=False)
    inv_df.to_csv(out_dir / "external_inventories.csv", index=False)
    near_df.to_csv(out_dir / "glc_near_nrsc.csv", index=False)
    pd.DataFrame(trig).to_csv(out_dir / "nrsc2023_by_trigger.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "median_km_glc_to_nrsc": round(near_df.attrs["median_km"][0], 2),
        "median_km_random_to_nrsc": round(near_df.attrs["median_km"][1], 2),
        "n_background": N_BG}, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(inv_df.to_string(index=False))
        print(auc_df.pivot(index="map", columns="set", values="auc_vs_state").to_string())
        print(auc_df.pivot(index="map", columns="set", values="auc_vs_local_5km").to_string())
        print(zone_df.to_string(index=False))
        print(near_df.to_string(index=False), near_df.attrs["median_km"])
        print(pd.DataFrame(trig).to_string(index=False))
        print(pd.DataFrame(base.values()).to_string(index=False))



# ----------------------------------------------------------------------------- figures
def figures(tag: str) -> None:
    """Map of the ISRO inventories over both FR maps, and AUC per map per inventory."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    from uttarakhand import maps as M

    v = paths.OUT / "validation" / tag
    ext = gpd.read_file(paths.INV_DIR / "external_inventories.gpkg", layer="landslides")
    ext = ext[ext["set"].isin(["nrsc_2014", "nrsc_2017", "nrsc_2023", "chamoli_1999"])].to_crs(4326)
    ext = ext.loc[~ext.geometry.to_wkb().duplicated() | (ext["set"] == "chamoli_1999")]
    year_col = {"nrsc_2014": "#1d4ed8", "nrsc_2017": "#7c3aed", "nrsc_2023": "#111827", "chamoli_1999": "#db2777"}
    year_lab = {"nrsc_2014": "ISRO 2014", "nrsc_2017": "ISRO 2017", "nrsc_2023": "ISRO 2023",
                "chamoli_1999": "Chamoli 1999 quake"}
    zone = pd.read_csv(v / "external_zones.csv").set_index(["set", "map"])
    for name, tif, ttl, mapname in (
            ("UK_V02_isro_on_fr_glc", paths.OUT / "fr_primary" / "LSI_zones_5.tif",
             "Published landslides on the FR map trained on news points", "FR, GLC ≤ 5 km"),
            ("UK_V03_isro_on_fr_scar", paths.OUT / "scar_transfer" / "LSI_zones_5.tif",
             "Published landslides on the FR map trained on Nepal mapped scars", "FR, Nepal-scar-trained")):
        z = zone.loc[("nrsc_all", mapname)]
        fig = plt.figure(figsize=(10.5, 7.6))
        M.title(fig, ttl, f"{len(ext):,} satellite-mapped landslides (ISRO NRSC 2014/2017/2023; IIT Roorkee 1999). "
                f"{z.very_high_pct:.0f}% of the ISRO landslides fall in Very high, "
                f"{z.high_or_very_high_pct:.0f}% in High or Very high.")
        ax = M.base_axes(fig)
        arr = M.to_display(tif).astype(float)
        arr[(arr < 1) | (arr > 5)] = np.nan
        ax.imshow(arr - 1, extent=(M.W, M.E, M.S, M.N), cmap=ListedColormap(M.ZONE_COLORS), vmin=-0.5,
                  vmax=4.5, interpolation="nearest", zorder=1, alpha=0.85)
        M.outline(ax)
        for s, g in ext.groupby("set"):
            ax.scatter(g.geometry.x, g.geometry.y, s=4 if s != "chamoli_1999" else 10, c=year_col[s],
                       linewidths=0, zorder=12, alpha=0.8)
        M.north_arrow(ax)
        M.scale_bar(ax)
        lx, y = 0.72, 0.82
        fig.text(lx, 0.86, "Susceptibility", fontsize=10, fontweight="bold", color=M.NAVY)
        for c, n in reversed(list(zip(M.ZONE_COLORS, M.ZONE_NAMES))):
            fig.patches.append(Rectangle((lx, y - 0.012), 0.028, 0.026, transform=fig.transFigure,
                                         facecolor=c, edgecolor="#555", lw=0.6))
            fig.text(lx + 0.037, y, n, fontsize=8.6, va="center")
            y -= 0.048
        y -= 0.02
        fig.text(lx, y, "Mapped landslides", fontsize=10, fontweight="bold", color=M.NAVY)
        y -= 0.045
        for s, c in year_col.items():
            n = int((ext["set"] == s).sum())
            fig.text(lx + 0.014, y, "●", fontsize=9, va="center", ha="center", color=c)
            fig.text(lx + 0.037, y, f"{year_lab[s]} (n = {n:,})", fontsize=8.6, va="center")
            y -= 0.04
        M.save(fig, name)

    a = pd.read_csv(v / "external_auc.csv")
    sets = [("nrsc_all", "ISRO all"), ("nrsc_2014", "ISRO 2014"), ("nrsc_2017", "ISRO 2017"),
            ("nrsc_2023", "ISRO 2023"), ("chamoli_1999", "Chamoli 1999")]
    piv = a.pivot(index="map", columns="set", values="auc_vs_state")
    order = piv["nrsc_all"].sort_values().index
    fig, ax = plt.subplots(figsize=(10, 7.2), facecolor="white")
    ax.axvline(0.5, color="#9ca3af", ls="--", lw=1)
    cols = ["#0f766e", "#1d4ed8", "#7c3aed", "#111827", "#db2777"]
    marks = ["D", "o", "o", "o", "s"]
    for j, ((s, lab), c, mk) in enumerate(zip(sets, cols, marks)):
        ax.scatter(piv.loc[order, s], np.arange(len(order)) + (j - 2) * 0.12, s=60 if j == 0 else 26,
                   color=c, marker=mk, label=lab, zorder=3)
    ax.set_yticks(np.arange(len(order)), order)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("No fit"):
            t.set_color("#6b7280")
    ax.set_xlim(0.25, 1.0)
    ax.set_xlabel("AUC against random cells of the state (0.5 = no skill)")
    ax.set_title("Each map scored on landslides it never saw", fontsize=13, fontweight="bold",
                 color=M.NAVY, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(paths.FIG_DIR / "UK_V04_external_auc.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote UK_V04_external_auc.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="winter_ndvi")
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    if not a.figures_only:
        main(a.tag)
    figures(a.tag)
