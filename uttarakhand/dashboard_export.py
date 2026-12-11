"""Collect the results into small CSVs for the supervisor dashboard.

Writes ``outputs_uttarakhand/dashboard/*.csv``. Every number comes from a result file
written by fr.py, ml_eval.py, scar_transfer.py or the Aizawl run already in the repo.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from uttarakhand import paths
from uttarakhand.classify import FACTORS, apply_scheme
from uttarakhand.fr import auc, sample

OUT = paths.OUT / "dashboard"


def _json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _aizawl_loocv() -> dict:
    txt = (paths.REPO / "results" / "aizawl_17fr" / "model_metrics_report.txt").read_text(encoding="utf-8")
    vals = [float(v) for v in re.findall(r"LOOCV AUC\s+\(buffered, r=1km\) : ([0-9.]+)", txt)]
    return dict(zip(["rf", "lr", "xgb"], vals))


CHECKS = ["success", "pred", "loocv", "nepal_ext", "nepal_cv", "uk_glc5", "uk_glc_all", "isro_mapped", "gsi_field"]

# validate_external.py map names -> metrics row ids
VALIDATION_ROWS = {
    "FR, GLC ≤ 5 km": "glc5-fr", "FR, GLC all points": "glcall-fr", "FR, physical factors only": "phys-fr",
    "RF, GLC ≤ 5 km": "glc5-rf", "LR, GLC ≤ 5 km": "glc5-lr", "XGB, GLC ≤ 5 km": "glc5-xgb",
    "FR, Nepal-scar-trained": "scar-fr", "RF, Nepal-scar-trained": "scar-rf",
    "LR, Nepal-scar-trained": "scar-lr", "XGB, Nepal-scar-trained": "scar-xgb",
    "FR, ISRO-trained": "isro-fr", "RF, ISRO-trained": "isro-rf", "XGB, ISRO-trained": "isro-xgb",
    "No fit: nearness to roads": "base-road", "No fit: built-up land": "base-builtup", "No fit: slope": "base-slope",
}


def validation_dir() -> Path | None:
    """The newest outputs_uttarakhand/validation/<tag>/ (validate_external.py)."""
    d = paths.OUT / "validation"
    runs = sorted((p for p in d.glob("*/") if (p / "external_auc.csv").exists()),
                  key=lambda p: (p / "external_auc.csv").stat().st_mtime) if d.exists() else []
    return runs[-1] if runs else None


def metrics() -> pd.DataFrame:
    """One row per (design, model); columns are the validation checks (AUC)."""
    rows: dict[str, dict] = {}

    def add(row_id, study, design, model, check, value, n=None):
        if value is None:
            return
        r = rows.setdefault(row_id, dict(row_id=row_id, study=study, design=design, model=model,
                                         n_train_points=n))
        r[check] = round(float(value), 3)

    az = _json(paths.REPO / "data" / "fr_results_17factor.json").get("auc", {})
    d = "Aizawl, 22 points"
    add("az-fr", "Aizawl", d, "FR", "success", az.get("train_mannwhitney"), 15)
    add("az-fr", "Aizawl", d, "FR", "pred", az.get("holdout_mannwhitney"), 15)
    for k, v in _aizawl_loocv().items():
        add(f"az-{k}", "Aizawl", d, k.upper(), "loocv", v, 22)

    names = {"primary": ("glc5", "GLC points ≤ 5 km"), "all": ("glcall", "GLC points, all"),
             "primary_phys": ("phys", "GLC ≤ 5 km, physical factors only")}
    for tag, (key, design) in names.items():
        r = _json(paths.OUT / f"fr_{tag}" / "fr_results.json")
        if not r:
            continue
        rid = f"{key}-fr"
        add(rid, "Uttarakhand", design, "FR", "success", r["auc_success_train"], r["n_train"])
        add(rid, "Uttarakhand", design, "FR", "pred", r["auc_prediction_test"], r["n_train"])
        add(rid, "Uttarakhand", design, "FR", "nepal_ext", r.get("auc_external_nepal"), r["n_train"])
        m = _json(paths.REPO / "results" / f"uttarakhand_{tag}" / "metrics_summary.json")
        for k in ("rf", "lr", "xgb"):
            if k in m:
                add(f"{key}-{k}", "Uttarakhand", design, k.upper(), "loocv", m[k].get("loocv_auc"), r["n_landslides"])
                add(f"{key}-{k}", "Uttarakhand", design, k.upper(), "nepal_ext", m[k].get("auc_external_nepal"), r["n_landslides"])

    s = _json(paths.OUT / "scar_transfer" / "scar_results.json")
    if s:
        d = "Nepal mapped scars → Uttarakhand"
        for k in ("fr", "rf", "lr", "xgb"):
            rid = f"scar-{k}"
            add(rid, "Uttarakhand", d, k.upper(), "nepal_cv", s["nepal_cv_auc"][k]["mean"], s["n_scars"])
            src = s["uk_glc"] if k == "fr" else s["ml"][k]
            fld = "auc_fr" if k == "fr" else "auc"
            add(rid, "Uttarakhand", d, k.upper(), "uk_glc5", src["primary"][fld], s["n_scars"])
            add(rid, "Uttarakhand", d, k.upper(), "uk_glc_all", src["all"][fld], s["n_scars"])
    # ISRO-trained (isro_trained.py): "ISRO mapped" holds the honest cross-period test,
    # trained on 2023 and scored on 2014+2017 (in-sample on nrsc_all otherwise)
    ia = paths.OUT / "isro_trained" / "isro_auc.csv"
    if ia.exists():
        t = pd.read_csv(ia)
        d = "ISRO NRSC mapped landslides (2014/2017/2023)"
        for k in ("FR", "RF", "LR", "XGB"):
            rid = f"isro-{k.lower()}"
            sel = lambda test, split: t[(t.test == test) & (t.split == split) & (t.model == k)].auc
            a = sel("time", "2023 -> 2014+2017")
            add(rid, "Uttarakhand", d, k, "isro_mapped", a.iloc[0] if len(a) else None, 6825)
            for split, check in (("nepal_scars (vs Nepal AOI)", "nepal_ext"), ("glc_5km", "uk_glc5"),
                                 ("glc_all", "uk_glc_all")):
                a = sel("independent", split)
                add(rid, "Uttarakhand", d, k, check, a.iloc[0] if len(a) else None, 6825)
    v = validation_dir()
    if v is not None:
        ext = pd.read_csv(v / "external_auc.csv")
        nrsc = ext[ext["set"] == "nrsc_all"].set_index("map")["auc_vs_state"]
        gsi = ext[ext["set"] == "gsi_field"].set_index("map")["auc_vs_state"]
        for name, rid in VALIDATION_ROWS.items():
            if rid in rows and name in nrsc and not rid.startswith(("isro-", "base-")):
                rows[rid]["isro_mapped"] = round(float(nrsc[name]), 3)
        b = v / "nofit_baselines.csv"
        if b.exists():
            labels = {"nearness to roads": ("road", "Near-road rule (closer = higher)"),
                      "built-up land": ("builtup", "Built-up rule (WorldCover built-up = 1)"),
                      "slope": ("slope", "Slope alone (steeper = higher)")}
            for _, r in pd.read_csv(b).iterrows():
                key, model = labels.get(r["rule"], (r["rule"], r["rule"]))
                rid = f"base-{key}"
                for c in ("uk_glc5", "isro_mapped", "nepal_ext"):
                    if c in r and pd.notna(r[c]):
                        add(rid, "Uttarakhand", "No-fit baseline (nothing trained)", model, c, r[c], 0)
        for name, rid in VALIDATION_ROWS.items():
            if rid in rows and name in gsi:
                rows[rid]["gsi_field"] = round(float(gsi[name]), 3)
    cb = paths.RESULTS / "compare" / "compare_builtup.csv" if hasattr(paths, "RESULTS") else None
    if cb is not None and cb.exists():
        a = pd.read_csv(cb).set_index("study")
        add("az-base-builtup", "Aizawl", "No-fit baseline (nothing trained)",
            "Built-up rule (LULC built-up = 1)", "pred", a.loc["Aizawl", "builtup_rule_auc"], 0)
    df = pd.DataFrame(list(rows.values()))
    for c in CHECKS:
        if c not in df:
            df[c] = np.nan
    return df[["row_id", "study", "design", "model", "n_train_points", *CHECKS]]


def road_proximity() -> pd.DataFrame:
    """Share of each inventory within 100 / 250 / 1,000 m of an OSM road, against random cells."""
    roads = paths.CONT_DIR / "dist_roads_m.tif"
    sets = {"Random cells in the state": None,
            "GLC news points (≤ 5 km, training)": paths.OUT / "fr_primary" / "landslide_points.gpkg",
            "GSI field-validated (Bhusanket)": "gsi_field", "ISRO NRSC 2023": "nrsc_2023",
            "ISRO NRSC 2017": "nrsc_2017", "ISRO NRSC 2014": "nrsc_2014",
            "Chamoli 1999 earthquake (IIT Roorkee)": "chamoli_1999"}
    ext = gpd.read_file(paths.INV_DIR / "external_inventories.gpkg", layer="landslides")
    st = gpd.read_file(paths.BOUNDARY_GPKG).to_crs(paths.CRS).union_all()
    rows = []
    for name, src in sets.items():
        if src is None:
            rng = np.random.default_rng(7)
            minx, miny, maxx, maxy = st.bounds
            x, y = rng.uniform(minx, maxx, 60000), rng.uniform(miny, maxy, 60000)
            ok = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=paths.CRS).within(st).values
            x, y = x[ok][:20000], y[ok][:20000]
        else:
            g = gpd.read_file(src) if isinstance(src, Path) else ext[ext["set"] == src]
            g = g.to_crs(paths.CRS)
            x, y = g.geometry.x.values, g.geometry.y.values
        d = sample(roads, x, y).astype(float)
        d = d[np.isfinite(d)]
        rows.append(dict(inventory=name, n=len(d), **{f"within_{m}m_pct": round(100 * float(np.mean(d <= m)), 1)
                                                      for m in (100, 250, 1000)}))
    return pd.DataFrame(rows)


def gsi_zones() -> pd.DataFrame:
    v = validation_dir()
    z = pd.read_csv(v / "external_zones.csv")
    return z[z["set"] == "gsi_field"].drop(columns="set")


def fr_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_csv(paths.OUT / "fr_primary" / "fr_class_table_17factor.csv")
    p = p[["factor", "factor_title", "class", "label", "area_pct", "N_i_train", "FR", "FRn"]]
    s = pd.read_csv(paths.OUT / "scar_transfer" / "fr_class_table_nepal_scars.csv")
    both = p.merge(s[["factor", "class", "area_pct", "N_scars", "FR"]].rename(
        columns={"area_pct": "nepal_area_pct", "FR": "FR_scars"}), on=["factor", "class"], how="left")
    both["key"] = both.factor + ":" + both["class"].astype(str)
    for c in ("area_pct", "FR", "FRn", "nepal_area_pct", "FR_scars"):
        both[c] = both[c].round(3)
    return both, s


def zones() -> pd.DataFrame:
    zp = pd.read_csv(paths.OUT / "fr_primary" / "zone_summary.csv")
    zs = pd.read_csv(paths.OUT / "scar_transfer" / "zone_summary.csv")
    tot = zp.landslides_all.sum()
    out = pd.DataFrame({
        "zone": zp.zone,
        "glc_model_area_pct": zp.area_pct.round(1),
        "glc_model_glc_pct": (100 * zp.landslides_all / tot).round(1),
        "glc_model_nepal_scars_pct": zp.get("nepal_landslides_pct", pd.Series([np.nan] * 5)).round(1),
        "scar_model_area_pct": zs.area_pct.round(1),
        "scar_model_glc_pct": zs.glc_primary_pct.round(1),
        "scar_model_nepal_scars_pct": zs.nepal_scars_pct.round(1),
    })
    return out


def nepal_factor_diag() -> pd.DataFrame:
    """Per factor: how well the raw factor and its GLC-trained FR weight separate the Nepal
    scars from their AOI (AUC > 0.5 = scars score higher)."""
    scheme = _json(paths.OUT / "class_scheme.json")
    tab = pd.read_csv(paths.OUT / "fr_primary" / "fr_class_table_17factor.csv")
    sc = pd.read_csv(paths.OUT / "scar_transfer" / "fr_class_table_nepal_scars.csv")
    nep = paths.INV_DIR / "FarWestNepal_validation.gpkg"
    ls = gpd.read_file(nep, layer="landslides")
    aoi = gpd.read_file(nep, layer="aoi").union_all()
    rng = np.random.default_rng(1)
    minx, miny, maxx, maxy = aoi.bounds
    px, py = rng.uniform(minx, maxx, 60000), rng.uniform(miny, maxy, 60000)
    ins = gpd.GeoSeries(gpd.points_from_xy(px, py), crs=paths.CRS).within(aoi).values
    px, py = px[ins][:20000], py[ins][:20000]
    lx, ly = ls.geometry.x.values, ls.geometry.y.values
    rows = []
    for f in FACTORS:
        vp = sample(paths.CONT_DIR / f"{f.source}.tif", lx, ly).astype("float32")
        vn = sample(paths.CONT_DIR / f"{f.source}.tif", px, py).astype("float32")
        cp, cn = apply_scheme(f, vp, scheme[f.key]), apply_scheme(f, vn, scheme[f.key])
        g = dict(zip(tab[tab.factor == f.key]["class"], tab[tab.factor == f.key].FR))
        n = dict(zip(sc[sc.factor == f.key]["class"], sc[sc.factor == f.key].FR))
        row = dict(factor=f.key, factor_title=f.title,
                   auc_glc_weights=round(auc(np.vectorize(lambda k: g.get(k, 0.0))(cp),
                                             np.vectorize(lambda k: g.get(k, 0.0))(cn)), 3),
                   auc_scar_weights=round(auc(np.vectorize(lambda k: n.get(k, 0.0))(cp),
                                              np.vectorize(lambda k: n.get(k, 0.0))(cn)), 3))
        if f.kind != "categorical":
            ok_p, ok_n = np.isfinite(vp), np.isfinite(vn)
            row["auc_raw_value"] = round(auc(vp[ok_p], vn[ok_n]), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def inventory() -> pd.DataFrame:
    inv = gpd.read_file(paths.INVENTORY_GPKG)
    acc = inv.accuracy_m.map(lambda a: "unknown" if pd.isna(a) else
                             ("≤ 1 km" if a <= 1000 else ("1-5 km" if a <= 5000 else
                              ("5-10 km" if a <= 10000 else ("10-25 km" if a <= 25000 else "> 25 km")))))
    t = inv.assign(accuracy=acc).groupby(["source", "accuracy"]).size().rename("n").reset_index()
    order = ["≤ 1 km", "1-5 km", "5-10 km", "10-25 km", "> 25 km", "unknown"]
    t["order"] = t.accuracy.map(order.index)
    t["in_primary"] = t.accuracy.isin(["≤ 1 km", "1-5 km"])
    return t.sort_values(["order", "source"]).drop(columns="order")


def importance() -> pd.DataFrame:
    s = _json(paths.OUT / "scar_transfer" / "scar_results.json")
    imp = s.get("ml", {}).get("xgb", {}).get("importance", {})
    rf = s.get("ml", {}).get("rf", {}).get("importance", {})
    titles = {f.key: f.title for f in FACTORS}
    return pd.DataFrame([dict(factor=k, factor_title=titles[k], xgb=round(v, 4), rf=round(rf.get(k, 0), 4))
                         for k, v in imp.items()]).sort_values("xgb", ascending=False)


# set by hand while the job runs (python -m uttarakhand.ndvi_season premonsoon)
NDVI_STATUS = ("Sentinel-2 Mar-May 2021 median, running. 18 of 20 Sentinel-2 tiles done; 44RNU has 6 of 8 scenes, 44RNV (the last) to go. "
               "As of 14:40 IST, 11 Dec: expected to finish about 15:45-16:00 IST, then the pipeline and validation rerun if it has fewer gaps than winter (24.5% of the state)")


def progress() -> pd.DataFrame:
    """Pipeline stages; 'done' only when the stage's output exists on disk."""
    O, R = paths.OUT, paths.REPO / "results"
    steps = [
        ("1", "Study area", "State + 13 districts (geoBoundaries), 30 m UTM 44N grid", paths.MASK_TIF),
        ("2", "Inventory", "NASA GLC + OSM points; Far-West Nepal mapped scars as external test", paths.INVENTORY_GPKG),
        ("3", "Terrain factors", "Copernicus 30 m DEM; slope, TRI, TWI, SPI, STI, drainage, geomorphons (GDAL + GRASS in QGIS)", paths.CONT_DIR / "twi.tif"),
        ("4", "Climate, hazard, land factors", "CHIRPS rainfall, USGS quakes, GEM faults, GGMplus gravity, GLiM, SoilGrids, WorldCover, OSM roads", paths.CONT_DIR / "dist_roads_m.tif"),
        ("5", "NDVI", "Sentinel-2 L2A Nov-Feb median; winter snow and shadow gaps filled", paths.CONT_DIR / "ndvi.tif"),
        ("6", "17 factor classes", "Aizawl class scheme, breaks adapted to Uttarakhand", O / "class_scheme.json"),
        ("7", "Frequency Ratio", "FR table, LSI = sum FRn, 5 Jenks zones, success/prediction AUC", O / "fr_primary" / "fr_results.json"),
        ("8", "ML: RF / LR / XGBoost", "lsi_pipeline with 1 km buffered LOOCV, 240 m prediction grid", R / "uttarakhand_primary" / "metrics_summary.json"),
        ("9", "Sensitivity: all points", "Same pipeline with all 187 GLC points", R / "uttarakhand_all" / "metrics_summary.json"),
        ("10", "Ablation: physical factors only", "FR without roads and land cover (reporting bias)", O / "fr_primary_phys" / "fr_results.json"),
        ("11", "Scar-trained variant", "FR + ML trained on 12,356 mapped scars, applied to Uttarakhand", O / "scar_transfer" / "scar_results.json"),
        ("12", "Maps", "Presentation-style maps with north arrow, scale bar and graticule", O / "figures" / "UK_Z01_FR_LSI_primary.png"),
        ("13", "QGIS project", "Uttarakhand_LSI.qgz with styled layers and a print layout", O / "Uttarakhand_LSI.qgz"),
        ("14", "Compare with Aizawl", "Same method in both areas: scores, factors, zones, reporting bias (compare_aizawl.py)",
         paths.RESULTS / "compare" / "comparison.md"),
        ("15", "Validate against published inventories", "ISRO NRSC 2014/2017/2023 mapped landslides, 1999 Chamoli earthquake polygons (validate_external.py)",
         O / "validation"),
    ]
    rows = [dict(step=a, stage=b, detail=c, status="done" if Path(d).exists() else "pending") for a, b, c, d in steps]
    rows += [
    ]
    O = paths.OUT
    rows += [dict(step=a, stage=b, detail=c, status="done" if Path(d).exists() else "pending") for a, b, c, d in [
        ("16", "Train on a mapped inventory", "FR/RF/LR/XGB retrained on 6,825 ISRO NRSC landslides; temporal and 10 km block hold-outs (isro_trained.py)",
         O / "isro_trained" / "isro_results.json"),
        ("17", "Validate on GSI field inventory", "5,420 GSI Bhusanket field-validated landslides scored against every map and no-fit rule; QGIS layer with all GSI fields (gsi_layer.py)",
         O / "inventory" / "gsi_landslides.gpkg"),
    ]]
    rows += [
        dict(step="18", stage="Pre-monsoon NDVI rerun", detail=NDVI_STATUS, status="pending"),
        dict(step="19", stage="Compare with GSI's susceptibility map", detail="GSI NLSM map on Bhusanket needs a token; validate_gsi.py is ready once the map can be downloaded", status="next"),
    ]
    return pd.DataFrame(rows)


def data_sources() -> pd.DataFrame:
    rows = [
        ("Inventory (training)", "NASA Global Landslide Catalog", "points, 1-50 km location accuracy", "Public domain (NASA)"),
        ("Inventory (external test / scar variant)", "Far-West Nepal inventory, Zenodo 10.5281/zenodo.4290100", "12,356 mapped scars", "CC BY 4.0"),
        ("Boundary", "geoBoundaries IND ADM1/ADM2", "vector", "CC BY 2.5 IN"),
        ("Elevation and terrain", "Copernicus GLO-30 DEM", "30 m", "Copernicus licence (free)"),
        ("Rainfall", "CHIRPS v2.0 annual, 1991-2020 mean", "~5 km", "Public domain"),
        ("Earthquakes", "USGS FDSN catalogue, M >= 4, 1970-2025", "1,055 events, IDW", "Public domain"),
        ("Faults", "GEM Global Active Faults", "vector", "CC BY-SA 4.0"),
        ("Gravity", "GGMplus gravity disturbance (Hirt et al. 2013)", "~200 m", "Free for research"),
        ("Geology", "GLiM (Hartmann & Moosdorf 2012)", "vector", "Personal research use; not redistributed"),
        ("Soil", "ISRIC SoilGrids 2.0 texture", "250 m", "CC BY 4.0"),
        ("Land cover", "ESA WorldCover 2021", "10 m", "CC BY 4.0"),
        ("NDVI", "Sentinel-2 L2A (Planetary Computer)", "10 m, resampled", "Copernicus licence (free)"),
        ("Roads", "OpenStreetMap (Geofabrik India + Nepal)", "vector", "ODbL"),
        ("Inventory (ISRO-trained variant, validation)", "ISRO NRSC landslide inventories 2014, 2017, 2023 (Bhuvan)", "6,825 mapped landslides", "Free to view; not redistributed"),
        ("Inventory (validation, GSI field)", "GSI Bhusanket landslide inventory, Uttarakhand (Excel download, 11 Dec 2026)", "5,420 field-validated points", "GSI public download; not redistributed"),
        ("Inventory (validation, Chamoli 1999)", "1999 Chamoli earthquake landslides (IIT Roorkee)", "73 polygons", "Research data"),
    ]
    return pd.DataFrame(rows, columns=["layer", "source", "resolution", "licence"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics().to_csv(OUT / "metrics.csv", index=False)
    both, _ = fr_tables()
    both.to_csv(OUT / "fr_table.csv", index=False)
    zones().to_csv(OUT / "zones.csv", index=False)
    nepal_factor_diag().to_csv(OUT / "nepal_factor_diag.csv", index=False)
    inventory().to_csv(OUT / "inventory.csv", index=False)
    importance().to_csv(OUT / "importance_scar.csv", index=False)
    progress().to_csv(OUT / "progress.csv", index=False)
    road_proximity().to_csv(OUT / "road_proximity.csv", index=False)
    gsi_zones().to_csv(OUT / "gsi_zones.csv", index=False)
    data_sources().to_csv(OUT / "data_sources.csv", index=False)
    for p in sorted(OUT.glob("*.csv")):
        print(p.name, len(pd.read_csv(p)), "rows")


if __name__ == "__main__":
    main()
