"""Chart tables for the supervisor dashboard, copied from the committed result tables.

    python -m uttarakhand.dashboard_data      (after uttarakhand.dashboard_prep)

Writes small aggregate CSVs (no coordinates) to ``outputs_uttarakhand/dashboard_maps/data/``.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from uttarakhand import paths

R = paths.REPO / "results" / "uttarakhand"
M = paths.OUT / "dashboard_maps"
D = M / "data"
NAMES = {"FR": "Frequency Ratio", "LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost"}


def main():
    D.mkdir(parents=True, exist_ok=True)
    stats = json.loads((M / "stats.json").read_text(encoding="utf-8"))
    spec = json.loads((paths.OUT / "qgis_spec.json").read_text(encoding="utf-8"))
    out = {}

    e = pd.read_csv(R / "model_improvement" / "factor_experiments.csv")
    a = e[e.run == "baseline (17 factors)"].set_index("model")["Back in time"]
    b = e[e.run == "plus aspect plan curv profile curv local relief"].set_index("model")["Back in time"]
    out["models"] = pd.DataFrame([{"model": n, "auc_17": a[k], "auc_21": b[k]} for k, n in NAMES.items()])

    x = pd.read_csv(R / "validation" / "premonsoon_ndvi" / "external_auc.csv")
    x = x[x["set"] == "nrsc_all"].set_index("map").auc_vs_state
    out["news_auc"] = pd.DataFrame([{"map": n, "auc": x[f"{k}, GLC ≤ 5 km"]} for k, n in NAMES.items()]
                                   + [{"map": "Slope alone", "auc": x["No fit: slope"]}])

    z = stats["zones"]["fr_news17"]
    out["news_zones"] = pd.DataFrame({"zone": ["Very low", "Low", "Moderate", "High", "Very high"],
                                      "area_pct": z["area_pct"], "isro_pct": z["isro_all"]["pct"]})

    g = pd.read_csv(R / "isro_region_holdout" / "region_holdout_auc.csv")
    g = g[(g.test == "region") & g.model.isin(["XGB", "No fit: slope"])].copy()
    g["region"] = g.split.str.replace("hold out ", "").str.title()
    g["model"] = g.model.replace({"XGB": "XGBoost", "No fit: slope": "Slope alone"})
    out["regions"] = g[["region", "model", "n_test", "auc", "auc_lo", "auc_hi"]]

    p = pd.read_csv(R / "dashboard" / "road_proximity.csv")
    short = {"Random cells in the state": "Whole state (random cells)", "GLC news points (≤ 5 km, training)": "News reports (NASA GLC)",
             "GSI field-validated (Bhusanket)": "GSI field survey", "ISRO NRSC 2014": "ISRO 2014",
             "ISRO NRSC 2017": "ISRO 2017", "ISRO NRSC 2023": "ISRO 2023"}
    p = p[p.inventory.isin(short)].copy()
    p["inventory"] = p.inventory.map(short)
    assert len(p) == 6
    out["roads"] = p[["inventory", "n", "within_250m_pct"]]

    txt = (R / "model_improvement" / "robustness.md").read_text(encoding="utf-8")
    part = txt.split("Background: all state cells.")[1].split("Background:")[0]
    out["distance"] = pd.DataFrame([{"distance": m[0].replace("-", " to ").replace("> ", "Over "), "auc": float(m[4]), "n": int(m[5])}
                                    for m in re.findall(r"\| ([^|]*km) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| (\d+) \|", part)])
    assert len(out["distance"]) == 4

    layer = {"altitude": "04 Altitude", "faults_dist": "11 Distance to faults (GEM)", "geology": "08 Geology (GLiM lithology)",
             "rainfall": "01 Rainfall (CHIRPS 1991-2020 mean annual)", "slope": "03 Slope", "aspect": "X01 Aspect"}
    rain = {1: "378-984 mm", 2: "984-1,140 mm", 3: "1,140-1,230 mm", 4: "1,230-1,350 mm", 5: "1,350-1,990 mm"}
    asp = {"N": "North", "NE": "North-east", "E": "East", "SE": "South-east", "S": "South", "SW": "South-west",
           "W": "West", "NW": "North-west", "Flat": "Flat"}
    rows = []
    for f, name in layer.items():
        for k, _, lab in next(r for r in spec["rasters"] if r["name"] == name)["classes"]:
            area, n, fr = stats["fr"][f][str(k)]
            lab = rain[k] if f == "rainfall" else re.split(r" \((?:ISRO )?FR", lab)[0]
            lab = asp[lab] if f == "aspect" else lab
            if area >= 0.1:
                rows.append({"key": f"{f}-{k}", "factor": f, "class": lab, "area_pct": area, "landslides": int(n), "fr": fr})
    out["fr"] = pd.DataFrame(rows)

    rep = (paths.REPO / "results" / "aizawl_17fr" / "model_metrics_report.txt").read_text(encoding="utf-8")
    loo = [float(v) for v in re.findall(r"LOOCV AUC\s+\(buffered, r=1km\) : ([\d.]+)", rep)]
    rule = pd.read_csv(R / "compare" / "compare_builtup.csv").set_index("study").loc["Aizawl", "builtup_rule_auc"]
    assert len(loo) == 3
    out["aizawl"] = pd.DataFrame({"map": ["Random Forest", "Logistic Regression", "XGBoost", "Rule: is it built-up land?"],
                                  "auc": [round(v, 3) for v in loo] + [rule]})
    out["inventory"] = pd.DataFrame([{"source": "ISRO", "n": stats["n"]["isro_all"]}, {"source": "News", "n": stats["n"]["glc79"]}])
    for k, d in out.items():
        d.to_csv(D / f"{k}.csv", index=False)
        print(f"== {k}\n{d.to_string(index=False)}")


if __name__ == "__main__":
    main()
