"""Compare the ISRO-trained AUCs of every factor experiment with the 17-factor baseline.

Reads ``outputs_uttarakhand/isro_trained*/isro_auc.csv`` (made by ``isro_trained --add/--drop``)
and writes ``results/uttarakhand/model_improvement/factor_experiments.csv`` and ``.md``.
The headline test is "2023 -> 2014+2017": trained on one year's landslides, scored on
landslides from other years that are more than 250 m from any training landslide.
"""

from __future__ import annotations

import pandas as pd

from uttarakhand import paths

TESTS = {"2023 -> 2014+2017": "Back in time", "2014+2017 -> 2023": "Forward in time",
         "10 km block CV (mean of 5)": "10 km blocks", "glc_5km": "GLC news",
         "chamoli_1999": "Chamoli 1999", "himalaya_rain": "Himalaya rain",
         "nepal_scars (vs Nepal AOI)": "Nepal scars"}
MODELS = ["FR", "RF", "LR", "XGB"]
OUT = paths.RESULTS / "model_improvement"


def label(folder: str) -> str:
    tail = folder.removeprefix("isro_trained").strip("_")
    return tail.replace("_", " ") or "baseline (17 factors)"


def main() -> None:
    rows = []
    for d in sorted(paths.OUT.glob("isro_trained*")):
        f = d / "isro_auc.csv"
        if f.exists():
            t = pd.read_csv(f)
            rows.append(t[t.split.isin(TESTS) & t.model.isin(MODELS)].assign(run=label(d.name)))
    df = pd.concat(rows, ignore_index=True)
    wide = df.pivot_table(index=["run", "model"], columns="split", values="auc", sort=False)
    wide = wide[[c for c in TESTS if c in wide.columns]].rename(columns=TESTS)
    base = wide.loc["baseline (17 factors)"]
    delta = wide.sub(base, level="model").round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    wide.round(3).to_csv(OUT / "factor_experiments.csv")
    delta.to_csv(OUT / "factor_experiments_delta.csv")
    md = ["# Factor experiments, ISRO-trained models", "",
          "AUC per test; the change from the 17-factor baseline is in brackets.", ""]
    cols = list(wide.columns)
    md += ["| Run | Model | " + " | ".join(cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for (run, model), r in wide.iterrows():
        cells = [f"{r[c]:.3f}" + ("" if run.startswith("baseline") else f" ({delta.loc[(run, model), c]:+.3f})")
                 for c in cols]
        md.append(f"| {run} | {model} | " + " | ".join(cells) + " |")
    (OUT / "factor_experiments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
