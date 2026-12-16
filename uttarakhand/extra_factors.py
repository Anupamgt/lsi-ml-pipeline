"""Candidate factors for the model-improvement experiments (not part of the 17-factor stack).

| factor          | source                                     | how                                          |
|-----------------|--------------------------------------------|----------------------------------------------|
| aspect_class    | Copernicus DEM (``elevation_m``)           | gdaldem aspect -> flat + 8 compass sectors   |
| plan_curv       | DEM                                        | Zevenbergen & Thorne (1987), 1/100 m         |
| profile_curv    | DEM                                        | Zevenbergen & Thorne (1987), 1/100 m         |
| local_relief_m  | DEM                                        | max - min elevation in a 510 m window        |
| rx1day_mm       | CHIRPS v2.0 daily 0.05 deg, 1991-2020 (IRI)| mean annual maximum 1-day rainfall           |
| rx3day_mm       | CHIRPS daily                               | mean annual maximum 3-day rainfall           |
| heavy_days      | CHIRPS daily                               | mean days a year with >= 64.5 mm (IMD heavy) |

Continuous rasters go to ``outputs_uttarakhand/continuous`` on the shared 30 m grid; class
rasters go to ``outputs_uttarakhand/factors_extra`` and their breaks to
``class_scheme_extra.json``. ``isro_trained --add`` picks them up.

    python -m uttarakhand.extra_factors download   # CHIRPS daily subsets (~7 MB a year)
    python -m uttarakhand.extra_factors build      # continuous + class rasters
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.ndimage import maximum_filter, minimum_filter

from uttarakhand import paths
from uttarakhand.classify import Factor, apply_scheme, read_cont
from uttarakhand.other_factors import to_grid, write
from uttarakhand.terrain import CO, run

C = paths.CONT_DIR
EXTRA_DIR = paths.OUT / "factors_extra"
SCHEME_JSON = paths.OUT / "class_scheme_extra.json"
CHIRPS_DIR = paths.RAW / "chirps_daily"
YEARS = range(1991, 2021)
# State + Far-West Nepal AOI, with a margin of one CHIRPS cell.
LON, LAT = (77.4, 81.6), (28.6, 31.5)
IRI = ("https://iridl.ldeo.columbia.edu/SOURCES/.UCSB/.CHIRPS/.v2p0/.daily-improved/.global/.0p05/.prcp/"
       "X/{x0}/{x1}/RANGEEDGES/Y/{y0}/{y1}/RANGEEDGES/T/(1%20Jan%20{yr})/(31%20Dec%20{yr})/RANGEEDGES/data.nc")
HEAVY_MM = 64.5
RELIEF_WIN = 17     # 17 x 30 m = 510 m
ASPECT_NAMES = {1: "Flat", 2: "N", 3: "NE", 4: "E", 5: "SE", 6: "S", 7: "SW", 8: "W", 9: "NW"}


def _raster(name: str) -> str:
    # isro_trained joins ``paths.CLASS_DIR / f.raster``; an absolute path wins that join.
    return str(EXTRA_DIR / name)


EXTRA_FACTORS: list[Factor] = [
    Factor("aspect", "Aspect", "aspect_class", _raster("X01_Aspect_classes.tif"), "categorical",
           cat_names=ASPECT_NAMES),
    Factor("plan_curv", "Plan curvature", "plan_curv", _raster("X02_PlanCurv_quantile5.tif"),
           "quantile", unit="1/100 m"),
    Factor("profile_curv", "Profile curvature", "profile_curv", _raster("X03_ProfileCurv_quantile5.tif"),
           "quantile", unit="1/100 m"),
    Factor("local_relief", "Local relief (510 m window)", "local_relief_m",
           _raster("X04_LocalRelief_quantile5.tif"), "quantile", unit="m"),
    Factor("rx1day", "Max 1-day rainfall (CHIRPS daily, 1991-2020 mean)", "rx1day_mm",
           _raster("X05_Rx1day_quantile5.tif"), "quantile", unit="mm"),
    Factor("rx3day", "Max 3-day rainfall (CHIRPS daily, 1991-2020 mean)", "rx3day_mm",
           _raster("X06_Rx3day_quantile5.tif"), "quantile", unit="mm"),
    Factor("heavy_days", "Heavy-rain days >= 64.5 mm a year (CHIRPS daily)", "heavy_days",
           _raster("X07_HeavyDays_quantile5.tif"), "quantile", unit="days/yr"),
]
DEM_KEYS = ("aspect", "plan_curv", "profile_curv", "local_relief")


# ----------------------------------------------------------------------------- DEM factors
def aspect() -> None:
    out = C / "aspect_class.tif"
    if out.exists():
        return
    raw = paths.WORK / "aspect_deg.tif"
    if not raw.exists():
        run([paths.gdal_exe("gdaldem"), "aspect", str(C / "elevation_m.tif"), str(raw),
             "-zero_for_flat", "-compute_edges", *CO])
    with rasterio.open(raw) as s, rasterio.open(C / "slope_deg.tif") as sl:
        prof = s.profile | dict(dtype="uint8", nodata=0, predictor=1)
        with rasterio.open(out, "w", **prof) as d:
            for _, win in s.block_windows(1):
                a = s.read(1, window=win).astype("float32")
                slope = sl.read(1, window=win)
                bad = a == s.nodata if s.nodata is not None else np.zeros(a.shape, bool)
                cls = (np.floor(((a + 22.5) % 360) / 45).astype("uint8") + 2)
                cls[(a == 0) | (slope < 2)] = 1     # flat: no defined aspect
                cls[bad] = 0
                d.write(cls, 1, window=win)
    print("wrote aspect_class")


def curvature_relief() -> None:
    """Plan/profile curvature (Zevenbergen & Thorne) and local relief, in strips with a halo."""
    outs = {k: C / f"{k}.tif" for k in ("plan_curv", "profile_curv", "local_relief_m")}
    if all(p.exists() for p in outs.values()):
        return
    halo = RELIEF_WIN // 2
    with rasterio.open(C / "elevation_m.tif") as src:
        h, w, L = src.height, src.width, src.res[0]
        prof = src.profile | dict(dtype="float32", nodata=-9999.0, compress="deflate",
                                  predictor=3, tiled=True, BIGTIFF="YES")
        dsts = {k: rasterio.open(p, "w", **prof) for k, p in outs.items()}
        try:
            for r0 in range(0, h, 1024):
                n = min(1024, h - r0)
                a0, a1 = max(0, r0 - halo), min(h, r0 + n + halo)
                z = src.read(1, window=Window(0, a0, w, a1 - a0)).astype("float64")
                z[z == src.nodata] = np.nan
                zp = np.pad(z, 1, mode="edge")
                z1, z2, z3 = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
                z4, z5, z6 = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
                z7, z8, z9 = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
                D = ((z4 + z6) / 2 - z5) / L**2
                E = ((z2 + z8) / 2 - z5) / L**2
                F = (-z1 + z3 + z7 - z9) / (4 * L**2)
                G = (-z4 + z6) / (2 * L)
                H = (z2 - z8) / (2 * L)
                g2 = G**2 + H**2
                with np.errstate(invalid="ignore", divide="ignore"):
                    prof_c = np.where(g2 > 1e-8, -2 * (D * G**2 + E * H**2 + F * G * H) / g2, 0.0)
                    plan_c = np.where(g2 > 1e-8, 2 * (D * H**2 + E * G**2 - F * G * H) / g2, 0.0)
                zf = np.where(np.isfinite(z), z, np.nanmean(z) if np.isfinite(z).any() else 0)
                relief = maximum_filter(zf, RELIEF_WIN) - minimum_filter(zf, RELIEF_WIN)
                s = slice(r0 - a0, r0 - a0 + n)
                win = Window(0, r0, w, n)
                for k, arr in (("plan_curv", plan_c * 100), ("profile_curv", prof_c * 100),
                               ("local_relief_m", relief)):
                    v = np.where(np.isfinite(z), arr, np.nan)[s]
                    dsts[k].write(np.where(np.isfinite(v), v, -9999.0).astype("float32"), 1, window=win)
                print(f"  curvature/relief rows {r0}-{r0 + n} of {h}", flush=True)
        finally:
            for d in dsts.values():
                d.close()
    print("wrote plan_curv, profile_curv, local_relief_m")


# ----------------------------------------------------------------------------- rainfall
def download(years=YEARS) -> None:
    CHIRPS_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=600, follow_redirects=True) as cl:
        for yr in years:
            out = CHIRPS_DIR / f"chirps_daily_{yr}.nc"
            if out.exists() and out.stat().st_size > 1_000_000:
                continue
            url = IRI.format(x0=LON[0], x1=LON[1], y0=LAT[0], y1=LAT[1], yr=yr)
            for attempt in range(4):
                try:
                    t = time.time()
                    r = cl.get(url)
                    r.raise_for_status()
                    tmp = out.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.replace(out)
                    print(f"{yr}: {len(r.content) / 1e6:.1f} MB in {time.time() - t:.0f} s", flush=True)
                    break
                except httpx.HTTPError as e:
                    print(f"{yr}: attempt {attempt + 1} failed ({e}); retrying", flush=True)
                    time.sleep(30 * (attempt + 1))
            else:
                raise SystemExit(f"could not download {yr}")


def rain_extremes() -> None:
    import xarray as xr

    names = ("rx1day_mm", "rx3day_mm", "heavy_days")
    if all((C / f"{n}.tif").exists() for n in names):
        return
    files = sorted(CHIRPS_DIR.glob("chirps_daily_*.nc"))
    if len(files) < len(YEARS):
        raise SystemExit(f"only {len(files)} of {len(YEARS)} CHIRPS years in {CHIRPS_DIR}; run download")
    acc = {n: [] for n in names}
    for f in files:
        with xr.open_dataset(f, decode_times=False) as ds:
            p = ds["prcp"].values.astype("float32")   # (T, Y, X), mm/day
            y, x = ds["Y"].values, ds["X"].values
        p[p < 0] = np.nan
        csum = np.nancumsum(np.nan_to_num(p), axis=0)
        r3 = csum[2:] - np.r_[np.zeros((1, *p.shape[1:]), "float32"), csum[:-3]]
        acc["rx1day_mm"].append(np.nanmax(p, axis=0))
        acc["rx3day_mm"].append(r3.max(axis=0))
        acc["heavy_days"].append((p >= HEAVY_MM).sum(axis=0).astype("float32"))
    res = float(abs(x[1] - x[0]))
    order = np.argsort(-y)                    # north-up rows
    tr = from_origin(float(x.min()) - res / 2, float(y.max()) + res / 2, res, res)
    for n, stack in acc.items():
        arr = np.nanmean(np.stack(stack), axis=0)[order]
        tmp = paths.WORK / f"{n}_chirps_0p05.tif"
        with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                           dtype="float32", crs="EPSG:4326", transform=tr, nodata=-9999.0) as d:
            d.write(np.where(np.isfinite(arr), arr, -9999.0).astype("float32"), 1)
        write(n, to_grid(tmp))
        print(f"wrote {n}: {np.nanmin(arr):.1f} to {np.nanmax(arr):.1f}")


# ----------------------------------------------------------------------------- classes
def classify(factors=EXTRA_FACTORS) -> None:
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(paths.MASK_TIF) as s:
        mask = s.read(1) == 1
        prof = s.profile | dict(dtype="uint8", nodata=0)
    schemes = json.loads(SCHEME_JSON.read_text(encoding="utf-8")) if SCHEME_JSON.exists() else {}
    for f in factors:
        if not (C / f"{f.source}.tif").exists():
            print(f"skip {f.key}: no {f.source}.tif")
            continue
        vals = read_cont(f.source)
        scheme: dict = {"title": f.title, "source": f.source, "kind": f.kind, "unit": f.unit}
        if f.kind == "quantile":
            v = vals[mask & np.isfinite(vals)]
            br = np.quantile(v[:: max(1, v.size // 2_000_000)], [0.2, 0.4, 0.6, 0.8]).tolist()
            scheme["breaks"] = br
            edges = [float(np.nanmin(v)), *br, float(np.nanmax(v))]
            scheme["labels"] = [f"Q{i + 1} [{edges[i]:.3g} to {edges[i + 1]:.3g} {f.unit}]".rstrip()
                                for i in range(5)]
        else:
            scheme["cat_map"], scheme["names"] = f.cat_map, f.cat_names
            scheme["labels"] = [f.cat_names[k] for k in sorted(f.cat_names)]
        cls = apply_scheme(f, vals, scheme)
        del vals
        cls[~mask] = 0
        with rasterio.open(f.raster, "w", **prof) as d:
            d.write(cls, 1)
        present = np.bincount(cls[mask], minlength=1)
        scheme["class_cells"] = {int(k): int(n) for k, n in enumerate(present) if k > 0 and n > 0}
        scheme["nodata_in_state"] = int(present[0])
        schemes[f.key] = scheme
        print(f"{f.key:14s} classes {sorted(scheme['class_cells'])}  nodata-in-state {scheme['nodata_in_state']:,}")
    SCHEME_JSON.write_text(json.dumps(schemes, indent=2), encoding="utf-8")


def build(dem_only: bool = False) -> None:
    paths.ensure_dirs()
    aspect()
    curvature_relief()
    if not dem_only:
        rain_extremes()
    classify([f for f in EXTRA_FACTORS if not dem_only or f.key in DEM_KEYS])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "build"])
    ap.add_argument("--dem-only", action="store_true", help="build only the DEM factors")
    a = ap.parse_args()
    download() if a.step == "download" else build(a.dem_only)
