"""30 m terrain factors with the QGIS toolchain (GDAL + GRASS), streamed from disk.

DEM  : Copernicus GLO-30 tiles (AWS open data, ``raw/dem``) -> gdalwarp to UTM 44N, 30 m.
Slope: gdaldem slope (Horn, degrees).    TRI: gdaldem TRI (Riley).
Flow : GRASS r.watershed (MFD, absolute cells) -> TWI, SPI, STI computed block-wise.
Drainage: cells with contributing area >= 1 km2, distance by gdal_proximity.
Geomorphology: GRASS r.geomorphon (10 landform elements).

Every output lands on the shared 30 m grid in ``outputs_uttarakhand/continuous``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from uttarakhand import paths

CHANNEL_M2 = 1_000_000.0
TAN_EPS = 0.001  # Aizawl/B4 convention for flat cells
CO = ["-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "BIGTIFF=YES", "-co", "NUM_THREADS=ALL_CPUS"]


def run(cmd: list[str]) -> None:
    print(">", " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)), flush=True)
    subprocess.run(cmd, check=True, env=paths.tool_env())


def warp_dem(dem_tif: Path) -> None:
    tiles = sorted((paths.RAW / "dem").glob("*.tif"))
    if not tiles:
        raise SystemExit("no DEM tiles in raw/dem")
    vrt = paths.WORK / "cop30.vrt"
    run([paths.gdal_exe("gdalbuildvrt"), "-overwrite", str(vrt), *map(str, tiles)])
    L, B, R, T = paths.BOUNDS
    run([paths.gdal_exe("gdalwarp"), "-overwrite", "-t_srs", paths.CRS, "-tr", "30", "30",
         "-te", str(L), str(B), str(R), str(T), "-r", "bilinear", "-ot", "Float32",
         "-dstnodata", "-9999", "-multi", "-wo", "NUM_THREADS=ALL_CPUS", "-wm", "2048",
         *CO, "-co", "PREDICTOR=3", str(vrt), str(dem_tif)])


def blockwise(srcs: dict[str, Path], outs: dict[str, Path], fn, nodata=-9999.0) -> None:
    """Apply ``fn(arrays)->dict`` over 1024-row strips; outputs float32 GeoTIFFs."""
    handles = {k: rasterio.open(p) for k, p in srcs.items()}
    ref = next(iter(handles.values()))
    prof = ref.profile | dict(dtype="float32", nodata=nodata, count=1, compress="deflate",
                              predictor=3, tiled=True, BIGTIFF="YES")
    dsts = {k: rasterio.open(p, "w", **prof) for k, p in outs.items()}
    try:
        for r0 in range(0, ref.height, 1024):
            win = Window(0, r0, ref.width, min(1024, ref.height - r0))
            arrs = {}
            for k, h in handles.items():
                a = h.read(1, window=win).astype("float32")
                if h.nodata is not None:
                    a[a == h.nodata] = np.nan
                arrs[k] = a
            res = fn(arrs)
            for k, a in res.items():
                dsts[k].write(np.where(np.isfinite(a), a, nodata).astype("float32"), 1, window=win)
    finally:
        for h in [*handles.values(), *dsts.values()]:
            h.close()


def distance_to_mask(mask_tif: Path, out_tif: Path, value: float = 1.0) -> None:
    """Euclidean distance (m) to cells == value, whole grid in memory (~3 GB at 116M cells)."""
    from scipy.ndimage import distance_transform_edt

    with rasterio.open(mask_tif) as src:
        m = src.read(1)
        prof = src.profile
        res = src.res[0]
    target = m == value
    del m
    d = distance_transform_edt(~target).astype("float32") * res
    prof |= dict(dtype="float32", nodata=-9999.0, compress="deflate", predictor=3, tiled=True,
                 BIGTIFF="YES")
    with rasterio.open(out_tif, "w", **prof) as dst:
        dst.write(d, 1)


def main() -> None:
    paths.ensure_dirs()
    C = paths.CONT_DIR
    dem = C / "elevation_m.tif"
    if not dem.exists():
        warp_dem(dem)
    slope = C / "slope_deg.tif"
    if not slope.exists():
        run([paths.gdal_exe("gdaldem"), "slope", str(dem), str(slope), "-compute_edges", *CO])
    tri = C / "tri_m.tif"
    if not tri.exists():
        run([paths.gdal_exe("gdaldem"), "TRI", str(dem), str(tri), "-alg", "Riley",
             "-compute_edges", *CO])

    gdir = paths.WORK / "grass"
    if not (gdir / "geomorphons.tif").exists() or not (gdir / "flowacc_cells_mfd.tif").exists():
        run([str(paths.QGIS_ROOT / "bin" / "grass85.bat"), "--tmp-project", paths.CRS, "--exec",
             "python", str(Path(__file__).with_name("grass_terrain.py")), str(dem), str(gdir)])
    geo = C / "geomorphons.tif"
    if not geo.exists():
        run([paths.gdal_exe("gdal_translate"), str(gdir / "geomorphons.tif"), str(geo), *CO])

    cell = paths.RES
    outs = {k: C / f"{k}.tif" for k in ("twi", "spi", "sti", "flowacc_log10_m2", "channels")}
    if not all(p.exists() for p in outs.values()):
        def hydro(a):
            acc_cells = np.abs(a["acc"])  # r.watershed marks edge-affected cells negative
            area_m2 = acc_cells * cell * cell
            sca = area_m2 / cell  # specific catchment area (m)
            beta = np.deg2rad(a["slope"])
            tanb = np.maximum(np.tan(beta), TAN_EPS)
            return {
                "twi": np.log(sca / tanb),
                "spi": np.log(sca * tanb + 1.0),
                "sti": (sca / 22.13) ** 0.6 * (np.sin(beta) / 0.0896) ** 1.3,
                "flowacc_log10_m2": np.log10(np.maximum(area_m2, cell * cell)),
                "channels": np.where(np.isfinite(area_m2), (area_m2 >= CHANNEL_M2).astype("float32"), np.nan),
            }
        blockwise({"acc": gdir / "flowacc_cells_mfd.tif", "slope": slope}, outs, hydro)

    dd = C / "dist_drainage_m.tif"
    if not dd.exists():
        distance_to_mask(outs["channels"], dd)
    print("terrain done:", sorted(p.name for p in C.glob("*.tif")))


if __name__ == "__main__":
    main()
