"""Runs *inside* a GRASS session (QGIS's bundled GRASS 8.5)::

    grass85.bat --tmp-project EPSG:32644 --exec python grass_terrain.py DEM_TIF OUT_DIR

Writes flow accumulation (cells, MFD, r.watershed) and geomorphons (r.geomorphon)
as deflate-compressed GeoTIFFs. Stdlib + grass.script only.
"""

import sys
from pathlib import Path

import grass.script as gs


def main(dem: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gs.run_command("r.external", input=dem, output="dem", flags="o", overwrite=True)
    gs.run_command("g.region", raster="dem")
    co = ["COMPRESS=DEFLATE", "PREDICTOR=2", "TILED=YES", "BIGTIFF=YES"]

    acc_tif = out / "flowacc_cells_mfd.tif"
    if not acc_tif.exists():
        # -a: absolute accumulation; -b: beautify flat areas. MFD (default), convergence 5.
        gs.run_command("r.watershed", elevation="dem", accumulation="acc",
                       flags="ab", memory=6000, overwrite=True)
        gs.run_command("r.out.gdal", input="acc", output=str(acc_tif), format="GTiff",
                       type="Float32", createopt=co, flags="cf", overwrite=True)

    geo_tif = out / "geomorphons.tif"
    if not geo_tif.exists():
        # search 15 cells (450 m) and 3-cell skip to suppress DEM noise; flat 1 deg.
        gs.run_command("r.geomorphon", elevation="dem", forms="forms", search=15, skip=3,
                       flat=1, overwrite=True)
        gs.run_command("r.out.gdal", input="forms", output=str(geo_tif), format="GTiff",
                       type="Byte", createopt=co, flags="c", nodata=0, overwrite=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
