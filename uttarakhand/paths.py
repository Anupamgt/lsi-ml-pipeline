"""Shared paths and the analysis grid for the Uttarakhand study."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Large downloads and intermediates live outside the repo (override with LSI_UK_DATA).
DATA = Path(os.environ.get("LSI_UK_DATA", Path.home() / "lsi_data" / "uttarakhand"))
RAW = DATA / "raw"
WORK = DATA / "work"

# Pipeline outputs (gitignored via outputs*/); curated results go to results/uttarakhand.
OUT = REPO / "outputs_uttarakhand"
CLASS_DIR = OUT / "sonker_17"
CONT_DIR = OUT / "continuous"
INV_DIR = OUT / "inventory"
FIG_DIR = OUT / "figures"
RESULTS = REPO / "results" / "uttarakhand"

CRS = "EPSG:32644"  # WGS 84 / UTM 44N covers 78-84 E; Uttarakhand is 77.6-81.0 E
RES = 30.0
# Bounding box of the state in UTM 44N plus ~3 km pad, snapped so 30 m and 90 m grids align.
BOUNDS = (168000.0, 3175440.0, 507120.0, 3484500.0)  # left, bottom, right, top

BOUNDARY_GPKG = OUT / "boundary" / "uttarakhand_boundary.gpkg"
DISTRICTS_GPKG = OUT / "boundary" / "uttarakhand_districts.gpkg"
INVENTORY_GPKG = INV_DIR / "Uttarakhand_Points_UTM.gpkg"
MASK_TIF = OUT / "boundary" / "state_mask_30m.tif"

# Geofabrik India extracts: the state is in the central zone, its far west in the northern zone.
OSM_PBFS = (RAW / "central-zone-latest.osm.pbf", RAW / "northern-zone-latest.osm.pbf")
# Roads also need far-west Nepal (the external validation area and the scar-trained variant).
ROAD_PBFS = OSM_PBFS + (RAW / "nepal-latest.osm.pbf",)

QGIS_ROOT = Path(os.environ.get("QGIS_ROOT", r"C:\Program Files\QGIS 3.44.12"))


def gdal_exe(name: str) -> str:
    """Path to a GDAL/OGR tool shipped with QGIS (falls back to PATH)."""
    p = QGIS_ROOT / "bin" / f"{name}.exe"
    return str(p) if p.is_file() else name


def tool_env() -> dict[str, str]:
    """Environment for QGIS's GDAL/GRASS executables run outside the OSGeo4W shell."""
    env = dict(os.environ)
    env.setdefault("GDAL_DATA", str(QGIS_ROOT / "apps" / "gdal" / "share" / "gdal"))
    env.setdefault("PROJ_DATA", str(QGIS_ROOT / "share" / "proj"))
    env.setdefault("PROJ_LIB", env["PROJ_DATA"])
    env["PATH"] = str(QGIS_ROOT / "bin") + os.pathsep + env.get("PATH", "")
    return env


def grid():
    """The 30 m analysis grid (lazy import keeps this module dependency-free)."""
    from lsi_vlm.stage_b.factors.grid import Grid

    return Grid.from_bounds(*BOUNDS, crs=CRS, res=RES)


def ensure_dirs() -> None:
    for d in (RAW, WORK, OUT, CLASS_DIR, CONT_DIR, INV_DIR, FIG_DIR, RESULTS,
              BOUNDARY_GPKG.parent):
        d.mkdir(parents=True, exist_ok=True)
