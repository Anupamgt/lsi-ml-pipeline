"""Land cover, vegetation, geology and soil factors from global sources.

OWNER: Cursor agent "landcover". Implement the four builders; keep their ``BANDS``.
"""

from __future__ import annotations

from pathlib import Path

from lsi_vlm.stage_b.factors.base import BandSpec, FactorBuilder, FactorResult, register
from lsi_vlm.stage_b.factors.grid import Grid

WC = "ESA WorldCover 10 m v200 (esa-worldcover, Planetary Computer)"
# Fraction of each 30 m cell covered by the WorldCover class (0-1).
LULC_CLASSES = {
    "tree": 10, "shrub": 20, "grass": 30, "crop": 40, "built": 50,
    "bare": 60, "water": 80, "wetland": 90,
}


@register
class LandCoverBuilder(FactorBuilder):
    name = "landcover"
    BANDS = tuple(
        BandSpec(f"lulc_frac_{k}", "fraction", "0-1", WC, group="settlement",
                 description=f"WorldCover class {v}")
        for k, v in LULC_CLASSES.items()
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("landcover agent: implement")


@register
class NdviBuilder(FactorBuilder):
    name = "ndvi"
    BANDS = (
        BandSpec("ndvi", "continuous", "-1..1",
                 "Sentinel-2 L2A dry-season median NDVI (window in meta)"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("landcover agent: implement")


@register
class GeologyBuilder(FactorBuilder):
    name = "geology"
    BANDS = (
        BandSpec("geology_glim_class", "categorical", "GLiM xx code (int)",
                 "GLiM (Hartmann & Moosdorf 2012); code table in meta"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("landcover agent: implement")


@register
class SoilBuilder(FactorBuilder):
    name = "soil"
    BANDS = (
        BandSpec("soil_clay_pct", "continuous", "%", "ISRIC SoilGrids 250 m v2.0, 5-15 cm"),
        BandSpec("soil_sand_pct", "continuous", "%", "ISRIC SoilGrids 250 m v2.0, 5-15 cm"),
        BandSpec("soil_silt_pct", "continuous", "%", "ISRIC SoilGrids 250 m v2.0, 5-15 cm"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("landcover agent: implement")
