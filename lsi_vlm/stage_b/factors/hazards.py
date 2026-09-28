"""Climate, seismic, tectonic and road factors from global sources.

OWNER: Cursor agent "hazards". Implement the four builders; keep their ``BANDS``.
"""

from __future__ import annotations

from pathlib import Path

from lsi_vlm.stage_b.factors.base import BandSpec, FactorBuilder, FactorResult, register
from lsi_vlm.stage_b.factors.grid import Grid


@register
class RainfallBuilder(FactorBuilder):
    name = "rainfall"
    BANDS = (
        BandSpec("rainfall_mm", "continuous", "mm/yr",
                 "CHIRPS v2.0 annual totals (data.chc.ucsb.edu), mean over years in meta"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("hazards agent: implement")


@register
class EarthquakeBuilder(FactorBuilder):
    name = "earthquake"
    BANDS = (
        BandSpec("eq_density", "continuous", "events / 1e4 km2",
                 "USGS FDSN event catalog; M>=4 kernel density (radius, years in meta)"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("hazards agent: implement")


@register
class FaultsBuilder(FactorBuilder):
    name = "faults"
    BANDS = (
        BandSpec("dist_faults_m", "continuous", "m", "GEM Global Active Faults Database"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("hazards agent: implement")


@register
class RoadsBuilder(FactorBuilder):
    name = "roads"
    BANDS = (
        BandSpec("dist_roads_m", "continuous", "m", "OpenStreetMap highways (Overpass API)",
                 group="settlement"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("hazards agent: implement")
