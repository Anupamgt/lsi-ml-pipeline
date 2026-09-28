"""Terrain factors from Copernicus DEM GLO-30 (Planetary Computer ``cop-dem-glo-30``).

OWNER: Cursor agent "terrain". Implement ``TerrainBuilder.build``; keep ``BANDS``.
"""

from __future__ import annotations

from pathlib import Path

from lsi_vlm.stage_b.factors.base import BandSpec, FactorBuilder, FactorResult, register
from lsi_vlm.stage_b.factors.grid import Grid

SRC = "Copernicus DEM GLO-30 (cop-dem-glo-30, Planetary Computer)"


@register
class TerrainBuilder(FactorBuilder):
    name = "terrain"
    BANDS = (
        BandSpec("elevation_m", "continuous", "m", SRC),
        BandSpec("slope_deg", "continuous", "deg", SRC),
        BandSpec("aspect_sin", "continuous", "-", SRC, description="sin(aspect); flat = 0"),
        BandSpec("aspect_cos", "continuous", "-", SRC, description="cos(aspect); flat = 0"),
        BandSpec("tri", "continuous", "m", SRC, description="Riley terrain ruggedness index"),
        BandSpec("twi", "continuous", "-", SRC, description="ln(a / tan beta)"),
        BandSpec("spi", "continuous", "-", SRC, description="ln(a * tan beta + 1)"),
        BandSpec("sti", "continuous", "-", SRC, description="(a/22.13)^0.6 (sin beta/0.0896)^1.3"),
        BandSpec("flow_acc_log10_m2", "continuous", "log10 m2", SRC),
        BandSpec("dist_drainage_m", "continuous", "m", SRC,
                 description="distance to DEM-derived channels (flow-acc threshold in meta)"),
    )

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:
        raise NotImplementedError("terrain agent: implement")
