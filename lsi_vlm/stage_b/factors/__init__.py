"""B4: global continuous factor stack (VLM_KICKOFF.md §6 B4).

Every factor is rebuilt from a global source so the same code runs for any
region. Builders share one contract (``base.py``) and one grid (``grid.py``);
``stack.py`` assembles them and ``validate.py`` checks them against the Aizawl
stack. Builder modules: ``terrain`` (Copernicus DEM), ``hazards`` (CHIRPS,
USGS, GEM faults, OSM roads), ``landcover`` (ESA WorldCover, Sentinel-2 NDVI,
GLiM, SoilGrids).
"""

from lsi_vlm.stage_b.factors.base import (  # noqa: F401
    BUILDERS,
    BandSpec,
    FactorBuilder,
    FactorResult,
    SourceUnavailable,
    all_band_specs,
    register,
)
from lsi_vlm.stage_b.factors.grid import Grid  # noqa: F401


def load_builders() -> None:
    """Import builder modules so they register themselves."""
    from lsi_vlm.stage_b.factors import hazards, landcover, terrain  # noqa: F401
