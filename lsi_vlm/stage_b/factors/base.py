"""Builder contract for the B4 factor stack.

A builder declares its bands up front (``BANDS``) and returns exactly those
arrays from ``build``: float32, shape ``grid.shape``, NaN where the source has no
data. Band names are the public contract used by the stack, the stats JSON and
Stage B models, so they must not change without updating ``BANDS``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np

from lsi_vlm.stage_b.factors.grid import Grid

Kind = Literal["continuous", "fraction", "categorical"]

# Bands in these groups can be switched off as a unit (B5 ablations).
# "settlement" carries the reporting-bias shortcut (VLM_KICKOFF.md §1a, C1).
SWITCHABLE_GROUPS = ("settlement",)


class SourceUnavailable(RuntimeError):
    """The global source could not be reached or has no coverage for the grid."""


@dataclass(frozen=True)
class BandSpec:
    name: str
    kind: Kind
    units: str
    source: str
    group: str | None = None  # e.g. "settlement"
    description: str = ""


@dataclass
class FactorResult:
    bands: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)  # source ids, dates, versions


class FactorBuilder:
    """Subclass, set ``name`` and ``BANDS``, implement ``build``."""

    name: ClassVar[str] = ""
    BANDS: ClassVar[tuple[BandSpec, ...]] = ()

    def build(self, grid: Grid, cache_dir: Path) -> FactorResult:  # pragma: no cover
        raise NotImplementedError

    def run(self, grid: Grid, cache_dir: Path | None = None) -> FactorResult:
        """``build`` plus contract checks (names, dtype, shape)."""
        cache = Path(cache_dir) if cache_dir else default_cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        res = self.build(grid, cache)
        want = [b.name for b in self.BANDS]
        if sorted(res.bands) != sorted(want):
            raise ValueError(f"{self.name}: returned bands {sorted(res.bands)} != declared {sorted(want)}")
        for k, arr in res.bands.items():
            if arr.shape != grid.shape:
                raise ValueError(f"{self.name}.{k}: shape {arr.shape} != grid {grid.shape}")
            res.bands[k] = np.asarray(arr, dtype=np.float32)
        return res


BUILDERS: dict[str, type[FactorBuilder]] = {}


def register(cls: type[FactorBuilder]) -> type[FactorBuilder]:
    if not cls.name or not cls.BANDS:
        raise ValueError(f"{cls.__name__} must set name and BANDS")
    BUILDERS[cls.name] = cls
    return cls


def all_band_specs() -> list[BandSpec]:
    return [b for cls in BUILDERS.values() for b in cls.BANDS]


def default_cache_dir() -> Path:
    """Downloads cache outside the repo (override with LSI_CACHE)."""
    return Path(os.environ.get("LSI_CACHE", Path.home() / ".cache" / "lsi_vlm"))
