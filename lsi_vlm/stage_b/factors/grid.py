"""Target grid shared by every B4 builder, plus a reprojection helper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds


@dataclass(frozen=True)
class Grid:
    """North-up raster grid: every builder returns arrays of shape (height, width)."""

    crs: str
    transform: Affine
    width: int
    height: int

    @classmethod
    def from_bounds(cls, left: float, bottom: float, right: float, top: float,
                    crs: str, res: float = 30.0) -> "Grid":
        width = int(np.ceil((right - left) / res))
        height = int(np.ceil((top - bottom) / res))
        return cls(crs, from_origin(left, top, res, res), width, height)

    @classmethod
    def from_raster(cls, path: str | Path) -> "Grid":
        with rasterio.open(path) as src:
            return cls(str(src.crs), src.transform, src.width, src.height)

    @property
    def res(self) -> float:
        return float(self.transform.a)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        left, top = self.transform.c, self.transform.f
        return (left, top - self.height * self.res, left + self.width * self.res, top)

    def bounds_wgs84(self, pad_deg: float = 0.0) -> tuple[float, float, float, float]:
        w, s, e, n = transform_bounds(self.crs, "EPSG:4326", *self.bounds, densify_pts=21)
        return (w - pad_deg, s - pad_deg, e + pad_deg, n + pad_deg)

    def xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre coordinates (x of shape (width,), y of shape (height,))."""
        x = self.transform.c + (np.arange(self.width) + 0.5) * self.res
        y = self.transform.f - (np.arange(self.height) + 0.5) * self.res
        return x, y

    def empty(self, fill: float = np.nan) -> np.ndarray:
        return np.full(self.shape, fill, dtype=np.float32)


def warp_to_grid(src_path: str, grid: Grid, resampling: Resampling = Resampling.bilinear,
                 band: int = 1, src_nodata: float | None = None) -> np.ndarray:
    """Read one band of any raster (local path or signed URL) onto ``grid`` as float32; NaN = nodata."""
    with rasterio.open(src_path) as src:
        nd = src_nodata if src_nodata is not None else src.nodata
        with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width,
                       height=grid.height, resampling=resampling, src_nodata=nd,
                       nodata=np.nan, dtype="float32") as vrt:
            return vrt.read(band).astype(np.float32)
