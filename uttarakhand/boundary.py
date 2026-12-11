"""State and district outlines (geoBoundaries gbOpen, DataMeet India, CC BY 2.5 IN) + 30 m mask."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

from uttarakhand import paths


def main() -> None:
    paths.ensure_dirs()
    adm1 = gpd.read_file(paths.RAW / "IND_ADM1.geojson")
    state = adm1[adm1.shapeName == "Uttarakhand"][["shapeName", "geometry"]].to_crs(paths.CRS)
    state.to_file(paths.BOUNDARY_GPKG, driver="GPKG")

    adm2 = gpd.read_file(paths.RAW / "IND_ADM2.geojson").to_crs(paths.CRS)
    poly = state.union_all()
    dist = adm2[adm2.representative_point().within(poly)][["shapeName", "geometry"]].copy()
    dist = dist.rename(columns={"shapeName": "district"})
    dist["area_km2"] = dist.area / 1e6
    dist.to_file(paths.DISTRICTS_GPKG, driver="GPKG")

    g = paths.grid()
    mask = rasterize([(poly, 1)], out_shape=g.shape, transform=g.transform, fill=0, dtype="uint8")
    prof = dict(driver="GTiff", dtype="uint8", count=1, width=g.width, height=g.height,
                crs=g.crs, transform=g.transform, nodata=0, compress="deflate", tiled=True)
    with rasterio.open(paths.MASK_TIF, "w", **prof) as dst:
        dst.write(mask, 1)
    print(f"state {poly.area / 1e6:,.0f} km2; {len(dist)} districts; mask cells {int(mask.sum()):,} "
          f"of {mask.size:,} ({np.mean(mask):.1%})")


if __name__ == "__main__":
    main()
