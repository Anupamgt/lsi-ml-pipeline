"""Uttarakhand study area: replicate the Aizawl 17-factor FR + ML workflow state-wide.

Scripts run in order (see ``uttarakhand/README.md``)::

    python -m uttarakhand.boundary      # state + district outlines
    python -m uttarakhand.inventory     # open landslide inventory (NASA GLC + OSM)
    python -m uttarakhand.terrain       # 30 m DEM derivatives (GDAL + GRASS via QGIS)
    python -m uttarakhand.other_factors # rainfall, quakes, faults, gravity, roads, LULC ...
    python -m uttarakhand.classify      # 17 class rasters (Sonker-style)
    python -m uttarakhand.fr            # FR table, FR LSI, zones, AUC
    python extract_training_data.py --study-config configs/uttarakhand.yaml --grid
    python run_pipeline.py --study-config configs/uttarakhand.yaml ...
    python -m uttarakhand.maps          # figures with north arrow + scale bar
    python -m uttarakhand.qgis_project  # Uttarakhand_LSI.qgz

Nothing here changes ``lsi_pipeline/`` behaviour; Uttarakhand plugs in through a
study-area YAML exactly as README section 11 describes.
"""
