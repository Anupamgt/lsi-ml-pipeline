"""Build ``outputs_uttarakhand/Uttarakhand_LSI.qgz`` with PyQGIS (QGIS's own Python).

    "C:\\Program Files\\QGIS 3.44.12\\bin\\python-qgis-ltr.bat" uttarakhand/qgis_project.py \
        outputs_uttarakhand/qgis_spec.json

Reads the layer/style spec written by ``python -m uttarakhand.maps styles`` and adds:
hillshade + DEM, the 17 paletted factor-class rasters (labels carry the FR value),
FR and ML susceptibility zones, inventories, and a print layout ("LSI map") with
map frame, legend, north arrow and scale bar. Stdlib + qgis only.
"""

import json
import sys
from pathlib import Path

from qgis.core import (QgsApplication, QgsLayoutExporter, QgsMapLayerLegendUtils, QgsCoordinateReferenceSystem, QgsFillSymbol,
                       QgsHillshadeRenderer, QgsLayoutItemLabel, QgsLayoutItemLegend,
                       QgsLayoutItemMap, QgsLayoutItemPicture, QgsLayoutItemScaleBar,
                       QgsLayoutPoint, QgsLayoutSize, QgsMarkerSymbol, QgsPalettedRasterRenderer,
                       QgsPrintLayout, QgsProject, QgsRasterLayer, QgsUnitTypes, QgsVectorLayer)
from qgis.PyQt.QtGui import QColor, QFont

STYLES = {
    "outline": lambda: QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#1f2937",
                                                   "outline_width": "0.6"}),
    "districts": lambda: QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#4b5563",
                                                     "outline_width": "0.2"}),
    "triangles": lambda: QgsMarkerSymbol.createSimple({"name": "triangle", "color": "#111111",
                                                       "outline_color": "white", "size": "3"}),
    "dots": lambda: QgsMarkerSymbol.createSimple({"name": "circle", "color": "#9ca3af",
                                                  "outline_color": "#374151", "size": "1.6"}),
    "scars": lambda: QgsMarkerSymbol.createSimple({"name": "circle", "color": "#b91c1c",
                                                   "outline_style": "no", "size": "0.6"}),
}


def paletted(layer, classes):
    cls = [QgsPalettedRasterRenderer.Class(int(v), QColor(c), str(lab)) for v, c, lab in classes]
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, cls))


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    proj = QgsProject.instance()
    proj.clear()
    proj.setCrs(QgsCoordinateReferenceSystem(spec["crs"]))
    root = proj.layerTreeRoot()

    g_vec = root.addGroup("Inventory and boundaries")
    for v in spec["vectors"]:
        lyr = QgsVectorLayer(v["path"], v["name"], "ogr")
        if not lyr.isValid():
            print("skip vector", v["name"])
            continue
        lyr.renderer().setSymbol(STYLES[v["style"]]())
        proj.addMapLayer(lyr, False)
        node = g_vec.addLayer(lyr)
        if v["style"] in ("dots", "scars"):
            node.setItemVisibilityChecked(False)

    groups = {}
    for r in spec["rasters"]:
        grp = groups.get(r["group"])
        if grp is None:
            grp = groups[r["group"]] = root.addGroup(r["group"])
        lyr = QgsRasterLayer(r["path"], r["name"])
        if not lyr.isValid():
            print("skip raster", r["name"])
            continue
        paletted(lyr, r["classes"])
        proj.addMapLayer(lyr, False)
        node = grp.addLayer(lyr)
        visible = r.get("visible", r["group"] == "Susceptibility")
        node.setItemVisibilityChecked(bool(visible))
    if "17 factor classes" in groups:
        groups["17 factor classes"].setExpanded(False)

    g_base = root.addGroup("Base")
    lsi = QgsRasterLayer(spec["lsi"], "FR LSI (sum of FRn, continuous)")
    if lsi.isValid():
        proj.addMapLayer(lsi, False)
        g_base.addLayer(lsi).setItemVisibilityChecked(False)
    hs = QgsRasterLayer(spec["dem"], "Hillshade (Copernicus GLO-30)")
    if hs.isValid():
        hs.setRenderer(QgsHillshadeRenderer(hs.dataProvider(), 1, 315, 45))
        hs.renderer().setOpacity(0.35)
        proj.addMapLayer(hs, False)
        g_base.addLayer(hs)
    dem = QgsRasterLayer(spec["dem"], "Elevation (m)")
    if dem.isValid():
        proj.addMapLayer(dem, False)
        g_base.addLayer(dem).setItemVisibilityChecked(False)
    # layer order = insertion order: boundaries/inventory on top, zones, factors, base

    # ---- print layout
    layout = QgsPrintLayout(proj)
    layout.initializeDefaults()
    layout.setName("LSI map")
    page = layout.pageCollection().page(0)
    page.setPageSize("A4", page.Landscape)
    m = QgsLayoutItemMap(layout)
    m.attemptMove(QgsLayoutPoint(8, 18, QgsUnitTypes.LayoutMillimeters))
    m.attemptResize(QgsLayoutSize(200, 185, QgsUnitTypes.LayoutMillimeters))
    bnd = [lyr for lyr in proj.mapLayersByName("Uttarakhand boundary")]
    if bnd:
        ext = bnd[0].extent()
        ext.scale(1.05)
        m.setExtent(ext)
    m.setFrameEnabled(True)
    m.grid().setEnabled(True)
    m.grid().setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    m.grid().setIntervalX(1.0)
    m.grid().setIntervalY(0.5)
    m.grid().setAnnotationEnabled(True)
    gr = m.grid()
    gr.setAnnotationFormat(gr.DecimalWithSuffix)
    gr.setAnnotationPrecision(1)
    # longitudes along the bottom, latitudes on the left (as the matplotlib maps)
    gr.setAnnotationDisplay(gr.HideAll, gr.Top)
    gr.setAnnotationDisplay(gr.HideAll, gr.Right)
    gr.setAnnotationDisplay(gr.LatitudeOnly, gr.Left)
    gr.setAnnotationDisplay(gr.LongitudeOnly, gr.Bottom)
    gr.setAnnotationDirection(gr.Vertical, gr.Left)
    gr.setAnnotationPosition(gr.OutsideMapFrame, gr.Left)
    gr.setAnnotationPosition(gr.OutsideMapFrame, gr.Bottom)
    layout.addLayoutItem(m)

    title = QgsLayoutItemLabel(layout)
    title.setText("Landslide susceptibility, Uttarakhand (17-factor FR)")
    title.setFont(QFont("Arial", 16, QFont.Bold))
    title.adjustSizeToText()
    title.attemptMove(QgsLayoutPoint(8, 6, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(title)

    legend = QgsLayoutItemLegend(layout)
    legend.setLinkedMap(m)
    legend.setTitle("Legend")
    legend.setAutoUpdateModel(False)
    model = legend.model().rootGroup()
    model.removeAllChildren()
    for name in ("FR LSI zones (17 factors)", "Landslides (GLC, <= 5 km)", "Uttarakhand boundary"):
        for lyr in proj.mapLayersByName(name):
            node = model.addLayer(lyr)
            if isinstance(lyr, QgsRasterLayer):
                # drop the "Band 1 (Gray)" header entry; keep the five zone classes
                n = len(legend.model().layerLegendNodes(node))
                QgsMapLayerLegendUtils.setLegendNodeOrder(node, list(range(1, n)))
                legend.model().refreshLayerLegend(node)
    legend.attemptMove(QgsLayoutPoint(215, 20, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(legend)

    north = QgsLayoutItemPicture(layout)
    svg = Path(QgsApplication.svgPaths()[0]) / "arrows" / "NorthArrow_02.svg"
    north.setPicturePath(str(svg))
    north.attemptMove(QgsLayoutPoint(180, 22, QgsUnitTypes.LayoutMillimeters))
    north.attemptResize(QgsLayoutSize(18, 22, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(north)

    sb = QgsLayoutItemScaleBar(layout)
    sb.setStyle("Single Box")
    sb.setLinkedMap(m)
    sb.setUnits(QgsUnitTypes.DistanceKilometers)
    sb.setUnitLabel("km")
    sb.setNumberOfSegments(4)
    sb.setNumberOfSegmentsLeft(0)
    sb.setUnitsPerSegment(25)
    sb.setBackgroundEnabled(True)
    sb.attemptMove(QgsLayoutPoint(12, 182, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(sb)
    proj.layoutManager().addLayout(layout)

    out = spec["project"]
    ok = proj.write(out)
    print("wrote", out, ok)
    png = Path(out).parent / "figures" / "UK_QGIS_layout.png"
    settings = QgsLayoutExporter.ImageExportSettings()
    settings.dpi = 150
    res = QgsLayoutExporter(layout).exportToImage(str(png), settings)
    print("layout png", png, res == QgsLayoutExporter.Success)
    return ok


if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    try:
        ok = main(sys.argv[1])
    finally:
        app.exitQgis()
    sys.exit(0 if ok else 1)
