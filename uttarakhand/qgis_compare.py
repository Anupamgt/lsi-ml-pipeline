"""QGIS project with Aizawl and Uttarakhand side by side (run with QGIS's own Python).

    "C:\\Program Files\\QGIS 3.44.12\\bin\\python-qgis-ltr.bat" uttarakhand/qgis_compare.py \
        <worktree root> <Aizawl main checkout> <Aizawl FR zones tif>

Writes ``outputs_uttarakhand/Aizawl_vs_Uttarakhand.qgz``:
  * layer groups "Aizawl" (EPSG:32646 data) and "Uttarakhand" (EPSG:32644), reprojected on the fly;
  * spatial bookmarks "Aizawl" and "Uttarakhand" to jump the canvas between the two;
  * a print layout "Aizawl vs Uttarakhand" (A3 landscape): one map frame per area, each in its
    own UTM zone with its own layers, north arrow and scale bar, a shared zone legend and the
    headline numbers; exported to figures/UK_QGIS_compare.png.
Stdlib + qgis only.
"""

import sys
from pathlib import Path

from qgis.core import (QgsApplication, QgsBookmark, QgsCoordinateReferenceSystem, QgsFillSymbol,
                       QgsLayoutExporter, QgsLayoutItemLabel, QgsLayoutItemLegend, QgsLayoutItemMap,
                       QgsLayoutItemPicture, QgsLayoutItemScaleBar, QgsLayoutPoint, QgsLayoutSize,
                       QgsLegendStyle, QgsMapLayerLegendUtils, QgsMarkerSymbol,
                       QgsPalettedRasterRenderer, QgsPrintLayout, QgsProject, QgsRasterLayer,
                       QgsReferencedRectangle, QgsUnitTypes, QgsVectorLayer)
from qgis.PyQt.QtGui import QColor, QFont

ZONES = [(1, "#1a9641", "Very low"), (2, "#a6d96a", "Low"), (3, "#ffffbf", "Moderate"),
         (4, "#fdae61", "High"), (5, "#d7191c", "Very high")]
MM = QgsUnitTypes.LayoutMillimeters


def zones_layer(path, name):
    lyr = QgsRasterLayer(str(path), name)
    if not lyr.isValid():
        raise SystemExit(f"cannot open {path}")
    cls = [QgsPalettedRasterRenderer.Class(v, QColor(c), lab) for v, c, lab in ZONES]
    lyr.setRenderer(QgsPalettedRasterRenderer(lyr.dataProvider(), 1, cls))
    return lyr


def vector(path, name, symbol):
    lyr = QgsVectorLayer(str(path), name, "ogr")
    if not lyr.isValid():
        raise SystemExit(f"cannot open {path}")
    lyr.renderer().setSymbol(symbol)
    return lyr


def outline(width="0.6"):
    return QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#1f2937",
                                       "outline_width": width})


def triangles():
    return QgsMarkerSymbol.createSimple({"name": "triangle", "color": "#111111",
                                         "outline_color": "white", "size": "3"})


def label(layout, text, x, y, size, bold=False, color="#1e3a5f", w=None):
    it = QgsLayoutItemLabel(layout)
    it.setText(text)
    it.setFont(QFont("Arial", size, QFont.Bold if bold else QFont.Normal))
    it.setFontColor(QColor(color))
    if w:
        it.attemptResize(QgsLayoutSize(w, size * 0.6 * (text.count("\n") + 1) + 2, MM))
    else:
        it.adjustSizeToText()
    it.attemptMove(QgsLayoutPoint(x, y, MM))
    layout.addLayoutItem(it)
    return it


def map_frame(layout, layers, crs, extent, x, y, w, h, seg_km, n_seg, bar_x=3):
    m = QgsLayoutItemMap(layout)
    m.attemptMove(QgsLayoutPoint(x, y, MM))
    m.attemptResize(QgsLayoutSize(w, h, MM))
    m.setCrs(QgsCoordinateReferenceSystem(crs))
    m.setLayers(layers)
    m.setKeepLayerSet(True)
    m.setFrameEnabled(True)
    m.setExtent(extent)
    m.zoomToExtent(extent)
    g = m.grid()
    g.setEnabled(True)
    g.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    step = 1.0 if seg_km >= 25 else 0.2
    g.setIntervalX(step)
    g.setIntervalY(step / 2 if seg_km >= 25 else step)
    g.setStyle(g.FrameAnnotationsOnly)
    g.setFrameStyle(g.InteriorTicks)
    g.setAnnotationEnabled(True)
    g.setAnnotationFormat(g.DecimalWithSuffix)
    g.setAnnotationPrecision(1)
    g.setAnnotationFontColor(QColor("#374151"))
    g.setAnnotationDisplay(g.HideAll, g.Top)
    g.setAnnotationDisplay(g.HideAll, g.Right)
    g.setAnnotationDisplay(g.LatitudeOnly, g.Left)
    g.setAnnotationDisplay(g.LongitudeOnly, g.Bottom)
    g.setAnnotationDirection(g.Vertical, g.Left)
    g.setAnnotationPosition(g.OutsideMapFrame, g.Left)
    g.setAnnotationPosition(g.OutsideMapFrame, g.Bottom)
    layout.addLayoutItem(m)

    north = QgsLayoutItemPicture(layout)
    north.setPicturePath(str(Path(QgsApplication.svgPaths()[0]) / "arrows" / "NorthArrow_02.svg"))
    north.setLinkedMap(m)
    north.setNorthMode(QgsLayoutItemPicture.TrueNorth)
    north.attemptMove(QgsLayoutPoint(x + w - 17, y + 3, MM))
    north.attemptResize(QgsLayoutSize(13, 16, MM))
    layout.addLayoutItem(north)

    sb = QgsLayoutItemScaleBar(layout)
    sb.setStyle("Single Box")
    sb.setLinkedMap(m)
    sb.setUnits(QgsUnitTypes.DistanceKilometers)
    sb.setUnitLabel("km")
    sb.setNumberOfSegments(n_seg)
    sb.setNumberOfSegmentsLeft(0)
    sb.setUnitsPerSegment(seg_km)
    sb.setBackgroundEnabled(True)
    sb.attemptMove(QgsLayoutPoint(x + bar_x, y + h - 20, MM))
    layout.addLayoutItem(sb)
    return m


def main(root, az_repo, az_zones):
    root, az_repo = Path(root), Path(az_repo)
    out_dir = root / "outputs_uttarakhand"
    proj = QgsProject.instance()
    proj.clear()
    proj.setCrs(QgsCoordinateReferenceSystem("EPSG:32644"))
    tree = proj.layerTreeRoot()

    # ---- layers
    az = {
        "boundary": vector(az_repo / "final_maps" / "AIZWAL.shp", "Aizawl district boundary", outline()),
        "points": vector(az_repo / "final_maps" / "Aizawl_Points_UTM.gpkg", "Aizawl landslides (GLC, 22)",
                         triangles()),
        "zones": zones_layer(az_zones, "Aizawl FR zones (17 factors, 30 m)"),
    }
    uk = {
        "boundary": vector(out_dir / "boundary" / "uttarakhand_boundary.gpkg", "Uttarakhand boundary",
                           outline()),
        "districts": vector(out_dir / "boundary" / "uttarakhand_districts.gpkg", "Uttarakhand districts",
                            outline("0.2")),
        "points": vector(out_dir / "fr_primary" / "landslide_points.gpkg",
                         "Uttarakhand landslides (GLC <= 5 km, 79)", triangles()),
        "zones": zones_layer(out_dir / "fr_primary" / "LSI_zones_5.tif",
                             "Uttarakhand FR zones (17 factors, 30 m)"),
    }
    isro = out_dir / "isro_trained" / "LSI_zones_5.tif"
    for grp_name, d in (("Aizawl", az), ("Uttarakhand", uk)):
        grp = tree.addGroup(grp_name)
        for lyr in d.values():
            proj.addMapLayer(lyr, False)
            grp.addLayer(lyr)
    if isro.exists():
        lyr = zones_layer(isro, "Uttarakhand FR zones, ISRO-trained (30 m)")
        proj.addMapLayer(lyr, False)
        tree.findGroup("Uttarakhand").addLayer(lyr).setItemVisibilityChecked(False)

    az_ext = az["zones"].extent()
    from qgis.core import QgsCoordinateTransform
    az_ext.combineExtentWith(QgsCoordinateTransform(az["boundary"].crs(), az["zones"].crs(), proj)
                             .transformBoundingBox(az["boundary"].extent()))
    az_ext.scale(1.04)
    uk_ext = uk["boundary"].extent()
    uk_ext.scale(1.05)
    az_crs, uk_crs = az["zones"].crs(), uk["boundary"].crs()

    # ---- bookmarks + default view
    bm = proj.bookmarkManager()
    for name, ext, crs in (("Uttarakhand", uk_ext, uk_crs), ("Aizawl", az_ext, az_crs)):
        b = QgsBookmark()
        b.setName(name)
        b.setExtent(QgsReferencedRectangle(ext, crs))
        bm.addBookmark(b)
    proj.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(uk_ext, uk_crs))

    # ---- layout: A3 landscape, two frames
    layout = QgsPrintLayout(proj)
    layout.initializeDefaults()
    layout.setName("Aizawl vs Uttarakhand")
    page = layout.pageCollection().page(0)
    page.setPageSize("A3", page.Landscape)  # 420 x 297 mm

    label(layout, "Landslide susceptibility with the same 17-factor FR method: Aizawl vs Uttarakhand",
          10, 7, 18, bold=True)
    label(layout, "Both trained on NASA Global Landslide Catalog points. Each map is drawn in its own UTM zone "
          "at its own scale (note the scale bars: Uttarakhand is 15.5x larger).", 10, 17, 10,
          color="#4b5563")

    top, h = 34, 214
    az_w, uk_w = 108, 222
    az_map = map_frame(layout, [az["points"], az["boundary"], az["zones"]], "EPSG:32646", az_ext,
                       14, top, az_w, h, seg_km=5, n_seg=4, bar_x=az_w - 52)
    uk_map = map_frame(layout, [uk["points"], uk["boundary"], uk["districts"], uk["zones"]],
                       "EPSG:32644", uk_ext, 14 + az_w + 22, top, uk_w, h, seg_km=25, n_seg=4)

    label(layout, "Aizawl, Mizoram (3,445 km², 22 points)", 14, top - 7, 12, bold=True)
    label(layout, "Uttarakhand (53,418 km², 79 points)", 14 + az_w + 22, top - 7, 12, bold=True)
    stats_y = top + h + 13
    label(layout, "FR prediction AUC 0.792 · RF / LR / XGB LOOCV 0.83 / 0.77 / 0.73\n"
          "Very high: 8.0% of area, 72.7% of points\nBuilt-up land alone (no fit): AUC 0.83",
          14, stats_y, 9, color="#111827", w=az_w)
    label(layout, "FR prediction AUC 0.823 · RF / LR / XGB LOOCV 0.90 / 0.90 / 0.87\n"
          "Very high: 11.3% of area, 65.8% of points\nNearness to roads alone (no fit): AUC 0.79 · "
          "on 6,825 ISRO-mapped landslides the FR map scores 0.48",
          14 + az_w + 22, stats_y, 9, color="#111827", w=uk_w)

    legend = QgsLayoutItemLegend(layout)
    legend.setLinkedMap(uk_map)
    legend.setTitle("Susceptibility zone")
    legend.setAutoUpdateModel(False)
    rg = legend.model().rootGroup()
    rg.removeAllChildren()
    node = rg.addLayer(uk["zones"])
    node.setName("")
    n = len(legend.model().layerLegendNodes(node))
    QgsMapLayerLegendUtils.setLegendNodeOrder(node, list(range(1, n)))
    legend.model().refreshLayerLegend(node)
    pn = rg.addLayer(uk["points"])
    pn.setName("Landslide (GLC)")
    bn = rg.addLayer(uk["boundary"])
    bn.setName("Boundary")
    legend.setStyleFont(QgsLegendStyle.Title, QFont("Arial", 11, QFont.Bold))
    legend.attemptMove(QgsLayoutPoint(14 + az_w + 22 + uk_w + 6, top + 4, MM))
    layout.addLayoutItem(legend)
    _ = az_map
    proj.layoutManager().addLayout(layout)

    qgz = out_dir / "Aizawl_vs_Uttarakhand.qgz"
    print("wrote", qgz, proj.write(str(qgz)))
    png = out_dir / "figures" / "UK_QGIS_compare.png"
    s = QgsLayoutExporter.ImageExportSettings()
    s.dpi = 150
    print("layout png", png, QgsLayoutExporter(layout).exportToImage(str(png), s) == QgsLayoutExporter.Success)


if __name__ == "__main__":
    qgs = QgsApplication([], False)
    qgs.initQgis()
    try:
        main(*sys.argv[1:4])
    finally:
        qgs.exitQgis()
