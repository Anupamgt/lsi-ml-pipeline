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

from qgis.core import (QgsApplication, QgsCategorizedSymbolRenderer, QgsRendererCategory, QgsLayoutExporter, QgsMapLayerLegendUtils, QgsCoordinateReferenceSystem, QgsFillSymbol,
                       QgsHillshadeRenderer, QgsLayoutItemLabel, QgsLayoutItemLegend,
                       QgsLayoutItemMap, QgsLayoutItemPicture, QgsLayoutItemScaleBar,
                       QgsLayoutPoint, QgsLayoutSize, QgsMarkerSymbol, QgsPalettedRasterRenderer,
                       QgsPrintLayout, QgsProject, QgsRasterLayer, QgsReferencedRectangle, QgsUnitTypes, QgsVectorLayer)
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
    "isro23": lambda: QgsMarkerSymbol.createSimple({"name": "circle", "color": "#111827",
                                                    "outline_style": "no", "size": "1.2"}),
    "isro17": lambda: QgsMarkerSymbol.createSimple({"name": "circle", "color": "#7c3aed",
                                                    "outline_style": "no", "size": "1.2"}),
    "isro14": lambda: QgsMarkerSymbol.createSimple({"name": "circle", "color": "#1d4ed8",
                                                    "outline_style": "no", "size": "1.2"}),
    "chamoli": lambda: QgsMarkerSymbol.createSimple({"name": "square", "color": "#db2777",
                                                     "outline_color": "white", "size": "1.8"}),
    "scars": lambda: QgsMarkerSymbol.createSimple({"name": "circle", "color": "#b91c1c",
                                                   "outline_style": "no", "size": "0.6"}),
}


GSI_ALIASES = {
    "fid_gsi": "Row", "slide_no": "SLIDE NO", "state": "STATE", "district": "DISTRICT",
    "toposheet": "TOPOSHEET NO", "slide_name": "SLIDE NAME", "road_location": "NH/SH LOCATION",
    "latitude": "LATITUDE", "longitude": "LONGITUDE", "material": "MATERIAL INVOLVED",
    "movement": "MOVEMENT TYPE", "movement_group": "Movement group (cleaned)", "history": "HISTORY",
    "elev_m": "Elevation (m, GLO-30)", "slope_deg": "Slope (deg)", "road_dist_m": "Distance to road (m, OSM)",
    "zone_fr_glc": "Zone: FR, GLC-trained", "zone_rf_glc": "Zone: RF, GLC-trained",
    "zone_fr_isro": "Zone: FR, ISRO-trained", "zone_xgb_isro": "Zone: XGB, ISRO-trained",
    "zone_fr_scar": "Zone: FR, Nepal-scar-trained", "duplicate_xy": "Same point as an earlier row",
}
GSI_MOVEMENT = {"Slide": "#dc2626", "Fall / topple": "#f59e0b", "Flow / spread": "#2563eb",
                "Subsidence / creep": "#16a34a", "Mixed": "#7c3aed", "Other": "#6b7280",
                "Not recorded": "#9ca3af"}


def style_gsi(lyr):
    """Colour by movement group; GSI's headers as aliases; every field in the hover tip."""
    idx = lyr.fields().indexOf("movement_group")
    present = set(lyr.uniqueValues(idx))
    cats = []
    for val, col in GSI_MOVEMENT.items():
        if val not in present:
            continue
        sym = QgsMarkerSymbol.createSimple({"name": "circle", "color": col, "outline_color": "white",
                                            "outline_width": "0.15", "size": "1.6"})
        cats.append(QgsRendererCategory(val, sym, val))
    lyr.setRenderer(QgsCategorizedSymbolRenderer("movement_group", cats))
    for i, f in enumerate(lyr.fields()):
        if f.name() in GSI_ALIASES:
            lyr.setFieldAlias(i, GSI_ALIASES[f.name()])
    rows = "".join(f"<tr><td><b>{a}</b></td><td>[% \"{n}\" %]</td></tr>"
                   for n, a in GSI_ALIASES.items() if n != "fid_gsi")
    lyr.setMapTipTemplate(f"<table>{rows}</table>")
    lyr.setDisplayExpression('"slide_name" || \' (\' || "slide_no" || \')\'')
    # attribute table: every column shown, in the GSI order
    cfg = lyr.attributeTableConfig()
    cols = cfg.columns()
    for c in cols:
        c.hidden = False
    cfg.setColumns(cols)
    lyr.setAttributeTableConfig(cfg)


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
        if v["style"] == "gsi":
            style_gsi(lyr)
        else:
            lyr.renderer().setSymbol(STYLES[v["style"]]())
        proj.addMapLayer(lyr, False)
        node = g_vec.addLayer(lyr)
        if v["style"] in ("dots", "scars", "isro17", "isro14", "chamoli", "gsi"):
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
        if r["group"] == "Susceptibility, ISRO-trained":
            visible = False
        node.setItemVisibilityChecked(bool(visible))
    for g in ("17 factor classes", "Candidate factors (model improvement)"):
        if g in groups:
            groups[g].setExpanded(False)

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
        # open the project zoomed to the state (a headless build saves no canvas extent)
        proj.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(ext, bnd[0].crs()))
        proj.viewSettings().setPresetFullExtent(QgsReferencedRectangle(ext, bnd[0].crs()))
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

    # same project, opened on the ISRO-trained FR map with the ISRO landslides on top
    root = proj.layerTreeRoot()
    if root.findGroup("Susceptibility, ISRO-trained"):
        for node in root.findLayers():
            name = node.layer().name()
            if node.parent().name() == "Susceptibility":
                node.setItemVisibilityChecked(False)
            if name == "FR zones, ISRO-trained (30 m)" or name.startswith("ISRO NRSC landslides"):
                node.setItemVisibilityChecked(True)
            if name.startswith("Landslides (GLC"):
                node.setItemVisibilityChecked(False)
        isro_out = str(Path(out).with_name("Uttarakhand_LSI_ISRO.qgz"))
        print("wrote", isro_out, proj.write(isro_out))

    # same project, opened on the GSI field-validated landslides over the main FR map
    gsi = proj.mapLayersByName("GSI field-validated landslides (Bhusanket)")
    if gsi:
        for node in root.findLayers():
            name = node.layer().name()
            if name.startswith(("ISRO NRSC landslides", "Landslides (GLC")) or \
                    node.parent().name() == "Susceptibility, ISRO-trained":
                node.setItemVisibilityChecked(False)
            if name in ("FR LSI zones (17 factors)", "GSI field-validated landslides (Bhusanket)"):
                node.setItemVisibilityChecked(True)
        node = root.findLayer(gsi[0].id())
        node.parent().insertChildNode(0, node.clone())  # GSI points drawn on top
        node.parent().removeChildNode(node)
        gsi_out = str(Path(out).with_name("Uttarakhand_LSI_GSI.qgz"))
        print("wrote", gsi_out, proj.write(gsi_out))
    return ok


if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    try:
        ok = main(sys.argv[1])
    finally:
        app.exitQgis()
    sys.exit(0 if ok else 1)
