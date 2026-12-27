"""Render the labelled supervisor-dashboard maps with PyQGIS print layouts.

    "C:\\Program Files\\QGIS 3.44.12\\bin\\python-qgis-ltr.bat" uttarakhand/qgis_dashboard_maps.py [map ...]

Run ``python -m uttarakhand.dashboard_prep`` first. Follows the repo's map format
(``uttarakhand/maps.py``): navy title, grey method line, dashed graticule in degrees, north arrow,
0-25-50-100 km bar, class legend with "Area / FR", inventory counts, source and CRS line.
Output: ``outputs_uttarakhand/dashboard_maps/<name>.png``. Stdlib + qgis only.
"""

import json
import sys
from pathlib import Path

from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsFillSymbol, QgsHillshadeRenderer,
                       QgsLayoutExporter, QgsLayoutItemLabel, QgsLayoutItemMap, QgsLayoutItemPicture,
                       QgsLayoutItemScaleBar, QgsLayoutItemShape, QgsLayoutPoint, QgsLayoutSize,
                       QgsLineSymbol, QgsMarkerSymbol, QgsPalettedRasterRenderer, QgsPalLayerSettings,
                       QgsPrintLayout, QgsProject, QgsRasterLayer, QgsRectangle, QgsTextBufferSettings,
                       QgsTextFormat, QgsUnitTypes, QgsVectorLayer, QgsVectorLayerSimpleLabeling,
                       QgsColorRampShader, QgsRasterShader, QgsSingleBandPseudoColorRenderer)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QFont

REPO = Path(__file__).resolve().parents[1]
O = REPO / "outputs_uttarakhand"
OUT = O / "dashboard_maps"
X21 = O / "isro_trained_plus_aspect_plan_curv_profile_curv_local_relief"
MM = QgsUnitTypes.LayoutMillimeters
NAVY, GREY = "#1f3864", "#4b5563"
ZC = ["#1a9850", "#a6d96a", "#fee08b", "#fc8d59", "#d73027"]
ZN = ["Very low", "Low", "Moderate", "High", "Very high"]
S = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
SPEC = json.loads((O / "qgis_spec.json").read_text(encoding="utf-8"))
UTM44 = "EPSG:32644"
EXT = str(O / "inventory" / "external_inventories.gpkg") + "|layername=landslides|subset="
BASE_SRC = "Boundaries: geoBoundaries. Hillshade: Copernicus GLO-30. Projection: EPSG:32644 (WGS 84 / UTM 44N)."


def raster(path, name="r"):
    lyr = QgsRasterLayer(str(path), name)
    if not lyr.isValid():
        raise SystemExit(f"cannot open {path}")
    return lyr


def classes(path, colours, opacity=0.86):
    lyr = raster(path)
    lyr.setRenderer(QgsPalettedRasterRenderer(lyr.dataProvider(), 1, [
        QgsPalettedRasterRenderer.Class(int(k), QColor(c), str(k)) for k, c in colours.items()]))
    lyr.renderer().setOpacity(opacity)
    return lyr


def vector(path, symbol=None):
    lyr = QgsVectorLayer(str(path), "v", "ogr")
    if not lyr.isValid():
        raise SystemExit(f"cannot open {path}")
    if symbol:
        lyr.renderer().setSymbol(symbol)
    return lyr


def fill(edge, width, colour="0,0,0,0"):
    return QgsFillSymbol.createSimple({"color": colour, "outline_color": edge, "outline_width": str(width)})


def marker(colour, size, shape="circle", edge="white", w=0.15):
    return QgsMarkerSymbol.createSimple({"name": shape, "color": colour, "outline_color": edge,
                                         "outline_width": str(w), "size": str(size)})


def label(lyr, field, size=7.5, bold=False, expr=False):
    f = QgsTextFormat()
    f.setFont(QFont("Arial", 8, QFont.Bold if bold else QFont.Normal))
    f.setSize(size)
    f.setColor(QColor("#111827"))
    b = QgsTextBufferSettings()
    b.setEnabled(True)
    b.setSize(0.9)
    b.setColor(QColor(255, 255, 255, 225))
    f.setBuffer(b)
    p = QgsPalLayerSettings()
    p.fieldName, p.isExpression = field, expr
    p.placement = QgsPalLayerSettings.Horizontal
    p.displayAll = True
    p.setFormat(f)
    lyr.setLabeling(QgsVectorLayerSimpleLabeling(p))
    lyr.setLabelsEnabled(True)
    return lyr


def hillshade():
    h = raster(SPEC["dem"])
    h.setRenderer(QgsHillshadeRenderer(h.dataProvider(), 1, 315, 45))
    h.renderer().setOpacity(0.45)
    return h


def outline():
    return vector(O / "boundary" / "uttarakhand_boundary.gpkg", fill("#1f2937", 0.55))


def districts(named=True):
    d = vector(O / "boundary" / "uttarakhand_districts.gpkg", fill("#374151", 0.2))
    return label(d, "CASE WHEN district='Garhwal' THEN 'Pauri Garhwal' WHEN district='Hardwar' THEN 'Haridwar' "
                    "ELSE district END", expr=True) if named else d


def isro(year, colour, size=1.0):
    return vector(EXT + f"\"set\" = 'nrsc_{year}'", marker(colour, size, edge=colour, w=0))


def fmt(v):
    return f"{v:.1f}%"


def compose(name, title, sub, layers, legend, source, head=("Class", ""), notes=(), crs=UTM44, extent=None,
            grid=(1.0, 0.5), bar=25):
    """layers: top first. legend rows: (kind, colour, text, right-hand value), kind box / dot / tri / line."""
    proj = QgsProject.instance()
    proj.setCrs(QgsCoordinateReferenceSystem(crs))
    for lyr in layers:
        proj.addMapLayer(lyr, False)
    lay = QgsPrintLayout(proj)
    lay.initializeDefaults()

    def text(t, x, y, w, h, size, colour="#111827", bold=False, right=False):
        it = QgsLayoutItemLabel(lay)
        it.setText(t)
        f = QgsTextFormat()
        f.setFont(QFont("Arial", 9, QFont.Bold if bold else QFont.Normal))
        f.setSize(size)
        f.setColor(QColor(colour))
        it.setTextFormat(f)
        it.setMarginX(0)
        it.setMarginY(0)
        it.setHAlign(Qt.AlignRight if right else Qt.AlignLeft)
        it.attemptMove(QgsLayoutPoint(x, y, MM))
        it.attemptResize(QgsLayoutSize(w, h, MM))
        lay.addLayoutItem(it)

    text(title, 12, 6, 280, 9, 19, NAVY, True)
    text(sub, 12, 15.5, 280, 6, 10.5, GREY)

    m = QgsLayoutItemMap(lay)
    m.attemptMove(QgsLayoutPoint(12, 24, MM))
    m.attemptResize(QgsLayoutSize(196, 171, MM))
    lay.addLayoutItem(m)
    m.setCrs(QgsCoordinateReferenceSystem(crs))
    m.setLayers(layers)
    if extent is None:
        extent = outline().extent()
        extent.scale(1.06)
    m.zoomToExtent(extent)
    m.setFrameEnabled(True)
    m.setFrameStrokeColor(QColor("#1f2937"))
    g = m.grid()
    g.setEnabled(True)
    g.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    g.setIntervalX(grid[0])
    g.setIntervalY(grid[1])
    g.setLineSymbol(QgsLineSymbol.createSimple({"color": "#8a8fa8", "width": "0.15", "line_style": "dash"}))
    g.setAnnotationEnabled(True)
    g.setAnnotationFormat(g.DecimalWithSuffix)
    g.setAnnotationPrecision(2 if grid[1] < 0.5 else 1)
    g.setAnnotationDisplay(g.HideAll, g.Top)
    g.setAnnotationDisplay(g.HideAll, g.Right)
    g.setAnnotationDisplay(g.LatitudeOnly, g.Left)
    g.setAnnotationDisplay(g.LongitudeOnly, g.Bottom)
    g.setAnnotationDirection(g.Vertical, g.Left)

    n = QgsLayoutItemPicture(lay)
    n.setPicturePath(str(Path(QgsApplication.svgPaths()[0]) / "arrows" / "NorthArrow_04.svg"))
    n.setSvgFillColor(QColor("#111827"))
    n.attemptMove(QgsLayoutPoint(191, 28, MM))
    n.attemptResize(QgsLayoutSize(11, 16, MM))
    lay.addLayoutItem(n)
    sb = QgsLayoutItemScaleBar(lay)
    sb.setStyle("Single Box")
    sb.setLinkedMap(m)
    sb.setUnits(QgsUnitTypes.DistanceKilometers)
    sb.setUnitLabel("km")
    sb.setNumberOfSegments(4)
    sb.setNumberOfSegmentsLeft(0)
    sb.setUnitsPerSegment(bar)
    sb.setHeight(2)
    sb.setBackgroundEnabled(True)
    lay.addLayoutItem(sb)
    sb.attemptMove(QgsLayoutPoint(15, 180, MM))

    x, y = 214, 27
    text(head[0], x, y, 40, 6, 11, NAVY, True)
    if head[1]:
        text(head[1], 246, y, 45, 6, 11, NAVY, True, True)
    y += 8.5
    for kind, colour, t, val in legend:
        if kind == "gap":
            y += 3
            if t:
                text(t, x, y, 77, 6, 11, NAVY, True)
                y += 8
            continue
        s = QgsLayoutItemShape(lay)
        if kind == "box":
            s.setShapeType(QgsLayoutItemShape.Rectangle)
            s.setSymbol(fill("#555555", 0.15, colour))
            px, py, pw, ph = x, y, 7, 4.6
        elif kind == "line":
            s.setShapeType(QgsLayoutItemShape.Rectangle)
            s.setSymbol(fill(colour, 0.5))
            px, py, pw, ph = x, y, 7, 4.6
        elif kind == "dot":
            s.setShapeType(QgsLayoutItemShape.Ellipse)
            s.setSymbol(fill("white", 0.1, colour))
            px, py, pw, ph = x + 2.1, y + 0.9, 2.8, 2.8
        else:
            s.setShapeType(QgsLayoutItemShape.Triangle)
            s.setSymbol(fill("white", 0.1, colour))
            px, py, pw, ph = x + 1.6, y + 0.4, 3.8, 3.8
        s.attemptMove(QgsLayoutPoint(px, py, MM))
        s.attemptResize(QgsLayoutSize(pw, ph, MM))
        lay.addLayoutItem(s)
        text(t, x + 9.5, y + 0.4, 46 if val else 68, 5 * (1 + t.count("\n")), 9.5)
        if val:
            text(val, 246, y + 0.4, 45, 5, 9.5, GREY, False, True)
        y += 7.2 + 4 * t.count("\n")
    y += 3
    for t in notes:
        lines = t.count("\n") + 1
        text(t, x, y, 77, 4.6 * lines + 1, 9.5, NAVY)
        y += 4.6 * lines + 2.5
    text(source, 12, 201.5, 280, 7, 7.5, GREY)

    st = QgsLayoutExporter.ImageExportSettings()
    st.dpi = 200
    res = QgsLayoutExporter(lay).exportToImage(str(OUT / f"{name}.png"), st)
    print(name, "ok" if res == QgsLayoutExporter.Success else f"FAILED {res}", flush=True)
    proj.clear()
    return res == QgsLayoutExporter.Success


def zone_rows(key):
    a = S["zones"][key]["area_pct"]
    return [("box", ZC[i], ZN[i], fmt(a[i])) for i in range(4, -1, -1)]


ZCOL = dict(zip(range(1, 6), ZC))
BND = [("line", "#1f2937", "State boundary", "")]


def study():
    dem = raster(SPEC["dem"])
    stops = [(200, "#5b8c5a"), (1000, "#a9c47f"), (2000, "#e8d9a0"), (3000, "#c79a63"), (4500, "#8b6a47"),
             (6000, "#d9d9d9"), (7800, "#ffffff")]
    sh = QgsColorRampShader(200, 7800)
    sh.setColorRampItemList([QgsColorRampShader.ColorRampItem(v, QColor(c), str(v)) for v, c in stops])
    rs = QgsRasterShader()
    rs.setRasterShaderFunction(sh)
    dem.setRenderer(QgsSingleBandPseudoColorRenderer(dem.dataProvider(), 1, rs))
    dem.renderer().setOpacity(0.6)
    leg = [("box", c, f"{v:,} m", "") for v, c in reversed(stops)]
    return compose("01_study_area", "Study area: Uttarakhand", "Elevation with hillshade, 13 districts, 53,418 km²",
                   [districts(), outline(), dem, hillshade()], leg + BND,
                   "Elevation: Copernicus GLO-30 (30 m). " + BASE_SRC, ("Elevation", ""),
                   ["Colours blend between these heights."])


def inventory():
    c = {"2014": "#1d4ed8", "2017": "#d97706", "2023": "#be123c"}
    n = {"2014": 1599, "2017": 455, "2023": 4771}
    return compose("02_isro_inventory", "Where ISRO mapped landslides", "6,825 landslides mapped by ISRO/NRSC from "
                   "satellite images, by mapping year",
                   [districts(), outline(), isro("2017", c["2017"], 1.2), isro("2014", c["2014"], 1.1),
                    isro("2023", c["2023"], 0.9), hillshade()],
                   [("dot", c[k], k, f"{n[k]:,}") for k in ("2014", "2017", "2023")] + BND,
                   "Landslides: ISRO/NRSC, Bhuvan (view only, not for redistribution). " + BASE_SRC,
                   ("Mapping year", "Landslides"))


def news():
    return compose("03_zones_news_trained", "Map trained on news reports", "Frequency Ratio, 17 factors, 79 NASA GLC "
                   "landslides, Jenks zones, 30 m",
                   [vector(O / "fr_primary" / "landslide_points.gpkg", marker("#111111", 2.8, "triangle", "white", 0.2)),
                    districts(), outline(), classes(O / "fr_primary" / "LSI_zones_5.tif", ZCOL), hillshade()],
                   zone_rows("fr_news17") + [("tri", "#111111", "GLC landslide", "n = 79")] + BND,
                   "Landslides: NASA Global Landslide Catalog, located to 5 km or better. " + BASE_SRC,
                   ("Zone", "Area"))


def isro_fr():
    return compose("04_zones_isro_trained", "Map trained on ISRO landslides", "Frequency Ratio, same 17 factors, 6,825 "
                   "ISRO landslides, Jenks zones, 30 m",
                   [districts(), outline(), classes(O / "isro_trained" / "LSI_zones_5.tif", ZCOL), hillshade()],
                   zone_rows("fr_isro17") + BND, "Landslides: ISRO/NRSC, Bhuvan. " + BASE_SRC, ("Zone", "Area"))


def shift():
    cols = ["#2166ac", "#92c5de", "#f0f0f0", "#f4a582", "#b2182b"]
    names = ["2 or more zones lower", "1 zone lower", "Same zone", "1 zone higher", "2 or more zones higher"]
    a = S["zone_shift_area_pct"]
    return compose("05_zone_shift", "What changed when the training data changed", "ISRO-trained zone minus "
                   "news-trained zone, Frequency Ratio, same 17 factors",
                   [districts(), outline(), classes(OUT / "zone_shift.tif", dict(zip(range(1, 6), cols))), hillshade()],
                   [("box", cols[i], names[i], fmt(a[i])) for i in range(4, -1, -1)] + BND,
                   "Derived from maps 03 and 04. " + BASE_SRC, ("ISRO-trained map is", "Area"))


def best():
    return compose("06_best_map_xgb21", "Current best map: XGBoost, 21 factors", "Trained on 6,825 ISRO landslides, "
                   "30 m, five equal-area zones",
                   [districts(), outline(), classes(X21 / "xgb_zones_30m.tif", ZCOL), hillshade()],
                   zone_rows("xgb_isro21") + BND, "Landslides: ISRO/NRSC, Bhuvan. " + BASE_SRC, ("Zone", "Area"))


def regions():
    c = {"foothills": "#2a78d6", "garhwal": "#eda100", "kumaon": "#1baf7a"}
    layers = []
    for r, col in c.items():
        v = vector(str(OUT / "regions.gpkg") + f"|subset=\"region\" = '{r}'", fill("#1f2937", 0.5, col))
        v.setOpacity(0.55)
        layers.append(v)
    auc = {"foothills": ("0.943", "1,502"), "garhwal": ("0.920", "4,833"), "kumaon": ("0.836", "480")}
    lab = vector(OUT / "regions.gpkg", fill("#1f2937", 0.5))
    label(lab, "CASE " + " ".join(f"WHEN region='{r}' THEN '{r.title()}' || '\\n' || 'AUC {a[0]}'"
                                  for r, a in auc.items()) + " END", 15, True, True)
    return compose("07_region_holdout", "Does it work where it was never trained?", "Each region left out of training, "
                   "then predicted. XGBoost, 17 factors",
                   [lab, districts(False), outline()] + layers + [hillshade()],
                   [("box", c[r], r.title(), auc[r][0]) for r in c] + BND,
                   "Test landslides: ISRO/NRSC, Bhuvan. " + BASE_SRC, ("Region left out", "AUC"),
                   ["Test landslides: Foothills 1,502,\nGarhwal 4,833, Kumaon 480."])


def roads():
    cols = {1: "#4292c6", 2: "#85bcdb", 3: "#b8d8ea", 4: "#dcecf5", 5: "#f7fbff"}
    names = ["0-250 m", "250-500 m", "500-1,000 m", "1-2 km", "Over 2 km"]
    f = S["fr"]["roads_dist"]
    return compose("08_roads_gsi", "Field-mapped landslides follow the roads", "Distance to nearest road, with 5,420 "
                   "GSI field-validated landslides",
                   [vector(EXT + "\"set\" = 'gsi_field'", marker("#9f1239", 0.9, edge="#9f1239", w=0)),
                    districts(), outline(), classes(O / "sonker_17" / "S17_15_Distance_roads_classes.tif", cols),
                    hillshade()],
                   [("box", cols[i], names[i - 1], fmt(f[str(i)][0])) for i in range(1, 6)]
                   + [("dot", "#9f1239", "GSI landslide", "n = 5,420")] + BND,
                   "Roads: OpenStreetMap. Landslides: Geological Survey of India, Bhusanket. " + BASE_SRC,
                   ("Distance to road", "Area"))


FACT = {
    "altitude": ("09_factor_altitude", "Altitude", "04 Altitude", "Copernicus GLO-30"),
    "faults_dist": ("10_factor_faults", "Distance to faults", "11 Distance to faults (GEM)", "GEM Active Faults"),
    "geology": ("11_factor_geology", "Geology", "08 Geology (GLiM lithology)", "GLiM lithology"),
    "rainfall": ("12_factor_rainfall", "Mean annual rainfall", "01 Rainfall (CHIRPS 1991-2020 mean annual)",
                 "CHIRPS 1991-2020"),
    "slope": ("13_factor_slope", "Slope", "03 Slope", "Copernicus GLO-30"),
    "aspect": ("14_factor_aspect", "Aspect (direction the slope faces)", "X01 Aspect", "Copernicus GLO-30"),
}


def factor(key):
    name, title, layer, src = FACT[key]
    spec = next(r for r in SPEC["rasters"] if r["name"] == layer)
    f = S["fr"][key]
    rain = {1: "378-984 mm", 2: "984-1,140 mm", 3: "1,140-1,230 mm", 4: "1,230-1,350 mm", 5: "1,350-1,990 mm"}
    rows, cols = [], {}
    for k, c, lab in spec["classes"]:
        cols[k] = c
        lab = rain[k] if key == "rainfall" else lab.split(" (FR")[0].split(" (ISRO")[0]
        area, _, fr = f[str(k)]
        if area >= 0.1:  # an FR on a sliver of the state is noise
            rows.append(("box", c, lab.replace("sediments", "sedim.").replace("sedimentary", "sedim."),
                         f"{area:.1f}% · {fr:.2f}"))
    notes = ["FR above 1: more ISRO landslides than\nits share of the state's area."]
    if key == "geology":
        notes.append("Classes under 0.1% of the state are\nleft out of the legend.")
    return compose(name, title, "17 + 4 factor set, 30 m classes, FR from 6,825 ISRO landslides",
                   [districts(), outline(), classes(spec["path"], cols), hillshade()], rows + BND,
                   f"Factor: {src}. Landslides: ISRO/NRSC, Bhuvan. " + BASE_SRC, ("Class", "Area · FR"), notes)


def aizawl():
    r = raster(REPO / "final_maps" / "sonker_17" / "LSI_FR17_zones_30m.tif")
    e = QgsRectangle(r.extent())
    e.scale(1.05)
    pts = vector(REPO / "final_maps" / "Aizawl_Points_UTM.gpkg", marker("#111111", 3.2, "triangle", "white", 0.25))
    return compose("15_aizawl", "Aizawl, Mizoram: the first study area", "Frequency Ratio, 17 factors, 22 NASA GLC "
                   "landslides, 30 m", [pts, classes(REPO / "final_maps" / "sonker_17" / "LSI_FR17_zones_30m.tif",
                                                     ZCOL, 1.0)],
                   zone_rows("aizawl_fr17") + [("tri", "#111111", "GLC landslide", "n = 22")],
                   "Landslides: NASA Global Landslide Catalog. Projection: EPSG:32646 (WGS 84 / UTM 46N).",
                   ("Zone", "Area"), crs="EPSG:32646", extent=e, grid=(0.5, 0.25), bar=10)


MAPS = {"study": study, "inventory": inventory, "news": news, "isro_fr": isro_fr, "shift": shift, "best": best,
        "regions": regions, "roads": roads, "aizawl": aizawl, **{k: (lambda k=k: factor(k)) for k in FACT}}

if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    try:
        ok = all([MAPS[k]() for k in (sys.argv[1:] or MAPS)])
    finally:
        QgsProject.instance().clear()
        app.exitQgis()
    sys.exit(0 if ok else 1)
