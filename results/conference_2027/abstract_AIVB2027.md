# Geo-AI for Viksit Bharat 2027: abstract draft (pipeline)

**Themes:** T1 Geo-AI and Spatial Intelligence (primary), T5 Disaster Risk and Resilience
**Format:** Oral
**Authors:** Anupam Sharma (presenting), Akshar Tripathi. Department of Civil and Environmental Engineering, IIT Patna, Patna, India

## Title (max 50 characters)

A Transferable Geo-AI Pipeline for Landslide Maps

## Abstract (max 200 words)

We present an open, reproducible Geo-AI pipeline for landslide susceptibility mapping that is scripted end to end, from raw open data to validated maps. It derives 17 conditioning factors at 30 m from global sources (Copernicus DEM, Sentinel-2, CHIRPS, SoilGrids, WorldCover, OpenStreetMap), models them with Frequency Ratio, Random Forest, Logistic Regression and XGBoost, and exports zoned maps, QGIS projects and a results dashboard. Its distinguishing feature is built-in validation: buffered spatial cross-validation, temporal and regional hold-outs, scoring on independent inventories, and no-fit baselines (distance to road, slope) that every model must beat. Developed for Aizawl, Mizoram (3,445 km²), the pipeline was transferred to all of Uttarakhand (53,418 km²) with its modelling core unchanged; only the study-area configuration, data preparation and class breaks were adapted. The validation exposed what cross-validation alone hides: models trained on 79 news-reported landslides scored 0.87–0.89 AUC in cross-validation but 0.45–0.50 on 6,825 ISRO-mapped landslides, and a road-distance rule outperformed them on 5,420 GSI field records (0.89). Retrained on the ISRO inventory, the same pipeline reached 0.84 on unseen years and 0.90 on held-out regions. The pipeline lets any state build susceptibility maps whose reliability is measured rather than assumed.
