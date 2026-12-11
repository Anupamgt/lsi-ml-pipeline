#!/usr/bin/env bash
# Downstream rerun once every continuous factor exists (after terrain, b4_stack, other_factors).
# Usage (from the repo root, Git Bash):  bash uttarakhand/run_all.sh > outputs_uttarakhand/run_all.log 2>&1
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8  # pipeline prints box-drawing characters
cd "$(dirname "$0")/.."
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "factors (writes only missing rasters)"
python -m uttarakhand.other_factors
test ! -e outputs_uttarakhand/continuous/NDVI_IS_PLACEHOLDER || { echo "NDVI placeholder still present"; exit 1; }

step "classify"
python -m uttarakhand.classify

step "FR: primary, all points, physical-only ablation"
python -m uttarakhand.fr
python -m uttarakhand.fr --all
python -m uttarakhand.fr --physical-only

for tag in primary all; do
  cfg=configs/uttarakhand.yaml; [ "$tag" = all ] && cfg=configs/uttarakhand_all.yaml
  step "ML $tag: extract"
  mkdir -p outputs_uttarakhand/ml_$tag
  python extract_training_data.py --study-config $cfg --grid --grid-stride 8
  step "ML $tag: run_pipeline"
  python run_pipeline.py --study-config $cfg \
    --input outputs_uttarakhand/ml_$tag/landslide_training_data.csv \
    --grid outputs_uttarakhand/ml_$tag/uttarakhand_grid.csv \
    --output results/uttarakhand_$tag
  step "ML $tag: evaluate"
  python -m uttarakhand.ml_eval --tag $tag
done

step "scar-trained variant"
python -m uttarakhand.scar_transfer

step "ISRO-trained variant (needs validation/external_inventories.gpkg)"
python -m uttarakhand.isro_trained

step "maps"
python -m uttarakhand.maps

step "QGIS project + layout PNG"
"${QGIS_ROOT:-/c/Program Files/QGIS 3.44.12}/bin/python-qgis-ltr.bat" uttarakhand/qgis_project.py outputs_uttarakhand/qgis_spec.json

step "dashboard tables"
python -m uttarakhand.dashboard_export
echo "=== $(date +%H:%M:%S) done"
