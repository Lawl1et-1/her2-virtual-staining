#!/usr/bin/env bash
# Local Phase 3/4 analysis of the ASP run, after extracting asp_results.zip into the repo root.
# Uses the local GPU briefly (classifier inference): do not run while another GPU job is running.
# Idempotent: each step is skipped if its output exists.
#   bash scripts/after_asp.sh [name]     # default: asp_light if results/asp_light exists, else asp
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
NAME=${1:-$([ -d results/asp_light ] && echo asp_light || echo asp)}
CLF=checkpoints/her2_classifier/best.pt

[ -f "results/$NAME/summary_test.json" ] || { echo "results/$NAME/summary_test.json missing: extract asp_results.zip into the repo root (see KAGGLE_ASP.md)"; exit 1; }
[ -f results/precomputed/$NAME/test_uncertainty/meta.json ] || echo "WARNING: uncertainty maps incomplete (resume the Kaggle notebook): the uncertainty steps will fail"
[ -f "$CLF" ] || { echo "$CLF missing: run scripts/after_baseline.sh first (trains the HER2 classifier)"; exit 1; }

if [[ $NAME == *light* ]]; then
  # a light-copy model is compared with the light copy's real IHC (512 px JPEG), never the full-size PNGs
  export HER2VS_RAW_ROOT=${HER2VS_RAW_ROOT:-data/raw/BCI_light512}
  REAL=real_light512
else
  REAL=real
fi
echo "ASP analysis: $NAME | data $(${PY} -c 'from her2vs.utils import load_config;print(load_config("configs/data.yaml")["paths"]["raw_root"])') | real reference $REAL"

# Phase 4 reference: classifier on real IHC at the same resolution as the model's data
[ -f results/classifier/pred_${REAL}_test.csv ] || \
  $PY -m her2vs.classifier predict --ckpt $CLF --split test --source real --tag $REAL
# Phase 3: does the uncertainty map flag the errors? (oracle / random / predicted-DAB references)
[ -f results/$NAME/uncertainty_test/summary.json ] || \
  $PY -m her2vs.eval.uncertainty_analysis --name $NAME --split test
# Phase 4: HER2 score read from the generated images
[ -f results/classifier/pred_${NAME}_test.csv ] || \
  $PY -m her2vs.classifier predict --ckpt $CLF --split test --source $NAME
[ -f results/classifier/report_${NAME}_test.json ] || \
  $PY -m her2vs.classifier report --gen $NAME --split test --real $REAL
# last epoch (comparison only; the reported model is the val-KID selection)
if [ -f results/${NAME}_final/summary_test.json ]; then
  [ -f results/classifier/pred_${NAME}_final_test.csv ] || \
    $PY -m her2vs.classifier predict --ckpt $CLF --split test --source ${NAME}_final
fi
$PY scripts/make_figures.py --names $NAME pyramidp2p
echo "after_asp: done. Results: results/$NAME/, results/classifier/report_${NAME}_test.json. Demo: streamlit run app/app.py"
