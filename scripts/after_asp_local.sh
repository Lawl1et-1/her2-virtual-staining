#!/usr/bin/env bash
# Evaluation of the LOCAL ASP run (configs/asp_local256.yaml), the same steps as the baseline's
# scripts/after_baseline.sh so the two are directly comparable:
# full-resolution BCI test set, 256 px tiles with 50% overlap, same classifier, same Phase 3 analysis.
# Idempotent: each step is skipped if its output exists (rerun after a crash; uncertainty resumes).
#   bash scripts/after_asp_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
RUN=checkpoints/asp256_seed42
NAME=asp256
TILE=256          # = the training crop and the baseline's inference mode (fixed before training)
CLF=checkpoints/her2_classifier/best.pt

SEL=$RUN/G_best_val.pt     # lowest val KID, chosen during training (never on test)
[ -f "$SEL" ] || SEL=$RUN/G_final.pt
echo "after_asp_local: reported model = $SEL"

# 1. test metrics (block DAB error, PSNR, SSIM, KID, FID) + generated test images for the demo
[ -f results/$NAME/summary_test.json ] || \
  $PY -m her2vs.evaluate_translation --ckpt "$SEL" --name $NAME --split test --tile $TILE
# 1b. last epoch, for comparison only
if [ -f $RUN/G_final.pt ] && [ "$SEL" != "$RUN/G_final.pt" ]; then
  [ -f results/${NAME}_final/summary_test.json ] || \
    $PY -m her2vs.evaluate_translation --ckpt $RUN/G_final.pt --name ${NAME}_final --split test --tile $TILE
fi

# 2. uncertainty: MC Dropout (8 passes) x {identity, horizontal flip} = 16 samples per image
[ -f results/precomputed/$NAME/test_uncertainty/meta.json ] || \
  $PY -m her2vs.uncertainty --ckpt "$SEL" --name $NAME --split test --tta 0 4 --mc-samples 8 --tile $TILE --resume
# 3. does the uncertainty flag the errors? (oracle / random / predicted-DAB references, bootstrap CIs)
[ -f results/$NAME/uncertainty_test/summary.json ] || \
  $PY -m her2vs.eval.uncertainty_analysis --name $NAME --split test

# 4. HER2 score read from the generated images (classifier trained on real IHC)
[ -f results/classifier/pred_${NAME}_test.csv ] || \
  $PY -m her2vs.classifier predict --ckpt $CLF --split test --source $NAME
[ -f results/classifier/report_${NAME}_test.json ] || \
  $PY -m her2vs.classifier report --gen $NAME --split test
if [ -f results/${NAME}_final/summary_test.json ]; then
  [ -f results/classifier/pred_${NAME}_final_test.csv ] || \
    $PY -m her2vs.classifier predict --ckpt $CLF --split test --source ${NAME}_final
fi

# 5. first attempt (5-layer discriminator, collapsed at epoch ~17): its val-selected epoch 15, for comparison
D5=checkpoints/asp256d5_seed42/G_best_val.pt
if [ -f $D5 ]; then
  [ -f results/asp256d5/summary_test.json ] || \
    $PY -m her2vs.evaluate_translation --ckpt $D5 --name asp256d5 --split test --tile $TILE
  [ -f results/classifier/pred_asp256d5_test.csv ] || \
    $PY -m her2vs.classifier predict --ckpt $CLF --split test --source asp256d5
fi

$PY scripts/make_figures.py --names $NAME pyramidp2p pyramidp2p_ep30
echo "after_asp_local: all done"
