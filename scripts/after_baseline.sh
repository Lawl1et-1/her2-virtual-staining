#!/usr/bin/env bash
# Runs everything that needs the local GPU once the baseline has stopped.
# Idempotent: each step is skipped if its output exists, so it can be rerun
# after a crash or reboot (classifier training also resumes from latest.pt).
#   bash scripts/after_baseline.sh [checkpoint]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
CK=${1:-checkpoints/pyramidp2p_local_seed42/G_final.pt}

# 1. inference mode for the baseline, chosen on VAL (never on test).
#    Tile overlap (default 0.5) was also chosen on val: 0.25 left seams, val KID 0.189 vs 0.139.
for T in 0 256; do
  [ -f results/pyramidp2p_val_t$T/summary_val.json ] || \
    $PY -m her2vs.evaluate_translation --ckpt "$CK" --name pyramidp2p_val_t$T --split val --tile $T --no-fid
done
TILE=$($PY - <<'EOF'
import json
s = {t: json.load(open(f"results/pyramidp2p_val_t{t}/summary_val.json"))["model"]["dab_block_mae"] for t in (0, 256)}
print(min(s, key=s.get))
EOF
)
echo "baseline inference: tile=$TILE (lower val block DAB error)"

# 2. baseline on the test split with the chosen mode
[ -f results/pyramidp2p/summary_test.json ] || \
  $PY -m her2vs.evaluate_translation --ckpt "$CK" --name pyramidp2p --split test --tile $TILE

# 2b. pre-collapse checkpoint (the discriminator overpowered the generator from ~epoch 32; reported for comparison)
[ -f results/pyramidp2p_ep30/summary_test.json ] ||   $PY -m her2vs.evaluate_translation --ckpt checkpoints/pyramidp2p_local_seed42/G_epoch030.pt --name pyramidp2p_ep30 --split test --tile $TILE

# 3. HER2 classifier on real IHC (Phase 4), then its score on real test IHC and on baseline outputs
[ -f checkpoints/her2_classifier/best.pt ] && grep -q temperature <($PY -c "import torch;print(list(torch.load('checkpoints/her2_classifier/best.pt',weights_only=False)))") || \
  $PY -m her2vs.classifier train --config configs/classifier.yaml
[ -f results/classifier/pred_real_test.csv ] || \
  $PY -m her2vs.classifier predict --ckpt checkpoints/her2_classifier/best.pt --split test --source real
[ -f results/classifier/pred_pyramidp2p_test.csv ] || \
  $PY -m her2vs.classifier predict --ckpt checkpoints/her2_classifier/best.pt --split test --source pyramidp2p
[ -f results/classifier/pred_pyramidp2p_ep30_test.csv ] ||   $PY -m her2vs.classifier predict --ckpt checkpoints/her2_classifier/best.pt --split test --source pyramidp2p_ep30

# 4. baseline uncertainty: no dropout in the baseline, so test-time augmentation only (8 dihedral views).
#    Gives the demo real maps before ASP exists and runs the Phase 3 analysis end to end.
[ -f results/precomputed/pyramidp2p/test_uncertainty/meta.json ] ||   $PY -m her2vs.uncertainty --ckpt "$CK" --name pyramidp2p --split test --tta 0 1 2 3 4 5 6 7 --mc-samples 1 --tile $TILE
[ -f results/pyramidp2p/uncertainty_test/summary.json ] ||   $PY -m her2vs.eval.uncertainty_analysis --name pyramidp2p --split test
[ -f results/classifier/report_pyramidp2p_test.json ] ||   $PY -m her2vs.classifier report --gen pyramidp2p --split test
$PY scripts/make_figures.py --names pyramidp2p pyramidp2p_ep30
echo "after_baseline: all done"
