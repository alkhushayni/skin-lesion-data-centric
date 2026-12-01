#!/usr/bin/env bash
# Seed-noise floor (ANALYSIS_PLAN.md section 7): the baseline of every protocol-v2 backbone is trained again
# with 3 extra training seeds on all five folds. Same folds and validation sets as results/main; only the
# initial head weights, the mini-batch order and the augmentation draws change.
# analyze.py --seed-noise results/seed_noise turns the 3 runs into the floor (2 x SD) of each backbone.
# Usage: bash run_seed_noise.sh data/HAM10000 [data/ISIC2019] [data/PH2] [data/Derm7pt]
# Without the fourth argument the Derm7pt folder is the environment variable DERM7PT_DIR, as in the main run.
set -e
DATA=${1:-data/HAM10000}
ISIC=${2:-}
PH2=${3:-}
D7=${4:-}
for s in 1 2 3; do
  python run_experiments.py --data-dir "$DATA" --isic2019-dir "$ISIC" --ph2-dir "$PH2" --derm7pt-dir "$D7" \
      --cache-dir cache --strategies baseline --out-dir results/seed_noise/seed$s --set train_seed=$s
done
