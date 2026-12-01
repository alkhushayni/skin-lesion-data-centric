#!/usr/bin/env bash
# Sensitivity analysis (ANALYSIS_PLAN.md section 8; Supplementary Table S5) on EfficientNet-B0, all five folds.
# Main-setting values come from results/main; each alternative value is run here. Descriptive only, no tests.
# The learning rate, focal gamma and LDAM margin are no longer varied here: they are selected on validation
# data (scripts/select_lr.py) and the whole candidate table is reported.
# The self-training threshold is varied at the 50 % label budget only (ANALYSIS_PLAN.md, Amendment 2).
# Usage: bash run_sensitivity.sh data/HAM10000
set -e
DATA=${1:-data/HAM10000}
COMMON="--data-dir $DATA --cache-dir cache --models efficientnet_b0 --budget-models efficientnet_b0"
for v in 0.80 0.95; do
  python run_experiments.py $COMMON --strategies sup selftrain --label-budget 0.50 \
      --out-dir results/sens/st_threshold=$v --set st_threshold=$v
done
for v in 1000 2500; do
  python run_experiments.py $COMMON --strategies diffusion_sd --out-dir results/sens/synth_target_per_class=$v --set synth_target_per_class=$v
done
