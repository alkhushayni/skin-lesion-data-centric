#!/usr/bin/env bash
# CPU smoke test of the whole protocol-v2 pipeline on synthetic images (tests/make_synthetic_data.py).
# It checks that every step runs and writes its files; the numbers are meaningless.
#   bash tests/smoke.sh [work-dir]          PYTHON=<interpreter> to choose one (default: python)
# Steps: synthetic data -> scripts/select_lr.py -> run_experiments.py (every condition the code knows, also
# dcgan and balanced_softmax, which are outside protocol v2) -> baseline with the 3 extra training seeds ->
# analyze.py with the seed-noise floor -> the files every table comes from. The baseline CNN stands in for
# the backbones. External sets: ISIC 2019 (two sites, lesion_id for part of the images), PH2 and Derm7pt
# (its folder is passed with --derm7pt-dir in the main run and as DERM7PT_DIR in the seed runs: both ways).
# Label budgets: the 7 label-budget conditions of the protocol run at the three budgets of config.py (10 %,
# 25 %, 50 %; result files <condition>_b10 / _b25 / _b50); a second call runs the 4 label-budget conditions
# outside the protocol (fixmatch, st_cwl, al_lc, al_cwl) at the 50 % budget only (--label-budget 0.5).
# The analysis tests diffusion_sd in the full-label families. diffusion_sd is not in the list of conditions run
# here: it has its own, short smoke test (tests/smoke_sd.sh, tiny random pipeline). So before the analysis
# tests/standin_diffusion_sd.py copies the results of `diffusion` under that name (smoke test only).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
D=${1:-smoke_tmp}
SET="max_epochs=2 patience=1 crt_epochs=1 al_epochs_per_round=1 st_epochs_per_round=1 st_iterations=2 gan_epochs=1 \
gan_min_steps=2 synth_target_per_class=40 diff_train_steps=3 diff_resolution=32 diff_sample_steps=2 fixmatch_epochs=1 \
bald_mc_samples=2 quality_samples=8"
COMMON="--data-dir $D/data/SYNTH --cache-dir $D/cache --models cnn --num-workers 0 --no-pretrained \
--lr-selection $D/results/lr_selection.json"
unset DERM7PT_DIR
EXT="--isic2019-dir $D/data/SYNTH_ISIC2019 --ph2-dir $D/data/SYNTH_PH2 --budget-models cnn --no-quality"
D7="$D/data/SYNTH_DERM7PT"
ALL="baseline cwl focal oversample diffusion logit_adjusted_loss ldam_drw crt posthoc_la dcgan balanced_softmax \
sup selftrain fixmatch_da random al_entropy al_bald al_coreset"
EXTRA="fixmatch st_cwl al_lc al_cwl"

$PY tests/make_synthetic_data.py "$D/data/SYNTH"
$PY scripts/select_lr.py $COMMON --set $SET
$PY run_experiments.py $COMMON $EXT --derm7pt-dir "$D7" --out-dir "$D/results/main" --strategies $ALL --set $SET
$PY run_experiments.py $COMMON $EXT --derm7pt-dir "$D7" --out-dir "$D/results/main" --strategies $EXTRA \
    --label-budget 0.5 --set $SET
for s in 1 2 3; do
  DERM7PT_DIR="$D7" $PY run_experiments.py $COMMON $EXT --out-dir "$D/results/seed_noise/seed$s" \
      --strategies baseline --set $SET train_seed=$s
done
$PY tests/standin_diffusion_sd.py "$D/results/main"
$PY analyze.py --results "$D/results/main" --cache-dir "$D/cache" --seed-noise "$D/results/seed_noise" \
    --lr-selection "$D/results/lr_selection.json" --bootstrap 200
A="$D/results/main/analysis"
for f in comparisons_internal.csv comparisons_external.csv external_prior_shift.csv external_priors.csv \
         external_sets.csv seed_noise.csv process_configs.csv values.json Supplementary_Material.docx; do
  [ -s "$A/$f" ] || { echo "SMOKE TEST FAILED: $A/$f was not written"; exit 1; }
done
$PY tests/check_smoke_outputs.py "$A"
echo "SMOKE TEST PASSED: $(ls "$D"/results/main/fold*/cnn/*.json | wc -l) runs, analysis in $D/results/main/analysis"
