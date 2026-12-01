#!/usr/bin/env bash
# CPU smoke test of the launcher (pipeline.py) on synthetic images: the stages test (without a GPU: the
# estimate only), select, diffusion, full, budget, seeds and analyze, with TWO processes at a time, then the same
# command again (everything is skipped), then the packaging. The baseline CNN stands in for the backbones and a
# tiny random pipeline (tests/tiny_sd.py) for Stable Diffusion; two folds; the numbers are meaningless.
#   bash tests/smoke_pipeline.sh [work-dir]       PYTHON=<interpreter> to choose one (default: python)
# About 15 minutes on a desktop CPU. Nothing is downloaded (HF_HUB_OFFLINE=1 makes sure of it). Stage sensitivity
# is not run here (its top-up of 2500 images per class is too much for a CPU); its command lines are checked
# against the real argument parser in tests/test_pipeline.py. The --dev-* options exist for this test only.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
D=${1:-smoke_tmp_pipeline}
export HF_HUB_OFFLINE=1
unset DERM7PT_DIR PANDERM_CKPT
DEV="--dev-models cnn --dev-folds 0 1 --dev-runner-args no-pretrained no-quality --dev-analyze-args bootstrap=100 \
--dev-set max_epochs=2 patience=1 crt_epochs=1 al_epochs_per_round=1 st_epochs_per_round=1 st_iterations=2 \
fixmatch_epochs=1 bald_mc_samples=2 synth_target_per_class=40 \
--dev-sd-set base_model=$D/tiny_sd resolution=32 train_steps=4 train_batch_size=2 lr_warmup_steps=1 checkpoint_every=2 \
sample_steps=2 sample_batch_size=8"
RUN="--gpus 2 --num-workers 0 --ham-dir $D/data/SYNTH --isic2019-dir $D/data/SYNTH_ISIC2019 --ph2-dir $D/data/SYNTH_PH2 \
--derm7pt-dir $D/data/SYNTH_DERM7PT --cache-dir $D/cache --results $D/results"
STAGES="test select diffusion full budget seeds"

$PY tests/make_synthetic_data.py "$D/data/SYNTH"
$PY tests/tiny_sd.py "$D/tiny_sd"
# 1. a training stage refuses to start before the selection exists
if $PY pipeline.py --stage full $RUN $DEV > "$D/refused.log" 2>&1; then
  echo "SMOKE TEST FAILED: stage full started without the selection"; exit 1
fi
grep -q "refuses to start" "$D/refused.log"
[ ! -d "$D/results/main/fold0" ] || { echo "SMOKE TEST FAILED: a run was written before the selection"; exit 1; }
# 2. the stages, two processes each
$PY pipeline.py --stage $STAGES $RUN $DEV | tee "$D/run1.log"
grep -q "stages: test complete, select complete, diffusion complete, full complete, budget complete, seeds complete" "$D/run1.log"
grep -q "ESTIMATE, NOT MEASURED" "$D/run1.log"
[ -s "$D/results/stage_plan.json" ] || { echo "SMOKE TEST FAILED: no stage_plan.json"; exit 1; }
# 3. the same command again: nothing is run
$PY pipeline.py --stage $STAGES $RUN $DEV | tee "$D/run2.log"
[ "$(grep -c 'complete: every run is finished with the current code' "$D/run2.log")" = 5 ]
$PY - "$D" <<'PYEOF'
import glob, json, os, sys
d = sys.argv[1]
main = os.path.join(d, "results", "main")
runs = glob.glob(os.path.join(main, "fold*", "cnn", "*.json"))
assert len(runs) == 2 * (9 + 21), len(runs)                 # 2 folds x (9 full-label runs + 7 conditions x 3 budgets)
configs = [json.load(open(p)) for p in glob.glob(os.path.join(main, "config_*.json"))]
assert len(configs) == 4 and len({c["pid"] for c in configs}) == 4, len(configs)   # 2 processes x 2 stages, one record each
assert sorted(tuple(c["folds"]) for c in configs) == [(0,), (0,), (1,), (1,)]       # each process had its own cell
by_file = {os.path.basename(p) for p in glob.glob(os.path.join(main, "config_*.json"))}
assert {json.load(open(r))["config_file"] for r in runs} == by_file
assert len(glob.glob(os.path.join(d, "results", "seed_noise", "seed*", "fold*", "cnn", "baseline.json"))) == 6
assert not glob.glob(os.path.join(d, "results", "**", "_*_state.pt"), recursive=True), "weights of finished cells were kept"
for k in (0, 1):                                            # stage diffusion left the fold ready, with the code that made it
    ready = json.load(open(os.path.join(d, "cache", f"diffusion_sd_fold{k}", "ready.json")))
    assert ready["fold"] == k and ready["n_images"] > 0 and len(ready["code_sha256"]) == 64
full = open(os.path.join(d, "results", "logs", "full_gpu0.log")).read() + open(os.path.join(d, "results", "logs", "full_gpu1.log")).read()
assert "LoRA step" not in full, "stage full trained a LoRA although stage diffusion had finished the fold"
assert "start:" not in open(os.path.join(d, "run2.log")).read(), "the second call started a process"
sel = json.load(open(os.path.join(d, "results", "lr_selection.json")))
assert set(sel["selected"]) == {"cnn"}
print("launcher smoke: runs, records and resume are as expected")
PYEOF
# 4. analysis and supplement. Stage sensitivity was not run, so the protocol is not finished: stage analyze
#    must say so and must not write the release; the package is then made with --allow-incomplete
$PY pipeline.py --stage analyze $RUN $DEV | tee "$D/analyze.log"
[ -s "$D/results/main/analysis/values.json" ] || { echo "SMOKE TEST FAILED: no values.json"; exit 1; }
grep -q "results_release/ is not written yet" "$D/analyze.log"
[ ! -e "$D/results_release" ] || { echo "SMOKE TEST FAILED: an unfinished protocol was packaged"; exit 1; }
$PY scripts/package_results.py --results "$D/results" --out "$D/results_release" --allow-incomplete
[ -s "$D/results_release/MANIFEST.json" ] && [ -s "$D/results_release/main/analysis/values.json" ]     || { echo "SMOKE TEST FAILED: results_release was not written"; exit 1; }
if find "$D/results_release" -name '*.pt' -o -name '*.pth' -o -name '*.safetensors' -o -name '*.npz' -o -name '*.npy' -o -name '*.jpg' | grep -q .; then
  echo "SMOKE TEST FAILED: weights or images in the release"; exit 1
fi
echo "SMOKE TEST (launcher) PASSED: $(ls "$D"/results/main/fold*/cnn/*.json | wc -l) runs in $D/results/main"
