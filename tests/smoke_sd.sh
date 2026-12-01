#!/usr/bin/env bash
# CPU smoke test of the diffusion_sd condition: synthetic images (tests/make_synthetic_data.py) and a tiny
# random pipeline with the classes of Stable Diffusion (tests/tiny_sd.py). Nothing is downloaded, it takes a
# few minutes, and the generated images are noise: it checks that every step runs and writes its files.
#   bash tests/smoke_sd.sh [work-dir]       PYTHON=<interpreter> to choose one (default: python)
# Steps: data + tiny pipeline -> diffusion_sd.py stopped by a deadline before its first step -> diffusion_sd.py
# again (fold 0 complete) -> run_experiments.py with baseline and diffusion_sd on folds 0 and 1 (fold 0 from
# the cache, fold 1 produced by the runner) -> the same command again (everything skipped) -> file checks.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
D=${1:-smoke_tmp_sd}
SD="base_model=$D/tiny_sd resolution=32 train_steps=4 train_batch_size=2 lr_warmup_steps=1 checkpoint_every=2 \
sample_steps=2 sample_batch_size=8"
SET="max_epochs=2 patience=1 synth_target_per_class=40"
DATA="--data-dir $D/data/SYNTH --cache-dir $D/cache"
RUN="$DATA --models cnn --budget-models cnn --num-workers 0 --no-pretrained --no-lr-selection --no-quality \
--lr-selection $D/results/none.json --out-dir $D/results/main --strategies baseline diffusion_sd --folds 0 1"

$PY tests/make_synthetic_data.py "$D/data/SYNTH"
$PY tests/tiny_sd.py "$D/tiny_sd"
$PY diffusion_sd.py $DATA --folds 0 --no-quality --deadline-hours 0.0000001 --set $SET --sd-set $SD | tee "$D/gen1.log"
grep -q "fold 0: not finished" "$D/gen1.log"
$PY diffusion_sd.py $DATA --folds 0 --no-quality --set $SET --sd-set $SD | tee "$D/gen2.log"
grep -q "LoRA training continues at step 0/4" "$D/gen2.log"
grep -q "fold 0: .* synthetic images ready" "$D/gen2.log"
$PY run_experiments.py $RUN --set $SET --sd-set $SD | tee "$D/run1.log"
$PY run_experiments.py $RUN --set $SET --sd-set $SD | tee "$D/run2.log"
$PY - "$D" <<'EOF'
import glob, json, os, sys
import numpy as np
d = sys.argv[1]
log1, log2 = open(os.path.join(d, "run1.log")).read(), open(os.path.join(d, "run2.log")).read()
assert "diffusion_sd fold0 LoRA step" not in log1, "fold 0 was trained again although its LoRA is in the cache"
assert "diffusion_sd fold1 LoRA step 4/4" in log1 and log2.count("(done)") == 4 and "LoRA" not in log2
for k in (0, 1):
    fold_dir = os.path.join(d, "cache", f"diffusion_sd_fold{k}")
    for f in ("manifest.json", "report.json", "lora/pytorch_lora_weights.safetensors", "lora/train_images.json"):
        assert os.path.exists(os.path.join(fold_dir, f)), (k, f)
    assert not os.path.exists(os.path.join(fold_dir, "busy.lock")) and not os.path.exists(os.path.join(fold_dir, "lora", "checkpoint.pt"))
    split = json.load(open(os.path.join(d, "results", "main", "splits", f"fold{k}.json")))
    lora_images = set(json.load(open(os.path.join(fold_dir, "lora", "train_images.json"))))
    assert lora_images == set(split["train"]) and not lora_images & (set(split["val"]) | set(split["test"]))
    info = json.load(open(os.path.join(d, "results", "main", f"fold{k}", "cnn", "diffusion_sd.json")))
    report = json.load(open(os.path.join(d, "results", "main", f"diffusion_sd_report_fold{k}.json")))
    per_class = info["extras"]["synthetic_per_class"]
    stored = {c: sum(len(np.load(f)) for f in glob.glob(os.path.join(fold_dir, "samples", c, "*.npy"))) for c in per_class}
    assert sum(per_class.values()) > 0 and all(stored[c] == n for c, n in per_class.items()), (per_class, stored)
    assert all(report[c]["n_real"] + report[c]["n_generated"] == 40 for c in report) and set(report) == {c for c, n in per_class.items() if n}
    z = np.load(os.path.join(d, "results", "main", f"fold{k}", "cnn", "diffusion_sd.npz"), allow_pickle=True)
    assert len(z["y"]) == len(split["test"]) and len(z["val_y"]) == len(split["val"])
cfgs = [json.load(open(f)) for f in glob.glob(os.path.join(d, "results", "main", "config_*.json"))]
assert cfgs and all(c["sd_config"]["train_steps"] == 4 and c["sd_config"]["lora_rank"] == 16 for c in cfgs)
print(f"SMOKE TEST (diffusion_sd) PASSED: {len(glob.glob(os.path.join(d, 'results', 'main', 'fold*', 'cnn', '*.json')))} runs in {d}/results/main")
EOF
