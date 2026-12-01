"""Smoke test only: gives the analysis `diffusion_sd` results without training Stable Diffusion.

    python tests/standin_diffusion_sd.py <results> [<results> ...]

`diffusion_sd` is the synthetic-image condition of the full-label families, but tests/smoke.sh does not train
it (Stable Diffusion has its own smoke test). For every fold and backbone that has results of `diffusion`
(the DDPM trained from scratch, which the smoke test does run) and none of `diffusion_sd`, the result files
and the quality report of `diffusion` are copied under the name `diffusion_sd`. The numbers of the smoke test
are meaningless either way; the copy only lets the analysis build its families in full. Results of a real
`diffusion_sd` run are never replaced. Never use this on results that are reported.
"""
import glob
import json
import os
import shutil
import sys

made = 0
for res in sys.argv[1:]:
    for js in sorted(glob.glob(os.path.join(res, "fold*", "*", "diffusion.json"))):
        target = os.path.join(os.path.dirname(js), "diffusion_sd.json")
        if os.path.exists(target):
            continue
        info = json.load(open(js))
        info["strategy"] = "diffusion_sd"
        info["standin_for_smoke_test"] = "copy of the diffusion run"
        shutil.copyfile(js[:-5] + ".npz", target[:-5] + ".npz")
        json.dump(info, open(target, "w"))
        made += 1
    for rep in glob.glob(os.path.join(res, "diffusion_report_fold*.json")):
        target = rep.replace("diffusion_report_fold", "diffusion_sd_report_fold")
        if not os.path.exists(target):
            shutil.copyfile(rep, target)
print(f"stand-in for the smoke test: {made} diffusion run(s) copied as diffusion_sd")
