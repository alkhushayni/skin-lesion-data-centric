"""Copy what is committed as the results of protocol v2 from results/ into results_release/.

    python scripts/package_results.py [--results results] [--out results_release] [--allow-incomplete]
    git add results_release && git commit -m "Results of protocol v2" && git tag v2-results

Copied, with the folder layout of results/ (so the `config_file` of a run record still names its record):
  main/splits/                      the image ids of every split of every fold
  main/analysis/*.csv, *.json       every table (comparisons_internal.csv, comparisons_external.csv, ...), values.json
  main/analysis/fig_*.png           the figures
  */fold<k>/<backbone>/<run>.json   the run records (main, seed_noise/seed<s>, sens/<setting>)
  */config_*.json                   the configuration record of every process
  main/diffusion_sd_report_fold*.json, lr_selection.json, lr_selection_runs/, stage_plan.json, gpu_memory.json,
  backbone_benchmark.json, diffusion_sd_benchmark.json, fold_sizes.json, startup.json, code_fingerprints.json
and MANIFEST.json (what was copied, the runs expected and found per stage, the code version).

Never copied: model weights (*.pt, *.pth, *.safetensors, *.ckpt, ...), images and image arrays (*.jpg, *.bmp,
*.npy, ..., also the predictions *.npz and every *.png that is not a figure of the analysis), logs, results/stale/,
the per-image tables of the external sets (external_*.csv), Supplementary_Material.docx (supplement.py builds it
again from the tables). The copy is checked afterwards: a weight or image file anywhere in results_release/,
or a file above --max-mb, stops the script with an error.

Without --allow-incomplete the script stops if a run of the protocol is missing or was written by other code
than the code that is checked out (pipeline.py decides this as it does for resuming).
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline                                             # noqa: E402
from runinfo import code_digest, git_commit                 # noqa: E402

WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".ckpt", ".bin", ".onnx", ".h5", ".pkl", ".pickle")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".dcm", ".npy", ".npz")
# what is copied: patterns relative to the results folder
PATTERNS = [
    "main/splits/*.json",
    "main/analysis/*.csv", "main/analysis/*.json", "main/analysis/fig_*.png",
    "main/fold*/*/*.json", "seed_noise/*/fold*/*/*.json", "sens/*/fold*/*/*.json",
    "main/config_*.json", "seed_noise/*/config_*.json", "sens/*/config_*.json",
    "main/diffusion_sd_report_fold*.json",
    "lr_selection.json", "lr_selection_runs/*/*.json",
    "stage_plan.json", "gpu_memory.json", "backbone_benchmark.json", "diffusion_sd_benchmark.json",
    "fold_sizes.json", "startup.json", "code_fingerprints.json",
]
MANIFEST = "MANIFEST.json"


def is_figure(rel):
    parts = rel.replace(os.sep, "/").split("/")
    return len(parts) >= 2 and parts[-2] == "analysis" and parts[-1].startswith("fig_") and parts[-1].lower().endswith(".png")


def allowed(rel):
    """May a file with this path (relative to the results folder) be released?"""
    low = rel.lower()
    if low.endswith(WEIGHT_SUFFIXES):
        return False
    if low.endswith(IMAGE_SUFFIXES):
        return is_figure(rel)                               # the only images: the figures of the analysis
    return low.endswith((".json", ".csv"))


def release_files(results):
    """Relative paths of the files to copy, sorted."""
    out = set()
    for pat in PATTERNS:
        for p in glob.glob(os.path.join(results, *pat.split("/"))):
            rel = os.path.relpath(p, results)
            if os.path.isfile(p) and not os.path.islink(p) and allowed(rel):
                out.add(rel)
    return sorted(out)


def check_release(out_dir, max_mb):
    """Stop if the release folder holds a weight file, an image that is not a figure, or a very large file."""
    bad = []
    for root, _, files in os.walk(out_dir):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), out_dir)
            if f != MANIFEST and not allowed(rel):
                bad.append(f"{rel} (weights, image or a file type that is not released)")
            elif os.path.getsize(os.path.join(root, f)) > max_mb * 2 ** 20:
                bad.append(f"{rel} (larger than {max_mb:g} MB)")
    if bad:
        raise SystemExit(f"{out_dir} holds files that must not be released:\n  " + "\n  ".join(sorted(bad)))


def completeness(results):
    """{stage: (runs expected, runs finished with the current code)} for the stages that write to results/."""
    d = pipeline.Dirs(cache=os.path.join(os.path.dirname(os.path.abspath(results)), "cache"), results=results)
    table = pipeline._read_json(os.path.join(results, "code_fingerprints.json")) or {}
    table = {**table, code_digest(pipeline.REPO): pipeline.current_fingerprints()}
    current = pipeline.current_fingerprints()
    out = {}
    for stage in ("select", "full", "budget", "seeds", "sensitivity"):
        runs = pipeline.stage_runs(stage)
        out[stage] = (len(runs), sum(pipeline.run_state(r, d, table, current) == "done" for r in runs))
    return out


def package(results, out_dir, allow_incomplete=False, max_mb=50.0, say=print):
    if not os.path.isdir(results):
        raise SystemExit(f"{results} does not exist: nothing to package")
    done = completeness(results)
    complete = all(found == expected for expected, found in done.values())
    if not complete and not allow_incomplete:
        raise SystemExit("the protocol is not complete (finished with the current code / expected): "
                         + ", ".join(f"{s} {f}/{e}" for s, (e, f) in done.items())
                         + ". Finish the stages, or pass --allow-incomplete to package what exists.")
    if os.path.exists(out_dir):                             # replace an earlier release, nothing else
        if os.listdir(out_dir) and not os.path.exists(os.path.join(out_dir, MANIFEST)):
            raise SystemExit(f"{out_dir} exists and was not written by this script (no {MANIFEST}): not replaced")
        shutil.rmtree(out_dir)
    files = release_files(results)
    for rel in files:
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(results, rel), dst)
    os.makedirs(out_dir, exist_ok=True)
    commit, dirty = git_commit()
    kinds = dict(splits=sum(f.replace(os.sep, "/").startswith("main/splits/") for f in files),
                 analysis_tables=sum("/analysis/" in f.replace(os.sep, "/") and f.endswith((".csv", ".json")) for f in files),
                 figures=sum(is_figure(f) for f in files),
                 run_records=sum(bool(re.search(r"(^|/)fold\d+/[^/]+/[^/]+\.json$", f.replace(os.sep, "/"))) for f in files),
                 config_records=sum(os.path.basename(f).startswith("config_") for f in files))
    with open(os.path.join(out_dir, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git_commit=commit,
                       git_dirty=dirty, code_sha256=code_digest(), complete=complete,
                       runs={s: dict(expected=e, finished=n) for s, (e, n) in done.items()},
                       counts=kinds, n_files=len(files), files=[x.replace(os.sep, "/") for x in files],
                       not_included="model weights, images, image arrays and predictions (*.npz), logs, stale runs, "
                                    "the per-image tables of the external sets, Supplementary_Material.docx"), f, indent=1)
    check_release(out_dir, max_mb)
    say(f"{out_dir}: {len(files)} files (" + ", ".join(f"{k} {v}" for k, v in kinds.items()) + ")"
        + ("" if complete else "  -- INCOMPLETE protocol, see MANIFEST.json"))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results_release")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--max-mb", type=float, default=50.0, help="largest file that is released")
    a = ap.parse_args()
    package(a.results, a.out, a.allow_incomplete, a.max_mb)
    print(f'next: git add {a.out} && git commit -m "Results of protocol v2" && git tag v2-results')


if __name__ == "__main__":
    main()
