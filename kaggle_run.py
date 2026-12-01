"""Kaggle launcher (GPU T4 x2, sessions of at most 11 h): the stages of pipeline.py with the Kaggle folders.

    python kaggle_run.py --stage test
    python kaggle_run.py --stage select diffusion --prev /kaggle/input/<output of the earlier session>
    python kaggle_run.py --stage full --prev ...          # the same command again until the stage is complete

The stages and their rules are those of pipeline.py (see its text): test, select, diffusion, full, budget,
seeds, sensitivity, analyze, always in that order; one process per GPU, each with its own cells; a run that is
finished with the current code is skipped; no training before the selection is complete. Stage test prints
the GPU-hours per stage and which stages to give each session (results/stage_plan.json).

Data: the four data sets are read from the Kaggle input datasets named in datasets.json (attach them to the
notebook with "Add input"); nothing is downloaded. The launcher stops at once, naming the data set, if one is
missing. PanDerm: --panderm-ckpt (or PANDERM_CKPT) is the path of the checkpoint in a PRIVATE dataset that you
uploaded and attached; it is read where it is and never copied to /kaggle/working.

Sessions: everything is written to /kaggle/working (kept by Kaggle as the notebook output). A later session
passes --prev: the folder of the earlier output if you attached it as an input (/kaggle/input/<notebook>), or
<user>/<notebook-slug> to download it. Results and the diffusion_sd folders are restored from it; a file
that already exists is never replaced. At the end of a session the image caches and the fine-tuned PanDerm
weights are deleted, so that the output holds neither.

This file sets NO protocol value. The settings are the defaults of config.py (protocol v2).
"""
import argparse
import glob
import os
import shutil
import sys
import time

import pipeline

W = "/kaggle/working"
N_GPUS = 2
SESSION_HOURS = 11.0                                        # the session ends before the limit of Kaggle (12 h)


def restore(prev, work, say=pipeline._print):
    """Copy results/ and the diffusion_sd folders of an earlier session into `work`. Files that exist stay as
    they are (a configuration record or result of this session is never replaced); lock files are left
    behind. Returns the number of files copied."""
    root = prev
    if not os.path.isdir(prev):
        import kagglehub
        root = kagglehub.notebook_output_download(prev)
    found = sorted(glob.glob(os.path.join(root, "**", "results"), recursive=True), key=len)
    if not found:
        raise SystemExit(f"--prev {prev}: no results/ folder in it. Pass the output of the earlier session of this "
                         f"notebook, or leave --prev out for the first session.")
    src = os.path.dirname(found[0])
    pairs = [(found[0], os.path.join(work, "results"))]
    pairs += [(p, os.path.join(work, "cache", os.path.basename(p)))
              for p in sorted(glob.glob(os.path.join(src, "cache", "diffusion_sd_fold*")))]
    n = 0
    for a, b in pairs:
        for cur, _, files in os.walk(a):
            for f in files:
                dst = os.path.join(b, os.path.relpath(cur, a), f)
                if f.endswith(".lock") or os.path.exists(dst):
                    continue                                # a lock belongs to a process of the earlier session
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(cur, f), dst)
                n += 1
    say(f"restored from {src}: {n} files", flush=True)
    return n


def clean_up(d, say=pipeline._print):
    """What must not stay in the notebook output: fine-tuned PanDerm weights (licence) and the image caches
    (rebuilt in a few minutes from the input datasets)."""
    pipeline.purge_panderm_weights(d.results, say)
    for f in glob.glob(os.path.join(d.cache, "**", "images_*.npy"), recursive=True):
        os.remove(f)
    for lock in glob.glob(os.path.join(d.cache, "diffusion_sd_fold*", "busy.lock")):
        os.remove(lock)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline.add_options(ap)
    ap.set_defaults(hours=SESSION_HOURS, num_workers=2)     # 4 CPU cores for two GPU processes
    ap.add_argument("--prev", default="", help="output of the earlier session: its folder under /kaggle/input, "
                                               "or <user>/<notebook-slug> to download it")
    ap.add_argument("--input-root", default="", help="where the input datasets are (default: datasets.json)")
    ap.add_argument("--work", default=W)
    for key in ("ham", "isic2019", "ph2", "derm7pt"):
        ap.add_argument(f"--{key}-dir", default="", help="only if the data set is not found by its name")
    a = ap.parse_args()
    t0 = time.time()                                        # the 11 h count from here: restoring and caches included
    if not a.stage:
        ap.error("--stage is required: one or more of " + " ".join(pipeline.STAGES))
    # 1. the data sets, before anything else: stop here if one is missing
    roots = pipeline.find_kaggle_datasets(a.input_root or None, dict(ham10000=a.ham_dir, isic2019=a.isic2019_dir,
                                                                    ph2=a.ph2_dir, derm7pt=a.derm7pt_dir))
    for key, root in roots.items():
        print(f"{key}: {root}", flush=True)
    d = pipeline.Dirs(roots["ham10000"], roots["isic2019"], roots["ph2"], roots["derm7pt"],
                      os.path.join(a.work, "cache"), os.path.join(a.work, "results"))
    # everything under the working folder is saved as the notebook output: the checkpoint may not lie there
    opts, proto = pipeline.options_from(a, N_GPUS, ckpt_forbidden=(a.work,))
    trains_panderm = "panderm" in proto.models and "--no-pretrained" not in opts.runner_args
    if trains_panderm and any(s in ("select", "full", "budget", "seeds") for s in a.stage):
        pipeline.resolve_panderm_ckpt(opts.panderm_ckpt, (d.results, a.work))      # stop now, not after hours
    if any(s != "analyze" for s in a.stage) and not a.dev_models:
        pipeline.require_gpus(N_GPUS)                       # two processes, one per T4
    if a.prev:
        restore(a.prev, a.work)
    outcomes = {}
    try:
        if any(s != "analyze" for s in a.stage):
            pipeline.note_startup(d, pipeline.ensure_caches(d)[2])
        outcomes = pipeline.run_stages(a.stage, d, opts, proto, t0=t0)
    finally:
        clean_up(d)
    code = pipeline.exit_code(outcomes)
    print({0: "All stages given are complete.", 3: "Not complete yet: save this session (Save Version) and start "
           "the next one with the same --stage and --prev pointing at this output.",
           1: "A stage failed or refused to start: read the messages above."}[code], flush=True)
    sys.exit(0 if code == 3 else code)                      # an unfinished stage is not an error of the notebook


if __name__ == "__main__":
    main()
