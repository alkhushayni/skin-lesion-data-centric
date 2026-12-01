"""Kaggle launcher (GPU T4 x2): downloads the datasets, builds the image caches once, then runs one
process per GPU in parallel and finally runs analyze.py.

    python kaggle_run.py --stage test      # data check, speed benchmark, GPU-memory check (PanDerm on a T4),
                                           # diffusion_sd timing with the estimated hours per fold
    python kaggle_run.py --stage select    # hyper-parameter selection on fold 0 (results/lr_selection.json)
    python kaggle_run.py --stage generate  # diffusion_sd: LoRA and synthetic images of every fold (several sessions)
    python kaggle_run.py --stage full      # full-label conditions
    python kaggle_run.py --stage budget    # label-budget conditions
    python kaggle_run.py --stage seeds     # baseline with the 3 extra training seeds (seed-noise floor)

Every stage is resumable: a later session passes --prev <user>/<notebook-slug> to restore the results of
the earlier one, and finished runs are skipped. A stage that does not finish in one 12 h session is simply
started again. Stage "generate" continues the LoRA from its checkpoint and generates only the images that
are missing; run it until every fold reports "ready", then run stage "full" (which would otherwise spend
its sessions on generating).

This file sets NO protocol value. The settings are the defaults of config.py (protocol v2); the only
--set passed here is the number of data-loader workers, plus --panderm-blocks if the memory check of
--stage test said that full fine-tuning of PanDerm does not fit (README 3.1).

Everything is written to /kaggle/working (kept by Kaggle as the notebook output).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

W = "/kaggle/working"
RES = os.path.join(W, "results")
OUT = os.path.join(RES, "main")
SEEDS = os.path.join(RES, "seed_noise")
SELECTION = os.path.join(RES, "lr_selection.json")
CACHE = os.path.join(W, "cache")
WORKERS = "num_workers=2"                                  # machine setting, not a protocol setting

FULL = ["baseline", "cwl", "focal", "oversample", "logit_adjusted_loss", "ldam_drw", "crt", "posthoc_la"]
BUDGET = ["sup50", "selftrain", "st_cwl", "fixmatch", "random", "al_lc", "al_entropy", "al_bald", "al_coreset", "al_cwl"]
# one entry per GPU: (models, strategies in run order)
STAGES = {
    # diffusion_sd reads the images made by stage "generate". If they are missing, GPU1 reaches the condition
    # first and produces them; GPU0 runs it last in each fold and waits (lock in diffusion_sd.py).
    "full": [(["efficientnet_b0", "dinov2_vitb14"], FULL + ["diffusion_sd"]),
             (["convnext_tiny", "panderm"], ["baseline", "diffusion_sd"] + FULL[1:])],
    "generate": [([], None), ([], None)],
    "budget": [(["efficientnet_b0", "panderm"], BUDGET), (["dinov2_vitb14"], BUDGET)],
    "seeds": [(["efficientnet_b0", "dinov2_vitb14"], ["baseline"]), (["convnext_tiny", "panderm"], ["baseline"])],
    "select": [(["efficientnet_b0", "dinov2_vitb14"], None), (["convnext_tiny", "panderm"], None)],
}
EXTRA_TRAIN_SEEDS = [1, 2, 3]
GENERATE_FOLDS = [[0, 2, 4], [1, 3]]                       # stage "generate": the folds of each GPU


def download(panderm):
    import kagglehub
    roots = {}
    for key, slug in (("ham", "kmader/skin-cancer-mnist-ham10000"), ("isic", "andrewmvd/isic-2019"),
                      ("ph2", "kliuiev/ph2databaseaddi")):
        t = time.time()
        roots[key] = kagglehub.dataset_download(slug)
        print(f"{slug} -> {roots[key]}  ({time.time() - t:.0f}s)", flush=True)
    # HAM10000 metadata may sit in a sub-folder
    meta = glob.glob(os.path.join(roots["ham"], "**", "HAM10000_metadata.csv"), recursive=True)[0]
    roots["ham"] = os.path.dirname(meta)
    isic_gt = glob.glob(os.path.join(roots["isic"], "**", "ISIC_2019_Training_GroundTruth.csv"), recursive=True)
    if isic_gt:
        roots["isic"] = os.path.dirname(isic_gt[0])
    # PanDerm_Base is not on Kaggle: attach your own (private) dataset holding the checkpoint file
    found = glob.glob(os.path.join(panderm, "**", "panderm_bb_data6_checkpoint-499.pth"), recursive=True) \
        if os.path.isdir(panderm) else ([panderm] if os.path.isfile(panderm) else [])
    roots["panderm"] = found[0] if found else ""
    print("PanDerm checkpoint:", roots["panderm"] or f"NOT FOUND under {panderm} (stages with 'panderm' will stop)", flush=True)
    json.dump(roots, open(os.path.join(W, "data_roots.json"), "w"), indent=1)
    return roots


def build_caches(roots):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import Config
    from data import load_metadata, build_cache
    from external import load_external
    cfg = Config()
    cfg.cache_dir, cfg.isic2019_dir, cfg.ph2_dir = CACHE, roots["isic"], roots["ph2"]
    t = time.time()
    meta = load_metadata(roots["ham"])
    build_cache(meta, CACHE, cfg.image_size)
    print(f"HAM10000 cache: {len(meta)} images, {meta.lesion_id.nunique()} lesions ({time.time() - t:.0f}s)", flush=True)
    ext = load_external(cfg, set(meta.image_id))
    return meta, ext


def settings(roots, blocks):
    s = [WORKERS]
    if roots["panderm"]:
        s.append(f"panderm_checkpoint={roots['panderm']}")
    if blocks:
        s.append(f"panderm_trainable_blocks={blocks}")
    return s


def cmd(roots, models, strategies, deadline, blocks, out=OUT, extra_set=()):
    return [sys.executable, "run_experiments.py", "--data-dir", roots["ham"], "--isic2019-dir", roots["isic"],
            "--ph2-dir", roots["ph2"], "--cache-dir", CACHE, "--out-dir", out, "--models", *models,
            "--budget-models", *models, "--strategies", *strategies, "--lr-selection", SELECTION,
            "--deadline-hours", str(deadline), "--set", *settings(roots, blocks), *extra_set]


def select_cmd(roots, models, deadline, blocks):
    return [sys.executable, os.path.join("scripts", "select_lr.py"), "--data-dir", roots["ham"], "--cache-dir", CACHE,
            "--models", *models, "--lr-selection", SELECTION, "--deadline-hours", str(deadline),
            "--set", *settings(roots, blocks)]


def generate_cmd(roots, folds, deadline):
    return [sys.executable, "diffusion_sd.py", "--data-dir", roots["ham"], "--cache-dir", CACHE,
            "--folds", *map(str, folds), "--deadline-hours", str(deadline)]


def benchmark_diffusion_sd(meta, cfg):
    """Measured LoRA training and sampling speed on this GPU, and the hours they imply per fold."""
    import tempfile
    import torch
    from data import make_folds, fold_splits
    from diffusion_sd import SDConfig, benchmark as sd_benchmark, estimate_hours, images_to_generate, training_fold_images
    sd = SDConfig()                                             # the settings of the condition, unchanged
    folds = make_folds(meta, cfg.n_folds, cfg.seed)
    n_images, first = [], None
    for k in range(cfg.n_folds):
        paths, labels, _, _ = training_fold_images(meta, fold_splits(meta, folds, k, cfg))
        n_images.append(sum(images_to_generate(labels, cfg.synth_target_per_class).values()))
        first = first or (paths[:256], labels[:256])            # training images of fold 0
    torch.cuda.empty_cache()
    r = sd_benchmark(*first, sd, "cuda", tempfile.mkdtemp())
    hours = [estimate_hours(n, sd, r["train_steps_per_sec"], r["sample_images_per_sec"]) for n in n_images]
    print(f"  diffusion_sd on {torch.cuda.get_device_name(0)}: LoRA training {r['train_steps_per_sec']:.2f} steps/s "
          f"(batch {sd.train_batch_size}, {sd.resolution} px, peak {r['train_peak_gb']:.1f} GB), sampling "
          f"{r['sample_images_per_sec']:.3f} images/s ({sd.sample_steps} steps, batch {sd.sample_batch_size}, "
          f"peak {r['sample_peak_gb']:.1f} GB)", flush=True)
    for k, (n, (ht, hs)) in enumerate(zip(n_images, hours)):
        print(f"    fold {k}: LoRA {sd.train_steps} steps ~{ht:.1f} h + {n} images ~{hs:.1f} h = ~{ht + hs:.1f} h", flush=True)
    total = sum(ht + hs for ht, hs in hours)
    print(f"    estimated: ~{total / len(hours):.1f} h per fold, ~{total:.1f} h for all {len(hours)} folds on one GPU "
          f"(~{total / 2:.1f} h of sessions with stage 'generate' on two GPUs), quality checks not included", flush=True)
    os.makedirs(RES, exist_ok=True)
    json.dump(dict(r, gpu=torch.cuda.get_device_name(0), images_per_fold=n_images, hours_per_fold=[sum(h) for h in hours],
                   hours_all_folds=total, sd_config=sd.to_dict()),
              open(os.path.join(RES, "diffusion_sd_benchmark.json"), "w"), indent=1)


def benchmark(roots):
    # first, in its own process and before this one touches the GPU: peak memory of one training step
    subprocess.run([sys.executable, os.path.join("scripts", "check_gpu_memory.py"),
                    "--out", os.path.join(RES, "gpu_memory.json")])
    import torch
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    sys.path.insert(0, ".")
    from config import Config, DEFAULT_MODELS
    from data import load_metadata, ImageSet, train_transform
    from models import build_model
    from train import make_loader, make_optimizer
    import numpy as np
    cfg = Config(); cfg.num_workers, cfg.device = 2, "cuda"      # batch size etc.: the protocol defaults
    meta = load_metadata(roots["ham"])
    imgs = np.load(os.path.join(CACHE, "images_224.npy"), mmap_mode="r")
    ds = ImageSet(imgs, np.arange(1600), meta.label.values[:1600], train_transform())
    for name in DEFAULT_MODELS:
        m = build_model(name, 7, False, cfg).cuda()             # speed does not depend on the weights
        opt = make_optimizer(m, cfg.lr, cfg)
        scaler = torch.amp.GradScaler("cuda")
        t, n = None, 0
        for i, (x, y) in enumerate(make_loader(ds, cfg, True)):
            if i == 5:
                torch.cuda.synchronize(); t = time.time(); n = 0
            x, y = x.cuda(), y.cuda()
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(m(x).float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            n += len(y)
        torch.cuda.synchronize()
        print(f"  {name}: {n / (time.time() - t):.0f} img/s training -> ~{7300 / (n / (time.time() - t)):.0f} s per epoch", flush=True)
        del m
    benchmark_diffusion_sd(meta, cfg)


def restore(prev):
    """Copy the results and diffusion samples of an earlier session of this notebook into place."""
    import kagglehub
    root = kagglehub.notebook_output_download(prev)
    src = glob.glob(os.path.join(root, "**", "results"), recursive=True)
    if src:
        shutil.copytree(src[0], RES, dirs_exist_ok=True)
        for d in glob.glob(os.path.join(os.path.dirname(src[0]), "cache", "diffusion*_fold*")):
            shutil.copytree(d, os.path.join(CACHE, os.path.basename(d)), dirs_exist_ok=True)
        for lock in glob.glob(os.path.join(CACHE, "diffusion*_fold*", "busy.lock")):   # its process ended with that session
            os.remove(lock)
    print("restored:", len(glob.glob(os.path.join(RES, "**", "fold*", "*", "*.json"), recursive=True)), "runs;",
          "selection file", "present" if os.path.exists(SELECTION) else "absent", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["test", *STAGES])
    ap.add_argument("--hours", type=float, default=10.5, help="no new runs start after this (Kaggle limit is 12 h)")
    ap.add_argument("--prev", default="", help="<user>/<notebook-slug> whose output holds the earlier sessions")
    ap.add_argument("--panderm", default="/kaggle/input", help="folder (or file) with the PanDerm_Base checkpoint")
    ap.add_argument("--panderm-blocks", type=int, default=0, choices=[0, 4],
                    help="4 only if the memory check of --stage test said that full fine-tuning does not fit")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    roots = download(a.panderm)
    build_caches(roots)
    if a.prev:
        restore(a.prev)
    if a.stage == "test":
        benchmark(roots)
        return
    procs = []
    for gpu, (models, strategies) in enumerate(STAGES[a.stage]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        if a.stage == "select":
            script = [select_cmd(roots, models, a.hours, a.panderm_blocks)]
        elif a.stage == "generate":
            script = [generate_cmd(roots, GENERATE_FOLDS[gpu], a.hours)]
        elif a.stage == "seeds":
            script = [cmd(roots, models, strategies, a.hours, a.panderm_blocks, out=os.path.join(SEEDS, f"seed{s}"),
                          extra_set=[f"train_seed={s}"]) for s in EXTRA_TRAIN_SEEDS]
        else:
            script = [cmd(roots, models, strategies, a.hours, a.panderm_blocks)]
        sh = os.path.join(W, f"gpu{gpu}_{a.stage}.sh")
        open(sh, "w").write("\n".join(" ".join(f"'{x}'" for x in c) for c in script) + "\n")
        log = open(os.path.join(W, f"log_{a.stage}_gpu{gpu}.txt"), "a")
        procs.append(subprocess.Popen(["bash", sh], env=env, stdout=log, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        done = len(glob.glob(os.path.join(RES, "**", "fold*", "*", "*.json"), recursive=True))
        print(f"[{time.strftime('%H:%M')}] finished runs: {done}", flush=True)
    print("exit codes:", [p.returncode for p in procs], flush=True)
    if a.stage != "generate" and glob.glob(os.path.join(OUT, "fold*", "*", "*.json")):
        subprocess.run([sys.executable, "analyze.py", "--results", OUT, "--cache-dir", CACHE, "--lr-selection", SELECTION]
                       + (["--seed-noise", SEEDS] if os.path.isdir(SEEDS) else []))
    for d in glob.glob(os.path.join(CACHE, "diffusion_fold*")):   # drop the large weights, keep samples
        for f in glob.glob(os.path.join(d, "unet_ema.pt")):
            os.remove(f)
    for f in glob.glob(os.path.join(CACHE, "**", "images_224.npy"), recursive=True):   # image caches are rebuilt
        os.remove(f)


if __name__ == "__main__":
    main()
