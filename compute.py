"""How much GPU time protocol v2 needs: a count of the work of every run, and the speeds that turn it into hours.

The work of a run is counted from config.py alone (epochs, label budgets, rounds, images of the fold):
  train    images that pass forward and backward through the backbone
  infer    images that pass forward only (validation after every epoch, test and external predictions,
           pseudo-labels, active-learning scores, classifier re-training on frozen features)
  lora     LoRA training steps of Stable Diffusion (diffusion_sd)
  sample   images generated with Stable Diffusion
Hours = train / (training images per second) + infer / (inference images per second)
        + lora / (steps per second) + sample / (generated images per second).

The speeds are MEASURED by `--stage test` on the GPU that will train (measure_backbones, measure_diffusion_sd).
Until that has run, ASSUMED_SPEEDS is used: guesses for a 16 GB T4 that were never measured. Every table made
from them says so.

Two totals are given. "max": every training runs to its epoch cap (an upper bound; the session plan uses it).
"typical": the trainings with early stopping (patience 8 under a 40- or 50-epoch cap) stop after
TYPICAL_EPOCH_SHARE of the cap. That share is an assumption, not a measurement.

Not counted: the quality checks of the synthetic images (FID, KID, SSIM, LPIPS), the image caches (the test
stage measures those), the start-up of each process, analyze.py (CPU).
"""
import json
import os
import time

from config import AL_STRATEGIES, CLASSES, Config, DEFAULT_MODELS, FULL_STRATEGIES

# images per class of HAM10000 (Tschandl et al. 2018): used for the sizes of a fold when no data is at hand
HAM_CLASS_COUNTS = {"akiec": 327, "bcc": 514, "bkl": 1099, "df": 115, "mel": 1113, "nv": 6705, "vasc": 142}
# external images that are predicted after every run: approximate until the test stage has loaded the sets
APPROX_EXTERNAL_IMAGES = {"isic2019": 14700, "ph2": 200, "derm7pt": 870}
TYPICAL_EPOCH_SHARE = 0.7        # assumption: share of the epoch cap an early-stopped training runs
# NOT MEASURED. Guesses for one 16 GB T4 (batch 16, mixed precision, 2 data-loader workers), replaced by the
# measurements of `--stage test`. The diffusion numbers are the middle of the range in README 3.2.
ASSUMED_SPEEDS = {
    "source": "assumed, not measured",
    "gpu": "Tesla T4 (assumed)",
    "backbones": {
        "efficientnet_b0": {"train_images_per_sec": 300.0, "infer_images_per_sec": 900.0},
        "convnext_tiny": {"train_images_per_sec": 120.0, "infer_images_per_sec": 360.0},
        "dinov2_vitb14": {"train_images_per_sec": 50.0, "infer_images_per_sec": 150.0},
        "panderm": {"train_images_per_sec": 50.0, "infer_images_per_sec": 175.0},
    },
    "diffusion_sd": {"train_steps_per_sec": 0.32, "sample_images_per_sec": 0.21},
}


# ---------------------------------------------------------------- sizes of a fold
def default_sizes(cfg=None, sd_train_steps=None):
    """Images of one fold, from the class counts of HAM10000 and the split shares of config.py."""
    cfg = cfg or Config()
    keep = (1 - 1 / cfg.n_folds) * (1 - cfg.val_fraction)          # share of a class that is training data
    per_class = {c: n * keep for c, n in HAM_CLASS_COUNTS.items()}
    n = sum(HAM_CLASS_COUNTS.values())
    n_test = n / cfg.n_folds
    return dict(source="HAM10000 class counts and the split shares of config.py (no data read)",
                n_train=sum(per_class.values()), n_val=(n - n_test) * cfg.val_fraction, n_test=n_test,
                n_external=float(sum(APPROX_EXTERNAL_IMAGES.values())), train_per_class=per_class,
                sd_train_steps=sd_train_steps if sd_train_steps is not None else _sd_train_steps())


def sizes_from_data(meta, cfg, external=None):
    """The same, counted on the real folds (mean over the folds) and the real external sets."""
    import numpy as np
    from data import make_folds, fold_splits
    folds = make_folds(meta, cfg.n_folds, cfg.seed)
    n_train, n_val, n_test, per_class = [], [], [], np.zeros(len(CLASSES))
    for k in range(cfg.n_folds):
        s = fold_splits(meta, folds, k, cfg)
        n_train.append(len(s["train"])); n_val.append(len(s["val"])); n_test.append(len(s["test"]))
        per_class += np.bincount(meta.label.values[s["train"]], minlength=len(CLASSES))
    return dict(source="counted on the folds of the data", n_train=float(np.mean(n_train)), n_val=float(np.mean(n_val)),
                n_test=float(np.mean(n_test)),
                n_external=float(sum(len(m) for m, _ in (external or {}).values())),
                train_per_class={c: float(per_class[i] / cfg.n_folds) for i, c in enumerate(CLASSES)},
                sd_train_steps=_sd_train_steps())


def _sd_train_steps():
    try:
        from diffusion_sd import SDConfig
        return SDConfig().train_steps
    except Exception:                                   # diffusers / torch missing: the protocol value
        return 4000


def synthetic_images(sizes, target):
    """Synthetic images one fold needs to bring every class to `target` training images."""
    return sum(max(0.0, target - n) for n in sizes["train_per_class"].values())


# ---------------------------------------------------------------- work of one run
def _work(train=0.0, infer=0.0, lora=0.0, sample=0.0):
    return dict(train=float(train), infer=float(infer), lora=float(lora), sample=float(sample))


def run_work(stage, condition, budget=None, group="", sizes=None, cfg=None, epoch_share=1.0):
    """Work of one run (see the module text). `epoch_share` scales the trainings that stop early (1 = the cap).

    stage: select | diffusion | full | budget | seeds | sensitivity. condition: the condition (config.py), for
    stage select the condition a candidate trains, for stage diffusion "diffusion_sd". group: for stage
    sensitivity the setting, e.g. "synth_target_per_class=2500"."""
    cfg = cfg or Config()
    sizes = sizes or default_sizes(cfg)
    n, v, t = sizes["n_train"], sizes["n_val"], sizes["n_test"]
    E = cfg.max_epochs * epoch_share
    # after the training: test and validation predictions, and the external sets where the stage passes them
    final = t + v + (sizes["n_external"] if stage in ("full", "budget", "seeds") else 0.0)
    if stage == "diffusion":
        return _work(lora=sizes["sd_train_steps"], sample=synthetic_images(sizes, cfg.synth_target_per_class))
    if stage == "select":                                       # trains and validates; predicts nothing else
        return _work(train=E * n, infer=E * v)
    if condition == "posthoc_la":
        return _work()
    if condition == "crt":                                      # frozen features: forward passes, no early stopping
        return _work(infer=cfg.crt_epochs * (n + v) + final)
    if condition in FULL_STRATEGIES:
        extra, sample = 0.0, 0.0
        if condition == "diffusion_sd":
            target = cfg.synth_target_per_class
            if stage == "sensitivity" and group.startswith("synth_target_per_class="):
                target = float(group.split("=", 1)[1])          # images beyond the main target are generated here
                sample = max(0.0, synthetic_images(sizes, target) - synthetic_images(sizes, cfg.synth_target_per_class))
            extra = synthetic_images(sizes, target)
        return _work(train=E * (n + extra), infer=E * v + final, sample=sample)
    if budget is None:
        raise ValueError(f"{condition}: a label-budget condition needs its budget")
    b = float(budget)
    if condition == "sup":
        return _work(train=E * b * n, infer=E * v + final)
    if condition in ("selftrain", "st_cwl"):                    # continues sup; at most all of the fold per iteration
        it, ep = cfg.st_iterations, cfg.st_epochs_per_round
        return _work(train=it * ep * n, infer=it * ((1 - b) * n + ep * v + t) + v + t + final)
    if condition in ("fixmatch", "fixmatch_da"):                # a step: 1 labelled + mu weak + mu strong batches
        ep = cfg.fixmatch_epochs * epoch_share
        return _work(train=ep * b * n * (1 + 2 * cfg.fixmatch_mu), infer=ep * v + final)
    if condition in AL_STRATEGIES:
        i, R, ep = cfg.al_initial_fraction(b), cfg.al_rounds, cfg.al_epochs_per_round
        labelled = [i + r * (b - i) / R for r in range(R + 1)]  # share of the fold labelled after round r
        train = ep * n * sum(labelled[1:])
        infer = R * (ep * v + t) + t + final
        pool = n * sum(1 - s for s in labelled[:-1])            # the pool that is scored before each round
        infer += {"random": 0.0, "al_bald": cfg.bald_mc_samples * pool, "al_coreset": R * n}.get(condition, pool)
        if condition == "random":                               # the starting model, shared by every criterion
            train, infer = train + E * i * n, infer + E * v
        return _work(train=train, infer=infer)
    raise ValueError(f"unknown condition '{condition}'")


def work_hours(work, model, speeds):
    """GPU-hours of a piece of work on the backbone `model` ("" for the diffusion stage)."""
    sec = 0.0
    if work["train"] or work["infer"]:
        s = speeds["backbones"].get(model) or min(speeds["backbones"].values(),      # unknown backbone: the slowest
                                                  key=lambda v: v["train_images_per_sec"])
        sec += work["train"] / s["train_images_per_sec"] + work["infer"] / s["infer_images_per_sec"]
    if work["lora"] or work["sample"]:
        d = speeds["diffusion_sd"]
        sec += work["lora"] / d["train_steps_per_sec"] + work["sample"] / d["sample_images_per_sec"]
    return sec / 3600


def run_hours(stage, model, condition, budget=None, group="", sizes=None, cfg=None, speeds=None, epoch_share=1.0):
    return work_hours(run_work(stage, condition, budget, group, sizes, cfg, epoch_share), model, speeds or ASSUMED_SPEEDS)


def merge_speeds(*parts):
    """ASSUMED_SPEEDS with the measured parts laid over it; `source` says which backbones are measured."""
    out = json.loads(json.dumps(ASSUMED_SPEEDS))
    measured = []
    for p in parts:
        for m, v in (p or {}).get("backbones", {}).items():
            out["backbones"][m] = dict(v)
            measured.append(m)
        if (p or {}).get("diffusion_sd"):
            out["diffusion_sd"] = dict(p["diffusion_sd"])
            measured.append("diffusion_sd")
        if (p or {}).get("gpu"):
            out["gpu"] = p["gpu"]
    wanted = set(DEFAULT_MODELS) | {"diffusion_sd"}
    if wanted <= set(measured):
        out["source"] = "measured"
    elif measured:
        out["source"] = "measured: " + ", ".join(sorted(set(measured))) + "; the rest assumed, not measured"
    return out


def load_speeds(results_dir):
    """The speeds the test stage wrote to <results>/backbone_benchmark.json and diffusion_sd_benchmark.json,
    ASSUMED_SPEEDS for what was not measured."""
    parts = []
    p = os.path.join(results_dir, "backbone_benchmark.json")
    if os.path.exists(p):
        parts.append(json.load(open(p)))
    p = os.path.join(results_dir, "diffusion_sd_benchmark.json")
    if os.path.exists(p):
        d = json.load(open(p))
        parts.append(dict(gpu=d.get("gpu"), diffusion_sd={k: d[k] for k in ("train_steps_per_sec", "sample_images_per_sec")}))
    return merge_speeds(*parts)


# ---------------------------------------------------------------- measurements (GPU; stage test)
def measure_backbones(images, labels, cfg, models=None, n_images=1600, warmup=5):
    """Training and inference images per second of every backbone on this GPU, with the data loader and the
    batch size of the protocol. Speed does not depend on the weights: the networks start random."""
    import numpy as np
    import torch
    from data import ImageSet, train_transform, eval_transform
    from models import build_model
    from train import make_loader, make_optimizer
    idx = np.arange(min(n_images, len(labels)))
    train_ds = ImageSet(images, idx, labels[idx], train_transform())
    eval_ds = ImageSet(images, idx, labels[idx], eval_transform())
    out = {}
    for name in models or DEFAULT_MODELS:
        m = build_model(name, len(CLASSES), False, cfg).cuda().train()
        opt = make_optimizer(m, cfg.lr, cfg)
        scaler = torch.amp.GradScaler("cuda")
        t = n = 0
        for i, (x, y) in enumerate(make_loader(train_ds, cfg, True)):
            if i == warmup:
                torch.cuda.synchronize(); t, n = time.time(), 0
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(m(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            n += len(y)
        torch.cuda.synchronize()
        train_ips = n / (time.time() - t)
        m.eval()
        with torch.no_grad():
            for i, (x, _) in enumerate(make_loader(eval_ds, cfg, False)):
                if i == warmup:
                    torch.cuda.synchronize(); t, n = time.time(), 0
                with torch.autocast("cuda"):
                    m(x.cuda(non_blocking=True))
                n += len(x)
        torch.cuda.synchronize()
        out[name] = dict(train_images_per_sec=train_ips, infer_images_per_sec=n / (time.time() - t))
        print(f"  {name}: {train_ips:.0f} images/s training, {out[name]['infer_images_per_sec']:.0f} images/s inference",
              flush=True)
        del m, opt
        torch.cuda.empty_cache()
    return dict(gpu=torch.cuda.get_device_name(0), batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                panderm_trainable_blocks=cfg.panderm_trainable_blocks, backbones=out)


def measure_diffusion_sd(meta, cfg, work_dir, n_images=256):
    """LoRA training steps per second and sampled images per second of diffusion_sd on this GPU (the settings
    of the condition, unchanged), and the peak memory of both."""
    import torch
    from data import make_folds, fold_splits
    from diffusion_sd import SDConfig, benchmark, training_fold_images
    sd = SDConfig()
    folds = make_folds(meta, cfg.n_folds, cfg.seed)
    paths, labels, _, _ = training_fold_images(meta, fold_splits(meta, folds, 0, cfg))
    torch.cuda.empty_cache()
    r = benchmark(paths[:n_images], labels[:n_images], sd, "cuda", work_dir)
    print(f"  diffusion_sd: LoRA training {r['train_steps_per_sec']:.2f} steps/s (batch {sd.train_batch_size}, "
          f"{sd.resolution} px, peak {r['train_peak_gb']:.1f} GB), sampling {r['sample_images_per_sec']:.3f} images/s "
          f"({sd.sample_steps} steps, batch {sd.sample_batch_size}, peak {r['sample_peak_gb']:.1f} GB)", flush=True)
    return dict(r, gpu=torch.cuda.get_device_name(0), sd_config=sd.to_dict())




# ---------------------------------------------------------------- command line (stage test, on the GPU)
def main():
    """Measure the speeds on this GPU and count the images of the folds. Writes, in --results:
    backbone_benchmark.json, diffusion_sd_benchmark.json, fold_sizes.json."""
    import argparse
    import tempfile
    import torch
    from data import load_metadata, build_cache
    from external import load_external
    cfg = Config()
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--data-dir", default=cfg.data_dir)
    ap.add_argument("--isic2019-dir", default="")
    ap.add_argument("--ph2-dir", default="")
    ap.add_argument("--derm7pt-dir", default="")
    ap.add_argument("--cache-dir", default=cfg.cache_dir)
    ap.add_argument("--results", default="results")
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--panderm-blocks", type=int, default=0)
    ap.add_argument("--skip-diffusion", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: the speeds must be measured on the GPU that will train")
    cfg.data_dir, cfg.cache_dir, cfg.device, cfg.num_workers = a.data_dir, a.cache_dir, "cuda", a.num_workers
    cfg.isic2019_dir, cfg.ph2_dir, cfg.derm7pt_dir = a.isic2019_dir, a.ph2_dir, a.derm7pt_dir
    cfg.panderm_trainable_blocks, cfg.out_dir = a.panderm_blocks, os.path.join(a.results, "main")
    os.makedirs(a.results, exist_ok=True)
    meta = load_metadata(cfg.data_dir)
    images = build_cache(meta, cfg.cache_dir, cfg.image_size)
    os.environ.pop("DERM7PT_DIR", None)                         # only the folder that was passed counts
    external = load_external(cfg, set(meta.image_id))
    write = lambda name, obj: json.dump(obj, open(os.path.join(a.results, name), "w", encoding="utf-8"), indent=1)
    write("fold_sizes.json", sizes_from_data(meta, cfg, external))
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    write("backbone_benchmark.json", measure_backbones(images, meta.label.values, cfg))
    if not a.skip_diffusion:
        write("diffusion_sd_benchmark.json", measure_diffusion_sd(meta, cfg, tempfile.mkdtemp()))


if __name__ == "__main__":
    main()
