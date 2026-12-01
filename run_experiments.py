"""Run every (fold, model, condition). Resumable: finished runs are skipped.

    python scripts/select_lr.py --data-dir data/HAM10000                      # once: results/lr_selection.json
    python run_experiments.py --data-dir data/HAM10000 --isic2019-dir data/ISIC2019 --ph2-dir data/PH2 \
        --derm7pt-dir data/Derm7pt --out-dir results/main

Full-label conditions run for every model in --models; label-budget conditions only for --budget-models, once
per budget of --label-budget (default: the budgets of config.py).
Per run: <out-dir>/fold<k>/<model>/<run>.npz (test, validation and external probabilities) and .json (metrics,
history, timing, details). <run> is the condition for a full-label run (baseline.npz) and
<condition>_b<percent> for a label-budget run (al_bald_b10.npz = al_bald at the 10 % budget).
Per process: <out-dir>/config_<hostname>_<pid>_<timestamp>.json with the git commit, models, budget models,
strategies, label budgets, folds and every setting used.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from config import (Config, MODELS, STRATEGIES, FULL_STRATEGIES, AL_STRATEGIES, REQUIRES, SELECTED_HPARAMS,
                    budget_tag, run_name)
from data import load_metadata, build_cache, make_folds, fold_splits, save_splits
from diffusion_sd import GenerationIncomplete, diffusion_sd_augmentation_for_fold, sd_config_from
from models import require_weights
from runinfo import write_process_config, load_selection, resolve_hparams
import strategies as S


def add_common_args(ap, cfg):
    ap.add_argument("--data-dir", default=cfg.data_dir)
    ap.add_argument("--cache-dir", default=cfg.cache_dir)
    ap.add_argument("--models", nargs="+", default=cfg.models, choices=MODELS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any Config field")
    ap.add_argument("--lr-selection", default=cfg.lr_selection,
                    help="file written by scripts/select_lr.py (learning rate, focal gamma, LDAM margin per backbone)")


def apply_common_args(cfg, a):
    """Copy the shared arguments into cfg; returns the names given with --set."""
    cfg.data_dir, cfg.cache_dir, cfg.models = a.data_dir, a.cache_dir, a.models
    cfg.device, cfg.num_workers, cfg.lr_selection = a.device, a.num_workers, a.lr_selection
    explicit = []
    for kv in a.set:
        k, v = kv.split("=", 1)
        old = getattr(cfg, k)
        if isinstance(old, bool):
            new = v.lower() in ("1", "true", "yes")
        elif isinstance(old, list):                       # a list is given with commas: label_budget=0.1,0.25
            new = [type(old[0])(x) if old else x for x in v.split(",") if x]
        else:
            new = type(old)(v)
        setattr(cfg, k, new)
        explicit.append(k)
    if cfg.device == "cpu":
        cfg.amp = False
    return explicit


def parse():
    cfg = Config()
    ap = argparse.ArgumentParser()
    add_common_args(ap, cfg)
    ap.add_argument("--isic2019-dir", default=cfg.isic2019_dir)
    ap.add_argument("--ph2-dir", default=cfg.ph2_dir)
    ap.add_argument("--derm7pt-dir", default=cfg.derm7pt_dir,
                    help="Derm7pt folder (release_v0); without it the environment variable DERM7PT_DIR is used")
    ap.add_argument("--out-dir", default=cfg.out_dir)
    ap.add_argument("--budget-models", nargs="+", default=cfg.budget_models, choices=MODELS)
    ap.add_argument("--label-budget", nargs="+", type=float, default=cfg.label_budget, metavar="SHARE",
                    help="label budgets as shares of the training fold; every label-budget condition runs at each")
    ap.add_argument("--strategies", nargs="+", default=cfg.strategies, choices=STRATEGIES)
    ap.add_argument("--folds", nargs="+", type=int, default=cfg.folds)
    ap.add_argument("--no-lr-selection", action="store_true",
                    help="use the config defaults where the selection file has no value (smoke tests, sensitivity runs)")
    ap.add_argument("--no-quality", action="store_true", help="skip FID/KID/SSIM/LPIPS (smoke tests only)")
    ap.add_argument("--sd-set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override a field of diffusion_sd.SDConfig (the settings of the diffusion_sd condition)")
    ap.add_argument("--deadline-hours", type=float, default=0, help="do not START new runs after this many hours (0 = none)")
    ap.add_argument("--skip-cache-build", action="store_true", help="fail instead of building the image cache")
    a = ap.parse_args()
    cfg.isic2019_dir, cfg.ph2_dir, cfg.out_dir = a.isic2019_dir, a.ph2_dir, a.out_dir
    # the folder that is used goes into the configuration record: the option, else the environment variable
    cfg.derm7pt_dir = a.derm7pt_dir or os.environ.get("DERM7PT_DIR", "")
    cfg.budget_models, cfg.strategies, cfg.folds = a.budget_models, a.strategies, a.folds
    cfg.label_budget = list(a.label_budget)
    a.explicit = apply_common_args(cfg, a)
    for b in cfg.label_budget:
        budget_tag(b)                                     # stops here on a budget that has no run name
    a.sd = sd_config_from(a.sd_set)
    return cfg, a


T_START = time.time()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def run_order(strategies):
    """Command-line order, except that a condition runs after the one it starts from (config.REQUIRES)."""
    order = list(dict.fromkeys(strategies))
    for s in list(order):
        need = REQUIRES.get(s)
        if need in order and order.index(need) > order.index(s):
            order.remove(need)
            order.insert(order.index(s), need)
    return order


def planned_runs(strategies, budgets):
    """(run name, condition, budget) in run order: the full-label conditions first (budget None), then,
    budget by budget, the label-budget conditions. A label-budget condition runs once per budget and its run
    is named <condition>_b<percent>; within a budget a condition runs after the one it starts from."""
    order = run_order(strategies)
    runs = [(s, s, None) for s in order if s in FULL_STRATEGIES]
    for b in budgets:
        runs += [(run_name(s, b), s, b) for s in order if s not in FULL_STRATEGIES]
    return runs


def environment():
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def main():
    cfg, a = parse()
    require_weights(cfg.models, cfg, not a.no_pretrained)
    selection = load_selection(cfg.lr_selection)
    hparams = {m: resolve_hparams(cfg, m, selection, a.explicit, require=not a.no_lr_selection) for m in cfg.models}
    os.makedirs(cfg.out_dir, exist_ok=True)
    rec = write_process_config(cfg.out_dir, cfg, dict(pretrained=not a.no_pretrained, hparams=hparams,
                                                      lr_selection_used=bool(selection), sd_config=a.sd.to_dict(),
                                                      **environment()))
    print(f"configuration of this process: {rec}")
    for m, hp in hparams.items():
        print(f"  {m}: " + ", ".join(f"{k}={hp[k]:g}" for k in SELECTED_HPARAMS))
    seed_everything(cfg.run_seed)
    meta = load_metadata(cfg.data_dir)
    print(f"{len(meta)} images, {meta.lesion_id.nunique()} lesions; {meta.dx.value_counts().to_dict()}")
    images = build_cache(meta, cfg.cache_dir, cfg.image_size)
    from external import load_external
    external = load_external(cfg, set(meta.image_id))
    for name, (m, _) in external.items():
        cols = [c for c in ("image_id", "dx", "cluster_id") if c in m.columns]
        m[cols].to_csv(os.path.join(cfg.out_dir, f"external_{name}.csv"), index=False)
    folds = make_folds(meta, cfg.n_folds, cfg.seed)                 # splits never depend on train_seed
    meta.assign(fold=folds)[["image_id", "lesion_id", "dx", "fold"]].to_csv(os.path.join(cfg.out_dir, "folds.csv"),
                                                                           index=False)
    plan = planned_runs(cfg.strategies, cfg.label_budget)
    for k in cfg.folds:
        splits = fold_splits(meta, folds, k, cfg)
        save_splits(meta, splits, os.path.join(cfg.out_dir, "splits", f"fold{k}.json"))
        print(f"\n=== fold {k}: train {len(splits['train'])}  val {len(splits['val'])}  test {len(splits['test'])}")
        synth = {}
        for m in cfg.models:
            work = os.path.join(cfg.out_dir, f"fold{k}", m)
            os.makedirs(work, exist_ok=True)
            todo = [r for r in plan if r[2] is None or m in cfg.budget_models]
            for run, st, budget in todo:                      # run = st, or <st>_b<percent> at a label budget
                out = os.path.join(work, run)
                if a.deadline_hours and (time.time() - T_START) / 3600 > a.deadline_hours:
                    print(f"  deadline reached: not starting fold{k}/{m}/{run}", flush=True)
                    continue
                if os.path.exists(out + ".json"):
                    print(f"  skip fold{k}/{m}/{run} (done)")
                    continue
                seed_everything(cfg.run_seed + 10 * k)
                ctx = S.FoldContext(images, meta, splits, cfg, k, m, not a.no_pretrained, work, external, hparams[m])
                tag = f"[f{k} {m} {run}]"
                print(f"  run {tag}", flush=True)
                t0 = time.time()
                if st in S.SYNTH_STRATEGIES and st not in synth:
                    if st == "diffusion_sd":                  # Stable Diffusion + LoRA, resumable (diffusion_sd.py)
                        try:
                            synth[st] = diffusion_sd_augmentation_for_fold(
                                images, meta, splits, cfg, k, cfg.cache_dir, a.sd, compute_quality=not a.no_quality,
                                deadline=T_START + 3600 * a.deadline_hours if a.deadline_hours else None)
                        except GenerationIncomplete as e:
                            print(f"  {tag} postponed: {e}", flush=True)
                            continue
                    else:
                        if st == "dcgan":
                            from gan import gan_augmentation_for_fold as gen
                        else:
                            from diffusion import diffusion_augmentation_for_fold as gen
                        synth[st] = gen(images, meta, splits["train"], cfg, k, cfg.cache_dir,
                                        compute_quality=not a.no_quality)
                    json.dump(synth[st][2], open(os.path.join(cfg.out_dir, f"{st}_report_fold{k}.json"), "w"), indent=1)
                res = S.run(ctx, st, tag, synth.get(st), budget)
                test_idx, val_idx = splits["test"], splits["val"]
                arrays = dict(probs=res["probs"].astype(np.float32), y=meta.label.values[test_idx],
                              image_id=meta.image_id.values[test_idx], lesion_id=meta.lesion_id.values[test_idx],
                              val_probs=res["val_probs"].astype(np.float32), val_y=meta.label.values[val_idx])
                for name, p in res["external_probs"].items():
                    arrays[f"ext_{name}"] = p.astype(np.float32)
                np.savez_compressed(out + ".npz", **arrays)
                info = {kk: v for kk, v in res.items() if kk not in ("probs", "val_probs", "external_probs")}
                info.update(fold=k, model=m, strategy=run, condition=st, label_budget=budget,
                            wall_seconds=time.time() - t0, hparams=hparams[m],
                            train_seed=cfg.train_seed, config_file=os.path.basename(rec))
                json.dump(jsonable(info), open(out + ".json", "w"), indent=1)
                tm = res["test_metrics"]
                print(f"  done {tag}  acc {tm['accuracy']:.4f}  macroF1 {tm['macro_f1']:.4f}  mcc {tm['mcc']:.4f}", flush=True)
            # temporary checkpoints are removed once everything that needs them has finished
            needs = {"_baseline_state.pt": ["crt"]}
            for b in cfg.label_budget:
                needs[f"_sup_{budget_tag(b)}_state.pt"] = [run_name(s, b) for s in ("selftrain", "st_cwl")]
                needs[f"_al_init_{budget_tag(b)}_state.pt"] = [run_name(s, b) for s in AL_STRATEGIES]
            names = {r[0] for r in todo}
            for f, users in needs.items():
                p = os.path.join(work, f)
                if os.path.exists(p) and all(os.path.exists(os.path.join(work, s + ".json"))
                                             for s in users if s in names):
                    os.remove(p)
    print("\nAll runs finished. Next: python analyze.py --results", cfg.out_dir)


if __name__ == "__main__":
    main()
