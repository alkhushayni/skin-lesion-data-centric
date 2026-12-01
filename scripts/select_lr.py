"""Hyper-parameter selection of protocol v2 (ANALYSIS_PLAN.md section 3). Run once before run_experiments.py.

    python scripts/select_lr.py --data-dir data/HAM10000 [--models efficientnet_b0 ...]

Per backbone, on fold 0 and by VALIDATION macro-F1 only (the test fold is never predicted here):
  1. learning rate in {1e-4, 3e-5, 1e-5}: baseline training;
  2. focal gamma in {1, 2} and LDAM largest margin in {0.3, 0.5}: at the selected learning rate.
The highest validation macro-F1 wins; an exact tie goes to the smaller value. The result is written to
results/lr_selection.json (selected values and the whole candidate table), which run_experiments.py
reads. Resumable: each finished candidate is kept in <out>_runs/. Processes for different backbones
may run at the same time; the file is updated under a lock.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config, LR_CANDIDATES, FOCAL_GAMMA_CANDIDATES, LDAM_MARGIN_CANDIDATES  # noqa: E402
from data import load_metadata, build_cache, make_folds, fold_splits                      # noqa: E402
from models import require_weights                                                        # noqa: E402
from run_experiments import add_common_args, apply_common_args, seed_everything, environment  # noqa: E402
from runinfo import PER_PROCESS, git_commit, code_digest, locked_update_json              # noqa: E402
import strategies as S                                                                    # noqa: E402

FOLD = 0
# (hyper-parameter, candidates, condition trained to judge it)
STAGES = [("lr", LR_CANDIDATES, "baseline"), ("focal_gamma", FOCAL_GAMMA_CANDIDATES, "focal"),
          ("ldam_max_margin", LDAM_MARGIN_CANDIDATES, "ldam_drw")]


def pick(rows):
    """Highest validation macro-F1; an exact tie goes to the smaller value."""
    return max(rows, key=lambda r: (r["val_macro_f1"], -r["value"]))["value"]


def main():
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, cfg)
    ap.add_argument("--deadline-hours", type=float, default=0, help="do not START a candidate after this many hours")
    a = ap.parse_args()
    apply_common_args(cfg, a)
    require_weights(cfg.models, cfg, not a.no_pretrained)
    out = cfg.lr_selection
    runs_dir = os.path.splitext(out)[0] + "_runs"
    t_start = time.time()

    meta = load_metadata(cfg.data_dir)
    images = build_cache(meta, cfg.cache_dir, cfg.image_size)
    folds = make_folds(meta, cfg.n_folds, cfg.seed)
    splits = fold_splits(meta, folds, FOLD, cfg)
    commit, dirty = git_commit()

    def candidate(model, param, value, kind, hp):
        """Validation macro-F1 of one candidate (cached)."""
        path = os.path.join(runs_dir, model, f"{param}={value:g}.json")
        settings = dict({k: v for k, v in cfg.to_dict().items() if k not in PER_PROCESS},
                        pretrained=not a.no_pretrained, **dict(hp, **{param: value}))
        if os.path.exists(path):
            row = json.load(open(path))
            if row.get("settings") != json.loads(json.dumps(settings)):
                raise SystemExit(f"{path} was produced with other settings; delete {runs_dir} (and {out}) to "
                                 f"select again with the current ones.")
            return row
        if a.deadline_hours and (time.time() - t_start) / 3600 > a.deadline_hours:
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        seed_everything(cfg.run_seed + 10 * FOLD)              # as the main run of fold 0
        ctx = S.FoldContext(images, meta, splits, cfg, FOLD, model, not a.no_pretrained,
                            os.path.dirname(path), hp=dict(hp, **{param: value}))
        tag = f"[select {model} {kind} {param}={value:g}]"
        print(f"  run {tag}", flush=True)
        _, hist, sec, _ = S.fit_full(ctx, tag, kind)           # trains and validates; no test prediction
        row = dict(value=value, val_macro_f1=hist["best_val_macro_f1"], best_epoch=hist["best_epoch"],
                   epochs_run=len(hist["epoch"]), train_seconds=sec, condition=kind, settings=settings,
                   code_sha256=code_digest())              # pipeline.py: is the candidate of the current code?
        json.dump(row, open(path, "w"), indent=1)
        return row

    for model in cfg.models:
        hp, table, done = {}, {}, True
        for param, values, kind in STAGES:
            rows = [candidate(model, param, v, kind, hp) for v in values]
            if any(r is None for r in rows):
                done = False
                break
            table[param] = rows
            if param == "lr":
                hp["lr"] = pick(rows)                           # the later stages train at the selected rate
        if not done:
            print(f"deadline reached: selection for {model} is not complete; rerun to continue", flush=True)
            continue
        selected = {param: pick(table[param]) for param, _, _ in STAGES}

        def update(data, model=model, selected=selected, table=table):
            data.setdefault("selected", {})[model] = selected
            data.setdefault("candidates", {})[model] = table
            data.setdefault("provenance", {})[model] = dict(
                fold=FOLD, criterion="validation macro-F1, ties to the smaller value", git_commit=commit,
                git_dirty=dirty, code_sha256=code_digest(), pretrained=not a.no_pretrained,
                written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), config=cfg.to_dict(), **environment())
            return data
        locked_update_json(out, update)
        print(f"{model}: " + ", ".join(f"{k}={v:g}" for k, v in selected.items()) + f"  -> {out}", flush=True)


if __name__ == "__main__":
    main()
