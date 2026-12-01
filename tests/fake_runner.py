"""Stands in for run_experiments.py in tests/test_pipeline.py. It reads the real command line with the real
parser and then, for every run the real runner would do, writes what the real runner writes: its own
configuration record, a result file and a run record (and, for a baseline, the weights kept for crt). Nothing
is trained. Every run it starts is noted in <out-dir>/started_<pid>.log with the process id."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_experiments import parse, planned_runs    # noqa: E402
from runinfo import write_process_config           # noqa: E402

cfg, a = parse()
os.makedirs(cfg.out_dir, exist_ok=True)
rec = write_process_config(cfg.out_dir, cfg)
for k in cfg.folds:
    for m in cfg.models:
        work = os.path.join(cfg.out_dir, f"fold{k}", m)
        os.makedirs(work, exist_ok=True)
        for run, st, budget in planned_runs(cfg.strategies, cfg.label_budget):
            if budget is not None and m not in cfg.budget_models:
                continue
            out = os.path.join(work, run)
            if os.path.exists(out + ".json"):
                continue
            # one file per process: two processes appending to one file at the same moment can lose lines
            with open(os.path.join(cfg.out_dir, f"started_{os.getpid()}.log"), "a") as f:
                f.write(f"{os.getpid()} fold{k}/{m}/{run}\n")
            np.savez(out + ".npz", probs=np.zeros(1, np.float32))
            if st == "baseline":
                open(os.path.join(work, "_baseline_state.pt"), "wb").write(b"weights")
            json.dump(dict(fold=k, model=m, strategy=run, condition=st, label_budget=budget, train_seed=cfg.train_seed,
                           config_file=os.path.basename(rec)), open(out + ".json", "w"))
