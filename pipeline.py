"""The stages of protocol v2, in order, for any machine. kaggle_run.py (2 x T4) and run_all.sh (one GPU) both
call this file, so both run the same stages in the same order with the same rules.

    python pipeline.py --stage test   --ham-dir data/HAM10000 --isic2019-dir data/ISIC2019 --ph2-dir data/PH2 \
        --derm7pt-dir data/Derm7pt --panderm-ckpt /path/outside/the/repo/panderm_bb_data6_checkpoint-499.pth
    python pipeline.py --stage select diffusion full budget seeds sensitivity analyze   (same folder options)
    python pipeline.py --estimate     # no data, no GPU: GPU-hours per stage and results/stage_plan.json

Stages (STAGES, always in this order):
  test         GPU memory (scripts/check_gpu_memory.py), speed of every backbone and of diffusion_sd, then the
               GPU-hours per stage and the split into sessions (results/stage_plan.json)
  select       scripts/select_lr.py: learning rate, focal gamma, LDAM margin per backbone on fold 0
  diffusion    diffusion_sd.py: LoRA and synthetic images of every fold
  full         full-label conditions                     -> results/main
  budget       label-budget conditions at every budget   -> results/main
  seeds        baseline with the extra training seeds    -> results/seed_noise/seed<s>
  sensitivity  the alternative settings of ANALYSIS_PLAN.md section 8 -> results/sens/<setting>
  analyze      analyze.py, supplement.py, scripts/package_results.py

Rules, the same on every machine:
  - A stage is a list of runs (stage_runs). The runs of one backbone on one fold form a cell; a cell is never
    split, because its runs depend on each other (crt and posthoc_la on baseline, selftrain on sup, the
    active-learning runs on one starting model). The pending cells are divided over the GPU processes
    (slice_runs); every process gets its own cells, so no run is started twice.
  - Resumable: a run is finished when its run record and its result file exist and were written by the code
    that is running now (code fingerprint, below). Such a run is skipped. A finished run of other code is
    moved to <results>/stale/ (never deleted) and run again.
  - Code fingerprint: SHA-256 over the script a stage starts and every module of this repository it imports
    (code_fingerprint). analyze.py, this file or the README can change without a run becoming stale; train.py
    cannot. Every record holds the code_sha256 of runinfo.py; <results>/code_fingerprints.json maps it.
  - select before training: stages full, budget, seeds and sensitivity refuse to start unless
    results/lr_selection.json holds a current selection for every backbone they train (require_selection).
  - A process never writes another process's configuration record: run_experiments.py writes one
    config_<hostname>_<pid>_<timestamp>.json per process and this file writes none.
  - PanDerm (CC-BY-NC-ND): the checkpoint is read from the local path given with --panderm-ckpt or
    PANDERM_CKPT. It is never downloaded and never copied, and a path inside the results folder is refused.
    Fine-tuned PanDerm weights that a run keeps for a later run (_*_state.pt) are deleted when a stage ends.
  - This file passes no protocol value: the settings are the defaults of config.py. It passes folders, the
    number of data-loader workers, the PanDerm checkpoint, panderm_trainable_blocks (the outcome of the
    memory check), the training seed of the seed runs and the settings of the sensitivity runs.
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import compute
from config import (Config, DEFAULT_BUDGET_MODELS, DEFAULT_BUDGET_STRATEGIES, DEFAULT_FULL_STRATEGIES,
                    DEFAULT_MODELS, EXTRA_TRAIN_SEEDS, FOCAL_GAMMA_CANDIDATES, FULL_STRATEGIES, LDAM_MARGIN_CANDIDATES,
                    LR_CANDIDATES, REQUIRES, SELECTED_HPARAMS, run_name)
from runinfo import code_digest, locked_update_json

REPO = os.path.dirname(os.path.abspath(__file__))
STAGES = ["test", "select", "diffusion", "full", "budget", "seeds", "sensitivity", "analyze"]
RUN_STAGES = ["select", "diffusion", "full", "budget", "seeds", "sensitivity"]     # stages that are lists of runs
NEEDS_SELECTION = ("full", "budget", "seeds", "sensitivity")
ENTRY = {"select": "scripts/select_lr.py", "diffusion": "diffusion_sd.py", "full": "run_experiments.py",
         "budget": "run_experiments.py", "seeds": "run_experiments.py", "sensitivity": "run_experiments.py"}
# hyper-parameter, candidates, condition trained to judge it: the same list as scripts/select_lr.py (tested)
SELECT_STEPS = [("lr", LR_CANDIDATES, "baseline"), ("focal_gamma", FOCAL_GAMMA_CANDIDATES, "focal"),
                ("ldam_max_margin", LDAM_MARGIN_CANDIDATES, "ldam_drw")]
# ANALYSIS_PLAN.md section 8, the same values as run_sensitivity.sh (tested): setting, values, conditions, budget
SENSITIVITY_MODEL = "efficientnet_b0"
SENSITIVITY = [("st_threshold", ["0.80", "0.95"], ["sup", "selftrain"], "0.50"),
               ("synth_target_per_class", ["1000", "2500"], ["diffusion_sd"], None)]
WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".ckpt")
DATASETS_FILE = os.path.join(REPO, "datasets.json")
STAGE_LABELS = {"select": "Selection", "diffusion": "Diffusion (LoRA + sampling)", "full": "Full-label",
                "budget": "Label-budget", "seeds": "Seed noise", "sensitivity": "Sensitivity"}


def _print(*args, **kw):
    """print that is not held back when the output is a pipe (a notebook cell, tee)."""
    kw.setdefault("flush", True)
    print(*args, **kw)


# ======================================================================= what a stage runs
@dataclass(frozen=True)
class Run:
    stage: str
    group: str                 # "" | "seed1" | a sensitivity setting: the sub-folder of the stage's results
    model: str                 # "" for stage diffusion
    fold: int
    name: str                  # file name of the run: the condition, <condition>_b<percent>, or the candidate
    condition: str
    budget: Optional[float] = None

    @property
    def cell(self):
        return (self.stage, self.group, self.model, self.fold)


@dataclass
class Protocol:
    """What the stages run. The defaults are config.py; other values are for smoke tests only."""
    models: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    budget_models: List[str] = field(default_factory=lambda: list(DEFAULT_BUDGET_MODELS))
    folds: List[int] = field(default_factory=lambda: list(Config().folds))
    sensitivity_model: str = SENSITIVITY_MODEL


def with_dependents(strategies):
    """The conditions in their order, each directly followed by those that start from it (config.REQUIRES):
    baseline, crt, posthoc_la, cwl, ... The weights a run keeps for its dependents are then needed at once."""
    out = []
    for s in strategies:
        if s in out:
            continue
        out.append(s)
        out += [t for t in strategies if REQUIRES.get(t) == s and t not in out]
    return out


def full_order():
    return with_dependents(DEFAULT_FULL_STRATEGIES)


def stage_runs(stage, proto=None, cfg=None):
    """Every run of a stage, in the order one process would run them."""
    proto, cfg = proto or Protocol(), cfg or Config()
    runs = []
    if stage == "select":
        for m in proto.models:
            runs += [Run(stage, "", m, 0, f"{param}={v:g}", kind) for param, values, kind in SELECT_STEPS for v in values]
    elif stage == "diffusion":
        runs = [Run(stage, "", "", k, "diffusion_sd", "diffusion_sd") for k in proto.folds]
    elif stage == "full":
        runs = [Run(stage, "", m, k, s, s) for k in proto.folds for m in proto.models for s in full_order()]
    elif stage == "budget":
        runs = [Run(stage, "", m, k, run_name(s, b), s, b) for k in proto.folds for m in proto.budget_models
                for b in cfg.label_budget for s in with_dependents(DEFAULT_BUDGET_STRATEGIES)]
    elif stage == "seeds":
        runs = [Run(stage, f"seed{s}", m, k, "baseline", "baseline") for s in EXTRA_TRAIN_SEEDS
                for k in proto.folds for m in proto.models]
    elif stage == "sensitivity":
        for param, values, strategies, budget in SENSITIVITY:
            for v in values:
                for k in proto.folds:
                    for s in strategies:
                        b = float(budget) if s not in FULL_STRATEGIES else None
                        runs.append(Run(stage, f"{param}={v}", proto.sensitivity_model, k, run_name(s, b), s, b))
    else:
        raise ValueError(f"stage '{stage}' is not a list of runs")
    return runs


# ======================================================================= folders
@dataclass
class Dirs:
    ham: str = ""
    isic2019: str = ""
    ph2: str = ""
    derm7pt: str = ""
    cache: str = "cache"
    results: str = "results"

    @property
    def main(self):
        return os.path.join(self.results, "main")

    @property
    def selection(self):
        return os.path.join(self.results, "lr_selection.json")

    @property
    def selection_runs(self):                               # scripts/select_lr.py: <selection file>_runs
        return os.path.join(self.results, "lr_selection_runs")

    def out_dir(self, run):
        if run.stage == "seeds":
            return os.path.join(self.results, "seed_noise", run.group)
        if run.stage == "sensitivity":
            return os.path.join(self.results, "sens", run.group)
        return self.main

    def diffusion_fold(self, fold):
        return os.path.join(self.cache, f"diffusion_sd_fold{fold}")


def run_files(run, d):
    """(run record, result file) of a run."""
    if run.stage == "select":
        p = os.path.join(d.selection_runs, run.model, run.name + ".json")
        return p, p
    if run.stage == "diffusion":
        return os.path.join(d.diffusion_fold(run.fold), "ready.json"), os.path.join(d.diffusion_fold(run.fold), "manifest.json")
    stem = os.path.join(d.out_dir(run), f"fold{run.fold}", run.model, run.name)
    return stem + ".json", stem + ".npz"


# ======================================================================= code fingerprint
def _local_module(name, repo):
    for rel in (name + ".py", os.path.join("scripts", name + ".py")):
        if os.path.exists(os.path.join(repo, rel)):
            return rel.replace(os.sep, "/")
    return None


def code_closure(entry, repo=REPO):
    """The entry script and every module of this repository it imports, directly or through another one
    (imports inside functions included). Sorted relative paths."""
    seen, todo = set(), [entry.replace(os.sep, "/")]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        tree = ast.parse(open(os.path.join(repo, rel), encoding="utf-8").read())
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            for n in names:
                m = _local_module(n.split(".")[0], repo)
                if m and m not in seen:
                    todo.append(m)
    return sorted(seen)


def code_fingerprint(entry, repo=REPO):
    """SHA-256 over the code a stage can execute: the files of code_closure (line ends normalised)."""
    h = hashlib.sha256()
    for rel in code_closure(entry, repo):
        h.update(rel.encode())
        h.update(open(os.path.join(repo, rel), "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def current_fingerprints(repo=REPO):
    return {entry: code_fingerprint(entry, repo) for entry in sorted(set(ENTRY.values()))}


def register_fingerprints(results_dir, repo=REPO):
    """Note which fingerprints the code_sha256 of the running code stands for (every record of a process
    holds that code_sha256). Returns (the table of all code versions seen so far, the current fingerprints)."""
    current, sha = current_fingerprints(repo), code_digest(repo)
    table = locked_update_json(os.path.join(results_dir, "code_fingerprints.json"), lambda t: {**t, sha: current})
    return table, current


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def record_sha(run, d):
    """code_sha256 of the code that wrote the run record (None if it cannot be told)."""
    rec = _read_json(run_files(run, d)[0])
    if not isinstance(rec, dict):
        return None
    if run.stage in ("select", "diffusion"):
        return rec.get("code_sha256")
    cfg = _read_json(os.path.join(d.out_dir(run), str(rec.get("config_file", "")))) if rec.get("config_file") else None
    return cfg.get("code_sha256") if isinstance(cfg, dict) else None


def is_current(sha, entry, table, current):
    """Was a record with this code_sha256 written by the code that is running now?"""
    return sha is not None and table.get(sha, {}).get(entry, sha) == current[entry]


def run_state(run, d, table, current):
    """'done' (record and result exist, current code), 'stale' (a record of other code, or a record without
    its result), 'missing'."""
    record, result = run_files(run, d)
    if not os.path.exists(record):
        return "missing"
    if os.path.exists(result) and is_current(record_sha(run, d), ENTRY[run.stage], table, current):
        return "done"
    return "stale"


def sweep_stale(runs, d, table, current, say=_print):
    """Move every stale run out of the way, to <results>/stale/<time>/ (stage diffusion: the whole fold folder,
    to <cache>/stale/<time>/), so that it is run again. Nothing is deleted except the weights a stale cell kept
    for its later runs. Configuration records are not touched. Returns the stale runs."""
    stale = [r for r in runs if run_state(r, d, table, current) == "stale"]
    if not stale:
        return []
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for r in stale:
        if r.stage == "diffusion":
            src, root = d.diffusion_fold(r.fold), d.cache
            dst = os.path.join(root, "stale", stamp, os.path.basename(src))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
            continue
        for p in dict.fromkeys(run_files(r, d)):
            if os.path.exists(p):
                dst = os.path.join(d.results, "stale", stamp, os.path.relpath(p, d.results))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(p, dst)
        if r.stage != "select":                             # weights kept by runs of the other code
            for p in glob.glob(os.path.join(os.path.dirname(run_files(r, d)[0]), "_*_state.pt")):
                os.remove(p)
    where = os.path.join(d.cache if stale[0].stage == "diffusion" else d.results, "stale", stamp)
    say(f"  {len(stale)} finished run(s) of stage {stale[0].stage} were written by other code than the code running "
        f"now (or lack their result file). They were moved to {where} and are run again.")
    return stale


# ======================================================================= selection before training
def selection_state(d, models, table, current):
    """{backbone: 'done' | 'stale' | 'missing'} for the selected hyper-parameters in results/lr_selection.json."""
    data = _read_json(d.selection) or {}
    out = {}
    for m in models:
        sel = data.get("selected", {}).get(m, {})
        if not all(k in sel for k in SELECTED_HPARAMS):
            out[m] = "missing"
        else:
            sha = data.get("provenance", {}).get(m, {}).get("code_sha256")
            out[m] = "done" if is_current(sha, ENTRY["select"], table, current) else "stale"
    return out


def require_selection(stage, runs, d, table, current):
    """Stop unless stage select has finished for every backbone the stage trains."""
    if stage not in NEEDS_SELECTION:
        return
    state = selection_state(d, list(dict.fromkeys(r.model for r in runs)), table, current)
    bad = {m: s for m, s in state.items() if s != "done"}
    if bad:
        raise SelectionMissing(
            f"stage '{stage}' refuses to start: the hyper-parameter selection is not finished for "
            + ", ".join(f"{m} ({'made by other code' if s == 'stale' else 'no selection'})" for m, s in bad.items())
            + f". Run stage 'select' until it reports that it is complete ({d.selection}); no training of "
            f"stages {', '.join(NEEDS_SELECTION)} starts before that.")


class SelectionMissing(SystemExit):
    pass


# ======================================================================= PanDerm weights
def panderm_file():
    return json.load(open(DATASETS_FILE, encoding="utf-8"))["panderm"]["file"]


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:                                      # different drives
        return False


def resolve_panderm_ckpt(path, forbidden=()):
    """The local PanDerm checkpoint: --panderm-ckpt, else PANDERM_CKPT; a folder is searched for the file.
    Nothing is downloaded or copied. A path under one of `forbidden` (folders whose content is saved,
    committed or released) is refused."""
    name = panderm_file()
    how = (f"Pass the local path of '{name}' (PanDerm_Base) with --panderm-ckpt or the environment variable "
           f"PANDERM_CKPT. On Kaggle: upload the file as a PRIVATE dataset, attach it to the notebook and pass its "
           f"path under /kaggle/input. The weights are CC-BY-NC-ND: this code never downloads or copies them.")
    path = path or os.environ.get("PANDERM_CKPT", "")
    if not path:
        raise SystemExit(f"PanDerm checkpoint: no path given. {how}")
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, "**", name), recursive=True))
        if not found:
            raise SystemExit(f"PanDerm checkpoint: no '{name}' under {path}. {how}")
        path = found[0]
    if not os.path.isfile(path):
        raise SystemExit(f"PanDerm checkpoint: {path} does not exist. {how}")
    for root in forbidden:
        if root and _inside(path, root):
            raise SystemExit(f"PanDerm checkpoint: {path} lies inside {root}, whose content is saved or released. "
                             f"Keep the weights outside it. {how}")
    return os.path.abspath(path)


def purge_panderm_weights(results_dir, say=_print):
    """Delete every weight file under a 'panderm' folder of the results: the fine-tuned PanDerm weights a run
    kept for a later run of its cell. Without them that later run trains its starting model again."""
    removed = []
    for root, _, files in os.walk(results_dir):
        if "panderm" in os.path.normpath(root).split(os.sep):
            for f in files:
                if f.lower().endswith(WEIGHT_SUFFIXES):
                    os.remove(os.path.join(root, f))
                    removed.append(os.path.join(root, f))
    if removed:
        say(f"  removed {len(removed)} fine-tuned PanDerm weight file(s) from {results_dir} (CC-BY-NC-ND: they are "
            f"not kept); the runs that needed them train their starting model again")
    return removed


# ======================================================================= data sets
def load_datasets():
    return json.load(open(DATASETS_FILE, encoding="utf-8"))


def _find(root, rel, max_depth=6):
    """Folders under `root` (at most max_depth levels down) that hold the file `rel` (may contain a folder)."""
    rel = os.path.normpath(rel)
    hits, root = [], os.path.abspath(root)
    for cur, dirs, _ in os.walk(root):
        if cur[len(root):].count(os.sep) >= max_depth:
            dirs[:] = []
        if os.path.isfile(os.path.join(cur, rel)):
            hits.append(cur)
    return sorted(hits)


def _count_images(root, exts):
    exts = tuple("." + e.lower() for e in exts)
    return sum(1 for _, _, files in os.walk(root) for f in files if f.lower().endswith(exts))


def check_dataset(key, root, spec=None):
    """Stop with a message that names the data set, where it comes from and its layout if `root` does not hold it.
    Returns the folder the loaders are given."""
    spec = spec or load_datasets()["datasets"][key]
    need = (f"{spec['name']}: expected layout: " + "; ".join(spec["layout"]) + f". Kaggle dataset: {spec['kaggle']}. "
            f"Folder option: {spec['option']}. See datasets.json and README section 1.")
    if not root or not os.path.isdir(root):
        raise SystemExit(f"data set missing: {spec['name']}: folder '{root}' does not exist. {need}")
    markers = spec["marker"] if isinstance(spec["marker"], list) else [spec["marker"]]
    hits = [h for m in markers for h in _find(root, m)]
    if not hits:
        raise SystemExit(f"data set missing: no {' or '.join(markers)} under {root}. {need}")
    base = hits[0] if spec["root"] == "marker_dir" else root
    for extra in spec.get("also", []):
        if not _find(base, extra):
            raise SystemExit(f"data set incomplete: no {extra} under {base}. {need}")
    n = _count_images(base, spec["image_extensions"])
    if n < spec["min_images"]:
        raise SystemExit(f"data set incomplete: {n} image files ({', '.join(spec['image_extensions'])}) under {base}, "
                         f"at least {spec['min_images']} expected. {need}")
    return base


def find_kaggle_datasets(input_root=None, overrides=None, spec=None):
    """The four data sets among the Kaggle input datasets: {key: folder for the loaders}. Each is looked for
    under <input_root>/<dataset name> first, then anywhere under <input_root>. Stops, naming every missing set."""
    spec = spec or load_datasets()
    input_root = input_root or spec["kaggle_input_root"]
    out, problems = {}, []
    for key, s in spec["datasets"].items():
        try:
            if (overrides or {}).get(key):
                out[key] = check_dataset(key, overrides[key], s)
                continue
            mount = os.path.join(input_root, s["kaggle"].split("/")[-1])
            if not os.path.isdir(mount):                    # attached under another name: find its marker file
                markers = s["marker"] if isinstance(s["marker"], list) else [s["marker"]]
                tops = sorted({os.path.join(input_root, os.path.relpath(h, input_root).split(os.sep)[0])
                               for m in markers for h in _find(input_root, m)} if os.path.isdir(input_root) else [])
                if len(tops) != 1:
                    raise SystemExit(
                        f"data set missing: {s['name']}: " + (f"{mount} is not attached" if not tops else
                                                             f"found in several inputs ({', '.join(tops)})")
                        + f". Attach the Kaggle dataset {s['kaggle']} to the notebook (Add input), or pass "
                        f"{s['option']}. Expected layout: " + "; ".join(s["layout"]) + ".")
                mount = tops[0]
            out[key] = check_dataset(key, mount, s)
        except SystemExit as e:
            problems.append(str(e))
    if problems:
        raise SystemExit("\n".join(["Not every data set is in place:"] + ["  - " + p for p in problems]))
    return out


# ======================================================================= slices and commands
def slice_runs(pending, n_gpus, cost=None):
    """Divide pending runs over n_gpus processes. A cell (one backbone on one fold of one stage and group) is
    never split. The cells are handed out largest first, each to the process with the least work so far
    (`cost`: run -> hours; default 1 per run). Returns one list of runs per process, in run order."""
    cost = cost or (lambda r: 1.0)
    cells = {}
    for r in pending:
        cells.setdefault(r.cell, []).append(r)
    order = {c: i for i, c in enumerate(cells)}
    load, parts = [0.0] * n_gpus, [[] for _ in range(n_gpus)]
    for c in sorted(cells, key=lambda c: (-sum(cost(r) for r in cells[c]), order[c])):
        g = min(range(n_gpus), key=lambda i: (load[i], i))
        load[g] += sum(cost(r) for r in cells[c])
        parts[g].append(c)
    return [[r for c in sorted(p, key=order.get) for r in cells[c]] for p in parts]


@dataclass
class Job:
    """One process: the cells of one backbone (and group) that a slice holds."""
    stage: str
    group: str
    model: str
    folds: List[int]
    runs: List[Run]


def jobs_of(runs):
    """The runs of a slice as processes: one per (group, backbone), with the folds of its cells."""
    jobs = {}
    for r in runs:
        j = jobs.setdefault((r.group, r.model), Job(r.stage, r.group, r.model, [], []))
        j.runs.append(r)
        if r.fold not in j.folds:
            j.folds.append(r.fold)
    return list(jobs.values())


@dataclass
class Options:
    n_gpus: int = 1
    hours: float = 0.0                 # length of the session; 0 = no limit
    reserve_hours: float = 0.25        # kept free at the end of a session (analysis, saving)
    max_slack_hours: float = 2.0       # see deadline_for
    workers: int = 4                   # data-loader workers per process (machine setting)
    panderm_ckpt: str = ""
    panderm_blocks: Optional[int] = None    # None: the outcome of the memory check, 0 without one
    ckpt_forbidden: tuple = ()
    stagger_seconds: float = 20.0
    python: str = sys.executable
    # smoke tests only: a real run passes none of these
    runner_args: List[str] = field(default_factory=list)
    runner_set: List[str] = field(default_factory=list)
    sd_set: List[str] = field(default_factory=list)
    analyze_args: List[str] = field(default_factory=list)


def panderm_blocks(opts, d):
    """panderm_trainable_blocks for every command: the option, else the outcome of the memory check
    (results/gpu_memory.json, ANALYSIS_PLAN.md section 2), else 0."""
    if opts.panderm_blocks is not None:
        return opts.panderm_blocks
    mem = _read_json(os.path.join(d.results, "gpu_memory.json")) or {}
    return int(mem.get("panderm_trainable_blocks_decision") or 0)


def job_command(job, d, opts, deadline_hours=0.0, ckpt=""):
    """The command line of one process. No protocol value is passed (see the module text)."""
    py, common = opts.python, ["--cache-dir", d.cache, "--data-dir", d.ham]
    dl = ["--deadline-hours", f"{deadline_hours:.3f}"] if deadline_hours else []
    if job.stage == "diffusion":
        cmd = [py, os.path.join(REPO, "diffusion_sd.py"), *common, "--folds", *map(str, job.folds), *dl]
        if opts.runner_set:
            cmd += ["--set", *opts.runner_set]
        if "--no-quality" in opts.runner_args:
            cmd += ["--no-quality"]
        return cmd + (["--sd-set", *opts.sd_set] if opts.sd_set else [])
    sets = list(opts.runner_set)
    if ckpt and job.model == "panderm":
        sets.append(f"panderm_checkpoint={ckpt}")
    if panderm_blocks(opts, d):
        sets.append(f"panderm_trainable_blocks={panderm_blocks(opts, d)}")
    common += ["--models", job.model, "--lr-selection", d.selection, "--num-workers", str(opts.workers), *dl]
    flags = [a for a in opts.runner_args if a != "--no-quality"]
    if job.stage == "select":
        cmd = [py, os.path.join(REPO, "scripts", "select_lr.py"), *common, *flags]
        return cmd + (["--set", *sets] if sets else [])
    cmd = [py, os.path.join(REPO, "run_experiments.py"), *common, "--folds", *map(str, job.folds),
           "--out-dir", d.out_dir(job.runs[0]), *opts.runner_args]
    if opts.sd_set:
        cmd += ["--sd-set", *opts.sd_set]
    if job.stage in ("full", "budget", "seeds"):            # the external sets; the sensitivity runs have none
        cmd += ["--isic2019-dir", d.isic2019, "--ph2-dir", d.ph2, "--derm7pt-dir", d.derm7pt]
    if job.stage == "full":
        cmd += ["--strategies", *full_order()]
    elif job.stage == "budget":                             # at every budget of config.py
        cmd += ["--strategies", *with_dependents(DEFAULT_BUDGET_STRATEGIES), "--budget-models", job.model]
    elif job.stage == "seeds":
        cmd += ["--strategies", "baseline"]
        sets.append(f"train_seed={job.group[len('seed'):]}")
    elif job.stage == "sensitivity":
        _, _, strategies, budget = next(s for s in SENSITIVITY if job.group.startswith(s[0] + "="))
        cmd += ["--strategies", *strategies, "--budget-models", job.model]
        if budget:
            cmd += ["--label-budget", budget]
        sets.append(job.group)
    return cmd + (["--set", *sets] if sets else [])


def deadline_for(job, hours_left, cost, opts):
    """--deadline-hours of a process: the runner starts no run after it. A run that has started is not
    stopped by the runner, so the deadline lies before the end of the session by the length of the longest
    run of the process, at most max_slack_hours (a run that still does not finish is stopped with the session
    and run again in the next one). diffusion_sd.py stops by itself at its deadline and keeps what it has."""
    if job.stage == "diffusion":
        return hours_left
    return hours_left - min(opts.max_slack_hours, max((cost(r) for r in job.runs), default=0.0))


# ======================================================================= compute estimate and session plan
def run_cost(run, sizes=None, cfg=None, speeds=None, epoch_share=1.0):
    return compute.run_hours(run.stage, run.model, run.condition, run.budget, run.group, sizes, cfg, speeds, epoch_share)


def estimate(proto=None, cfg=None, sizes=None, speeds=None):
    """GPU-hours of every stage: all runs at their epoch cap ('max') and with the assumed share of the cap
    for the trainings that stop early ('typical')."""
    proto, cfg = proto or Protocol(), cfg or Config()
    sizes, speeds = sizes or compute.default_sizes(cfg), speeds or compute.ASSUMED_SPEEDS
    rows = []
    for stage in RUN_STAGES:
        runs = stage_runs(stage, proto, cfg)
        per_model = {}
        for r in runs:
            per_model[r.model or "diffusion_sd"] = per_model.get(r.model or "diffusion_sd", 0.0) + run_cost(r, sizes, cfg, speeds)
        row = dict(stage=stage, label=STAGE_LABELS[stage], runs=len(runs),
                   gpu_hours_max=sum(per_model.values()),
                   gpu_hours_typical=sum(run_cost(r, sizes, cfg, speeds, compute.TYPICAL_EPOCH_SHARE) for r in runs),
                   gpu_hours_max_per_backbone=per_model,
                   longest_run_hours=max(run_cost(r, sizes, cfg, speeds) for r in runs))
        if stage == "diffusion":
            w = compute.run_work("diffusion", "diffusion_sd", sizes=sizes, cfg=cfg)
            d = speeds["diffusion_sd"]
            row.update(lora_hours_per_fold=w["lora"] / d["train_steps_per_sec"] / 3600,
                       sampling_hours_per_fold=w["sample"] / d["sample_images_per_sec"] / 3600,
                       images_per_fold=w["sample"])
        rows.append(row)
    return rows


def plan_sessions(proto=None, cfg=None, sizes=None, speeds=None, n_gpus=2, hours=11.0, startup_hours=0.5,
                  opts=None, epoch_share=1.0, max_sessions=500):
    """Play the stages through, session by session, exactly as run_stages would: the same slices, the same
    deadlines. `hours` is the length of a session (0 = one session without a limit), `startup_hours` the time
    before the first process starts (restoring the earlier results, the image caches). Returns the sessions:
    which stages each works on, how many runs it finishes and how long it is busy."""
    proto, cfg = proto or Protocol(), cfg or Config()
    sizes, speeds = sizes or compute.default_sizes(cfg), speeds or compute.ASSUMED_SPEEDS
    opts = opts or Options()
    cost_full = lambda r: run_cost(r, sizes, cfg, speeds)                   # what the launcher plans with
    left = {r: run_cost(r, sizes, cfg, speeds, epoch_share) for s in RUN_STAGES for r in stage_runs(s, proto, cfg)}
    done = set()
    end = hours - opts.reserve_hours if hours else float("inf")
    generates = lambda r: compute.run_work(r.stage, r.condition, r.budget, r.group, sizes, cfg)["sample"] > 0
    sessions = []
    while len(done) < len(left) and len(sessions) < max_sessions:
        t, parts, progressed = startup_hours, [], False
        for stage in RUN_STAGES:
            pending = [r for r in stage_runs(stage, proto, cfg) if r not in done]
            if not pending:
                continue
            if stage in NEEDS_SELECTION and any(r not in done for r in stage_runs("select", proto, cfg)):
                break                                               # the guard: no training before the selection
            if t >= end:
                break
            ends, n_done = [], 0
            for part in slice_runs(pending, n_gpus, cost_full):
                tg = t
                for job in jobs_of(part):
                    # the runner starts no run after its deadline; the session stops what still runs at `end`
                    deadline = t + deadline_for(job, end - t, cost_full, opts) if hours else end
                    for r in job.runs:
                        if tg > deadline or tg >= end:
                            break
                        if stage == "diffusion":                    # stops at the deadline and keeps what it has
                            used = min(left[r], end - tg)
                        elif tg + left[r] <= end:
                            used = left[r]
                        elif generates(r):                          # the runner postpones it at its deadline;
                            used = max(0.0, deadline - tg)          # the images made so far are kept
                        else:                                       # stopped with the session, run again
                            tg = end
                            break
                        left[r] -= used
                        tg, progressed = tg + used, True
                        if left[r] <= 1e-9:
                            done.add(r)
                            n_done += 1
                ends.append(tg)
            parts.append(dict(stage=stage, runs_finished=n_done, runs_left=sum(r not in done for r in pending),
                              gpu_busy_hours=[round(e - t, 2) for e in ends]))
            t = max(ends)
            if parts[-1]["runs_left"]:                              # run_stages stops at a stage that is not complete
                break
        if not progressed:                                          # a run that fits no session: say so, do not loop
            break
        sessions.append(dict(session=len(sessions) + 1, stages=[p["stage"] for p in parts], parts=parts,
                             hours=round(t, 2)))
    if sessions:
        sessions[-1]["stages"].append("analyze")
    return sessions


def stage_plan(proto=None, cfg=None, sizes=None, speeds=None, n_gpus=2, hours=11.0, startup_hours=0.5, opts=None):
    """Everything the test stage prints, as one dict (results/stage_plan.json)."""
    proto, cfg = proto or Protocol(), cfg or Config()
    sizes, speeds = sizes or compute.default_sizes(cfg), speeds or compute.ASSUMED_SPEEDS
    rows = estimate(proto, cfg, sizes, speeds)
    sessions = plan_sessions(proto, cfg, sizes, speeds, n_gpus, hours, startup_hours, opts)
    typical = plan_sessions(proto, cfg, sizes, speeds, n_gpus, hours, startup_hours, opts, compute.TYPICAL_EPOCH_SHARE)
    return dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        measured_on=speeds["gpu"] if speeds["source"] == "measured" else None,
        speeds_source=speeds["source"], speeds=speeds, sizes=sizes,
        assumptions=dict(
            max="every training runs to its epoch cap (upper bound; the sessions are planned with it)",
            typical=f"trainings with early stopping run {compute.TYPICAL_EPOCH_SHARE:.0%} of their epoch cap "
                    f"(an assumption, not a measurement)",
            not_counted="quality checks of the synthetic images, start-up of each process, analyze.py"),
        stages=rows, total_gpu_hours_max=sum(r["gpu_hours_max"] for r in rows),
        total_gpu_hours_typical=sum(r["gpu_hours_typical"] for r in rows), total_runs=sum(r["runs"] for r in rows),
        session=dict(n_gpus=n_gpus, hours=hours, startup_hours=startup_hours,
                     reserve_hours=(opts or Options()).reserve_hours,
                     max_slack_hours=(opts or Options()).max_slack_hours),
        sessions=sessions, n_sessions_max=len(sessions), n_sessions_typical=len(typical))


def print_plan(plan, say=_print):
    src = plan["speeds_source"]
    head = f"measured on: {plan['measured_on']}" if plan["measured_on"] else \
        f"ESTIMATE, NOT MEASURED ({src}; GPU: {plan['speeds']['gpu']})"
    say(f"\n(a) GPU-hours per stage  [{head}]")
    say(f"    {'stage':<30}{'runs':>6}{'max':>9}{'typical':>9}   longest run")
    for r in plan["stages"]:
        say(f"    {r['label']:<30}{r['runs']:>6}{r['gpu_hours_max']:>9.1f}{r['gpu_hours_typical']:>9.1f}"
            f"   {r['longest_run_hours']:.1f} h")
    say(f"    {'Total':<30}{plan['total_runs']:>6}{plan['total_gpu_hours_max']:>9.1f}{plan['total_gpu_hours_typical']:>9.1f}")
    sd = next(r for r in plan["stages"] if r["stage"] == "diffusion")
    say(f"    diffusion_sd per fold: LoRA {sd['lora_hours_per_fold']:.1f} h + {sd['images_per_fold']:.0f} images "
        f"{sd['sampling_hours_per_fold']:.1f} h")
    say(f"    max: {plan['assumptions']['max']}")
    say(f"    typical: {plan['assumptions']['typical']}")
    say(f"    not counted: {plan['assumptions']['not_counted']}")
    s = plan["session"]
    limit = f"{s['hours']:g} h each" if s["hours"] else "no time limit"
    say(f"\n(b) Sessions on {s['n_gpus']} GPU(s), {limit} (planned with 'max'; {s['startup_hours']:g} h start-up, "
        f"{s['reserve_hours']:g} h kept free at the end): {plan['n_sessions_max']} sessions "
        f"(about {plan['n_sessions_typical']} if the trainings stop early as assumed)")
    for x in plan["sessions"]:
        what = "; ".join(f"{p['stage']}: {p['runs_finished']} runs" + (f", {p['runs_left']} left" if p["runs_left"] else "")
                         for p in x["parts"])
        say(f"    session {x['session']:>2}  --stage {' '.join(x['stages']):<34} {x['hours']:>5.1f} h   {what}")


# ======================================================================= running a stage
class Session:
    """The clock of one session and the processes it started."""

    def __init__(self, opts, t0=None):
        self.opts, self.t0, self.procs, self.lock = opts, t0 or time.time(), [], threading.Lock()

    def elapsed(self):
        return (time.time() - self.t0) / 3600

    def hours_left(self):
        """Hours in which runs may still be running (inf without a limit)."""
        return self.opts.hours - self.opts.reserve_hours - self.elapsed() if self.opts.hours else float("inf")

    def over(self):
        return bool(self.opts.hours) and self.hours_left() <= 0


def _worker(gpu, jobs, d, opts, session, cost, ckpt, results, say):
    log_dir = os.path.join(d.results, "logs")
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ)
    if opts.n_gpus > 1:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.pop("DERM7PT_DIR", None)                            # the folder is passed on the command line only
    for job in jobs:
        left = session.hours_left()
        deadline = deadline_for(job, left, cost, opts) if opts.hours else 0.0
        name = f"{job.stage}{'/' + job.group if job.group else ''} {job.model or 'diffusion_sd'} folds {job.folds}"
        if opts.hours and deadline <= 0.01:
            say(f"  [gpu{gpu}] not started (no time left in this session): {name}")
            results.append((job, "deadline"))
            continue
        cmd = job_command(job, d, opts, deadline, ckpt)
        log_path = os.path.join(log_dir, f"{job.stage}_gpu{gpu}.log")
        say(f"  [gpu{gpu}] start: {name}" + (f" (no new run after {deadline:.1f} h)" if opts.hours else "")
            + f"  log: {log_path}")
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n$ " + " ".join(cmd) + "\n")
            log.flush()
            p = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
            with session.lock:
                session.procs.append(p)
            while p.poll() is None:
                if session.over():                          # the session ends: stop the run, it is run again
                    p.terminate()
                    try:
                        p.wait(60)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    break
                time.sleep(2)
            code = p.wait()
        results.append((job, "stopped" if session.over() and code != 0 else code))
        if code != 0 and not session.over():
            tail = open(log_path, encoding="utf-8", errors="replace").read().splitlines()[-25:]
            say(f"  [gpu{gpu}] FAILED (exit code {code}): {name}\n" + "\n".join("      " + line for line in tail))


def pending_runs(stage, proto, cfg, d, table, current):
    """Runs of a stage that are not finished. Stage select: also the last candidate of a backbone whose
    candidates are finished but whose selection is not in the selection file, so that it is written."""
    runs = stage_runs(stage, proto, cfg)
    pending = [r for r in runs if run_state(r, d, table, current) != "done"]
    if stage == "select":
        state = selection_state(d, proto.models, table, current)
        for m in proto.models:
            if state[m] != "done" and not any(r.model == m for r in pending):
                pending.append([r for r in runs if r.model == m][-1])
    return pending


def run_stage(stage, d, opts, session, proto=None, cfg=None, sizes=None, say=_print):
    """Run what is left of a stage. Returns 'complete', 'incomplete' (the session ended first) or 'failed'."""
    proto, cfg = proto or Protocol(), cfg or Config()
    os.makedirs(d.results, exist_ok=True)
    table, current = register_fingerprints(d.results)
    runs = stage_runs(stage, proto, cfg)
    say(f"\n=== stage {stage}: {len(runs)} runs")
    require_selection(stage, runs, d, table, current)
    sweep_stale(runs, d, table, current, say)
    pending = pending_runs(stage, proto, cfg, d, table, current)
    if not pending:
        say("  complete: every run is finished with the current code")
        return "complete"
    ckpt = ""
    if any(r.model == "panderm" for r in pending) and "--no-pretrained" not in opts.runner_args:
        ckpt = resolve_panderm_ckpt(opts.panderm_ckpt, (d.results,) + tuple(opts.ckpt_forbidden))
    speeds = compute.load_speeds(d.results)
    sizes = sizes or _read_json(os.path.join(d.results, "fold_sizes.json"))
    cost = lambda r: run_cost(r, sizes, cfg, speeds)
    slices = [s for s in slice_runs(pending, opts.n_gpus, cost) if s]
    say(f"  {len(runs) - len(pending)} finished, {len(pending)} to run in {len(slices)} process(es); "
        f"run lengths from {speeds['source']} speeds")
    results, threads = [], []
    for g, part in enumerate(slices):
        th = threading.Thread(target=_worker, args=(g, jobs_of(part), d, opts, session, cost, ckpt, results, say))
        th.start()
        threads.append(th)
        if g + 1 < len(slices):
            time.sleep(opts.stagger_seconds)                # the processes do not write the shared files at once
    last = time.time()
    while any(th.is_alive() for th in threads):
        time.sleep(1)
        if time.time() - last > 600:
            last = time.time()
            done = sum(run_state(r, d, table, current) == "done" for r in runs)
            say(f"  [{time.strftime('%H:%M')}] stage {stage}: {done}/{len(runs)} runs finished", flush=True)
    purge_panderm_weights(d.results, say)
    table, current = register_fingerprints(d.results)       # again: the code may have been edited meanwhile
    left = pending_runs(stage, proto, cfg, d, table, current)
    failed = [j for j, code in results if isinstance(code, int) and code != 0]
    if failed:
        say(f"  stage {stage} FAILED in {len(failed)} process(es); {len(left)} runs are not finished (logs in "
            f"{os.path.join(d.results, 'logs')})")
        return "failed"
    if left:
        say(f"  stage {stage} is not complete: {len(left)} of {len(runs)} runs are left. Start the stage again"
            + (" in the next session." if opts.hours else "."))
        return "incomplete"
    say(f"  stage {stage} complete: {len(runs)} runs")
    return "complete"


def ensure_caches(d, say=_print):
    """Build the image caches once, in this process, before any GPU process starts. Returns (meta, external,
    seconds)."""
    from data import build_cache, load_metadata
    from external import load_external
    t = time.time()
    cfg = Config()
    cfg.cache_dir, cfg.isic2019_dir, cfg.ph2_dir, cfg.derm7pt_dir = d.cache, d.isic2019, d.ph2, d.derm7pt
    cfg.out_dir = d.main
    meta = load_metadata(d.ham)
    build_cache(meta, d.cache, cfg.image_size)
    env = os.environ.pop("DERM7PT_DIR", None)               # only the folder that was passed counts
    try:
        external = load_external(cfg, set(meta.image_id))
    finally:
        if env is not None:
            os.environ["DERM7PT_DIR"] = env
    say(f"image caches ready: HAM10000 {len(meta)} images, "
        + ", ".join(f"{k} {len(m)}" for k, (m, _) in external.items()) + f" ({time.time() - t:.0f} s)", flush=True)
    return meta, external, time.time() - t


def note_startup(d, seconds):
    """Keep the longest time the image caches took (results/startup.json): the session plan starts with it."""
    os.makedirs(d.results, exist_ok=True)
    path = os.path.join(d.results, "startup.json")
    old = (_read_json(path) or {}).get("startup_hours", 0.0)
    if seconds / 3600 > old:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(startup_hours=round(seconds / 3600, 3),
                           what="building the image caches, measured on this machine"), f, indent=1)


def stage_test(d, opts, session, proto=None, cfg=None, say=_print):
    """Memory check, speed measurements, then the GPU-hours per stage and the session plan."""
    proto, cfg = proto or Protocol(), cfg or Config()
    os.makedirs(d.results, exist_ok=True)
    say("\n=== stage test")
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    if cuda:
        say("  1. peak GPU memory of one training step (scripts/check_gpu_memory.py)")
        code = subprocess.run([opts.python, os.path.join(REPO, "scripts", "check_gpu_memory.py"),
                               "--out", os.path.join(d.results, "gpu_memory.json")], cwd=REPO).returncode
        say("  2. speed of every backbone and of diffusion_sd (compute.py)")
        code = code or subprocess.run(
            [opts.python, os.path.join(REPO, "compute.py"), "--data-dir", d.ham, "--cache-dir", d.cache,
             "--isic2019-dir", d.isic2019, "--ph2-dir", d.ph2, "--derm7pt-dir", d.derm7pt, "--results", d.results,
             "--num-workers", str(opts.workers), "--panderm-blocks", str(panderm_blocks(opts, d))], cwd=REPO).returncode
        if code:
            say("  stage test FAILED: see the messages above")
            return "failed"
    else:
        say("  no CUDA device: nothing is measured here. The numbers below use speeds that were measured earlier "
            "(if any) and assumed ones otherwise.")
    sizes = _read_json(os.path.join(d.results, "fold_sizes.json"))
    startup = (_read_json(os.path.join(d.results, "startup.json")) or {}).get("startup_hours", 0.5)
    plan = stage_plan(proto, cfg, sizes, compute.load_speeds(d.results), opts.n_gpus, opts.hours, startup, opts)
    with open(os.path.join(d.results, "stage_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1)
    print_plan(plan, say)
    say(f"\n  written: {os.path.join(d.results, 'stage_plan.json')}")
    return "complete"


def stage_analyze(d, opts, proto=None, cfg=None, say=_print):
    """analyze.py and supplement.py on what exists, then scripts/package_results.py if every stage is complete."""
    proto, cfg = proto or Protocol(), cfg or Config()
    say("\n=== stage analyze")
    if not glob.glob(os.path.join(d.main, "fold*", "*", "*.json")):
        say(f"  no finished run in {d.main}: nothing to analyse")
        return "incomplete"
    seeds, sens = os.path.join(d.results, "seed_noise"), os.path.join(d.results, "sens")
    cmd = [opts.python, os.path.join(REPO, "analyze.py"), "--results", d.main, "--cache-dir", d.cache,
           "--lr-selection", d.selection, *opts.analyze_args]
    cmd += (["--seed-noise", seeds] if os.path.isdir(seeds) else []) + (["--sensitivity", sens] if os.path.isdir(sens) else [])
    for c in (cmd, [opts.python, os.path.join(REPO, "supplement.py"), "--results", d.main]):
        if subprocess.run(c, cwd=REPO).returncode:
            say(f"  stage analyze FAILED: {' '.join(c[1:3])}")
            return "failed"
    table, current = register_fingerprints(d.results)
    left = {s: len(pending_runs(s, proto, cfg, d, table, current)) for s in RUN_STAGES}
    if any(left.values()):
        say("  the analysis above is of an unfinished protocol (runs left: "
            + ", ".join(f"{s} {n}" for s, n in left.items() if n) + "); results_release/ is not written yet")
        return "incomplete"
    out = os.path.join(os.path.dirname(os.path.abspath(d.results)), "results_release")
    code = subprocess.run([opts.python, os.path.join(REPO, "scripts", "package_results.py"), "--results", d.results,
                           "--out", out] + ([] if proto == Protocol() else ["--allow-incomplete"]),   # smoke tests
                          cwd=REPO).returncode
    return "failed" if code else "complete"


def run_stages(stages, d, opts, proto=None, cfg=None, say=_print, t0=None):
    """Run the given stages in the order of STAGES. Stops at the first stage that is not complete. Returns
    {stage: outcome}. t0: when the session started (time.time(); default now): the time limit counts from it,
    so that restoring earlier results and building the image caches are part of the session."""
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; the stages are: {' '.join(STAGES)}")
    session, out = Session(opts, t0), {}
    for stage in [s for s in STAGES if s in stages]:
        if session.over():
            say(f"\n=== stage {stage}: not started, the session has no time left")
            out[stage] = "incomplete"
            break
        try:
            if stage == "test":
                out[stage] = stage_test(d, opts, session, proto, cfg, say)
            elif stage == "analyze":
                out[stage] = stage_analyze(d, opts, proto, cfg, say)
            else:
                out[stage] = run_stage(stage, d, opts, session, proto, cfg, say=say)
        except SelectionMissing as e:
            say(f"\n{e}")
            out[stage] = "refused"
        if out[stage] != "complete":
            break
    say("\nstages: " + ", ".join(f"{s} {o}" for s, o in out.items()))
    return out


def require_gpus(n):
    """Stop unless this machine has n CUDA devices: without one the runner would train on the CPU, and a
    process bound to a GPU that does not exist would do the same."""
    try:
        import torch
        have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        have = 0
    if have < n:
        raise SystemExit(f"{n} GPU process(es) were asked for, but this machine has {have} CUDA device(s). "
                         + ("On Kaggle choose the accelerator 'GPU T4 x2'." if n > 1 else
                            "The stages need a GPU; `python pipeline.py --estimate` needs none."))


def exit_code(outcomes):
    """0: every stage complete. 3: a stage needs another session. 1: a stage failed or refused to start."""
    if any(o in ("failed", "refused") for o in outcomes.values()):
        return 1
    return 0 if all(o == "complete" for o in outcomes.values()) else 3


# ======================================================================= command line
def add_options(ap):
    ap.add_argument("--stage", nargs="+", default=[], metavar="STAGE", help="one or more of: " + " ".join(STAGES))
    ap.add_argument("--hours", type=float, default=0.0, help="length of the session in hours (0 = no limit)")
    ap.add_argument("--panderm-ckpt", default="", help="local path of the PanDerm_Base checkpoint (or PANDERM_CKPT); "
                                                       "never downloaded, never copied")
    ap.add_argument("--panderm-blocks", type=int, default=None, choices=range(0, 12), metavar="0..11",
                    help="panderm_trainable_blocks for every command (default: the outcome of the memory check)")
    ap.add_argument("--num-workers", type=int, default=None, help="data-loader workers per process")
    dev = ap.add_argument_group("smoke tests only (a real run passes none of these)")
    dev.add_argument("--dev-models", nargs="+", default=None)
    dev.add_argument("--dev-budget-models", nargs="+", default=None)
    dev.add_argument("--dev-folds", nargs="+", type=int, default=None)
    dev.add_argument("--dev-runner-args", nargs="*", default=[], metavar="FLAG", help="flags without the leading --")
    dev.add_argument("--dev-set", nargs="*", default=[], metavar="KEY=VALUE")
    dev.add_argument("--dev-sd-set", nargs="*", default=[], metavar="KEY=VALUE")
    dev.add_argument("--dev-analyze-args", nargs="*", default=[], metavar="ARG", help="e.g. bootstrap=200")


def options_from(a, n_gpus, ckpt_forbidden=()):
    workers = a.num_workers if a.num_workers is not None else max(2, min(4, (os.cpu_count() or 4) // max(1, n_gpus)))
    opts = Options(n_gpus=n_gpus, hours=a.hours, workers=workers, panderm_ckpt=a.panderm_ckpt,
                   panderm_blocks=a.panderm_blocks, ckpt_forbidden=tuple(ckpt_forbidden),
                   runner_args=["--" + x for x in a.dev_runner_args], runner_set=list(a.dev_set),
                   sd_set=list(a.dev_sd_set),
                   analyze_args=[y for x in a.dev_analyze_args for y in ("--" + x.split("=", 1)[0], x.split("=", 1)[1])])
    proto = Protocol()
    if a.dev_models:
        proto.models, proto.sensitivity_model = list(a.dev_models), a.dev_models[0]
        proto.budget_models = list(a.dev_budget_models or a.dev_models)
    if a.dev_folds:
        proto.folds = list(a.dev_folds)
    return opts, proto


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_options(ap)
    ap.add_argument("--ham-dir", default="data/HAM10000")
    ap.add_argument("--isic2019-dir", default="data/ISIC2019")
    ap.add_argument("--ph2-dir", default="data/PH2")
    ap.add_argument("--derm7pt-dir", default="data/Derm7pt")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--gpus", type=int, default=None, help="GPU processes that run at the same time (default 1)")
    ap.add_argument("--estimate", action="store_true",
                    help="no data, no GPU: print the GPU-hours per stage and the sessions (2 x T4, 11 h unless "
                         "--gpus / --hours say otherwise) and write <results>/stage_plan.json")
    a = ap.parse_args()
    t0 = time.time()
    d = Dirs(*map(os.path.abspath, (a.ham_dir, a.isic2019_dir, a.ph2_dir, a.derm7pt_dir, a.cache_dir, a.results)))
    opts, proto = options_from(a, a.gpus or 1, ckpt_forbidden=(os.path.join(os.path.dirname(os.path.abspath(a.results)),
                                                                       "results_release"),))
    if a.estimate:
        os.makedirs(d.results, exist_ok=True)
        plan = stage_plan(proto, None, _read_json(os.path.join(d.results, "fold_sizes.json")),
                          compute.load_speeds(d.results), a.gpus or 2, a.hours or 11.0 if not a.gpus else a.hours,
                          opts=opts)
        json.dump(plan, open(os.path.join(d.results, "stage_plan.json"), "w", encoding="utf-8"), indent=1)
        print_plan(plan)
        print(f"\nwritten: {os.path.join(d.results, 'stage_plan.json')}")
        return
    if not a.stage:
        ap.error("--stage is required (or --estimate)")
    if any(s != "analyze" for s in a.stage) and not a.dev_models:
        d.ham, d.isic2019 = check_dataset("ham10000", d.ham), check_dataset("isic2019", d.isic2019)
        d.ph2, d.derm7pt = check_dataset("ph2", d.ph2), check_dataset("derm7pt", d.derm7pt)
    if any(s in RUN_STAGES for s in a.stage) and not a.dev_models:
        require_gpus(opts.n_gpus)
    if any(s in RUN_STAGES or s == "test" for s in a.stage):
        note_startup(d, ensure_caches(d)[2])
    sys.exit(exit_code(run_stages(a.stage, d, opts, proto, t0=t0)))


if __name__ == "__main__":
    main()
