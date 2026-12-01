"""Record of what a process ran, and the hyper-parameters selected on validation data.

Every process writes its own <out-dir>/config_<hostname>_<pid>_<timestamp>.json, so several processes
that share an output folder (one per GPU or per fold) no longer overwrite each other's record.
"""
import glob
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time

from config import SELECTED_HPARAMS

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
# settings that may differ between the processes of one run without changing the protocol
PER_PROCESS = {"models", "budget_models", "strategies", "label_budget", "folds", "device", "num_workers", "data_dir",
               "isic2019_dir", "ph2_dir", "derm7pt_dir", "cache_dir", "out_dir", "lr_selection", "panderm_checkpoint",
               "lr", "focal_gamma", "ldam_max_margin"}


def git_commit(repo_dir=REPO_DIR):
    """(commit hash, dirty flag) of the code; ('unknown', None) outside a git checkout."""
    def git(*args):
        return subprocess.run(["git", "-C", repo_dir, *args], capture_output=True, text=True, timeout=30)
    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return os.environ.get("GIT_COMMIT", "unknown"), None
        dirty = git("status", "--porcelain", "--untracked-files=no")
        return head.stdout.strip(), bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return os.environ.get("GIT_COMMIT", "unknown"), None


def code_digest(repo_dir=REPO_DIR):
    """SHA-256 over the Python sources: identifies the code where no git checkout exists (e.g. Kaggle)."""
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(repo_dir, "*.py")) + glob.glob(os.path.join(repo_dir, "scripts", "*.py")))
    for p in files:
        h.update(os.path.basename(p).encode())
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def write_process_config(out_dir, cfg, extra=None):
    """Write this process's record and return its path."""
    os.makedirs(out_dir, exist_ok=True)
    commit, dirty = git_commit()
    host = re.sub(r"[^A-Za-z0-9.-]+", "-", socket.gethostname()) or "host"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rec = dict(git_commit=commit, git_dirty=dirty, code_sha256=code_digest(), models=list(cfg.models),
               budget_models=list(cfg.budget_models), strategies=list(cfg.strategies),
               label_budget=list(cfg.label_budget), folds=list(cfg.folds),
               hostname=socket.gethostname(), pid=os.getpid(), started_utc=stamp, argv=list(sys.argv),
               # the Derm7pt folder that is used: cfg.derm7pt_dir, else DERM7PT_DIR (as external.derm7pt_dir)
               derm7pt_dir=cfg.derm7pt_dir or os.environ.get("DERM7PT_DIR", ""),
               config=cfg.to_dict())
    rec.update(extra or {})
    path = os.path.join(out_dir, f"config_{host}_{os.getpid()}_{stamp}.json")
    with open(path, "x") as f:                      # "x": never replace another process's record
        json.dump(rec, f, indent=1)
    return path


def read_process_configs(out_dir):
    """All process records of a results folder, oldest first."""
    recs = []
    for p in sorted(glob.glob(os.path.join(out_dir, "config_*.json"))):
        r = json.load(open(p))
        r["_file"] = os.path.basename(p)
        recs.append(r)
    return sorted(recs, key=lambda r: (r.get("started_utc", ""), r["_file"]))


def process_config_table(recs):
    """Every process record as rows (record, setting, value): one block per process, each with what the
    process ran, its code version and every configuration setting. The source of Supplementary Table S6."""
    rows = []
    for r in recs:
        head = dict(git_commit=str(r.get("git_commit")) + (" (modified)" if r.get("git_dirty") else ""),
                    code_sha256=r.get("code_sha256"), hostname=r.get("hostname"), pid=r.get("pid"),
                    started_utc=r.get("started_utc"), argv=" ".join(map(str, r.get("argv", []))),
                    models=", ".join(r.get("models", [])), budget_models=", ".join(r.get("budget_models", [])),
                    strategies=", ".join(r.get("strategies", [])),
                    label_budget=", ".join(f"{b:g}" for b in r.get("label_budget", [])),
                    folds=", ".join(map(str, r.get("folds", []))))
        known = set(head) | {"git_dirty", "config", "_file"}
        head.update({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                     for k, v in r.items() if k not in known})          # pretrained, hparams, torch, gpu, ...
        for k, v in head.items():
            rows.append(dict(record=r.get("_file", ""), setting=k, value="" if v is None else str(v)))
        for k, v in r.get("config", {}).items():
            rows.append(dict(record=r.get("_file", ""), setting=f"config.{k}",
                             value=json.dumps(v) if isinstance(v, (dict, list)) else str(v)))
    return rows


def config_differences(recs):
    """Protocol settings (and code versions) that are not the same in every process record."""
    diff = {}
    keys = set().union(*[set(r.get("config", {})) for r in recs]) - PER_PROCESS if recs else set()
    for k in sorted(keys):
        vals = {json.dumps(r.get("config", {}).get(k), sort_keys=True) for r in recs}
        if len(vals) > 1:
            diff[k] = sorted(vals)
    for k in ("git_commit", "code_sha256", "pretrained"):
        vals = {json.dumps(r.get(k)) for r in recs}
        if len(vals) > 1:
            diff[k] = sorted(vals)
    for m in sorted(set().union(*[set(r.get("hparams", {})) for r in recs]) if recs else []):
        vals = {json.dumps(r["hparams"][m], sort_keys=True) for r in recs if m in r.get("hparams", {})}
        if len(vals) > 1:                              # one backbone trained with two sets of hyper-parameters
            diff[f"hparams.{m}"] = sorted(vals)
    return diff


# ---------------------------------------------------------------- selected hyper-parameters
def locked_update_json(path, update, timeout=600):
    """Read-modify-write of a JSON file under a lock file, for processes that share the file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lock, t0 = path + ".lock", time.time()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"{lock} is held by another process; remove it if that process is gone")
            time.sleep(0.5)
    try:
        data = json.load(open(path)) if os.path.exists(path) else {}
        data = update(data)
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
        return data
    finally:
        os.remove(lock)


def load_selection(path):
    """{model: {lr, focal_gamma, ldam_max_margin, ...}} from results/lr_selection.json ({} if absent)."""
    if not path or not os.path.exists(path):
        return {}
    return json.load(open(path)).get("selected", {})


def resolve_hparams(cfg, model, selection, explicit=(), require=True):
    """Hyper-parameters of one backbone: an explicit --set wins, then the selection file, then (only
    with require=False) the config default."""
    hp, missing = {}, []
    for k in SELECTED_HPARAMS:
        if k in explicit:
            hp[k] = getattr(cfg, k)
        elif k in selection.get(model, {}):
            hp[k] = type(getattr(cfg, k))(selection[model][k])
        else:
            hp[k] = getattr(cfg, k)
            missing.append(k)
    if missing and require:
        raise SystemExit(f"no selected {', '.join(missing)} for '{model}' in {cfg.lr_selection}. Run "
                         f"scripts/select_lr.py first (ANALYSIS_PLAN.md section 3), or pass --no-lr-selection "
                         f"to use the config defaults (smoke tests and sensitivity runs only).")
    return hp
