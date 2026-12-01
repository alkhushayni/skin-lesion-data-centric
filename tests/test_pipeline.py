"""pipeline.py: the stages, the slices of the GPU processes, resuming by code fingerprint, selection before
training, the PanDerm rules, the data-set check, the compute estimate and the session plan. No GPU, no data."""
import glob
import json
import os
import re
import shutil
import sys

import numpy as np
import pytest

import compute
import pipeline
from config import (Config, DEFAULT_BUDGET_MODELS, DEFAULT_BUDGET_STRATEGIES, DEFAULT_FULL_STRATEGIES,
                    DEFAULT_LABEL_BUDGETS, DEFAULT_MODELS, EXTRA_TRAIN_SEEDS, REQUIRES, SELECTED_HPARAMS)
from pipeline import Dirs, Options, Protocol

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
read = lambda name: open(os.path.join(ROOT, name), encoding="utf-8").read()
COUNTS = dict(select=28, diffusion=5, full=180, budget=315, seeds=60, sensitivity=30)


@pytest.fixture
def d(tmp_path):
    return Dirs("ham", "isic", "ph2", "d7", str(tmp_path / "cache"), str(tmp_path / "results"))


def fingerprints(d):
    return pipeline.register_fingerprints(d.results)


def finish(run, d, sha=None, result=True):
    """Write what a finished run leaves: its run record, its result file and, for a runner stage, the
    configuration record of the process that ran it. sha: the code_sha256 of that process (default: this code)."""
    sha = sha or pipeline.code_digest(pipeline.REPO)
    record, res = pipeline.run_files(run, d)
    os.makedirs(os.path.dirname(record), exist_ok=True)
    if run.stage == "select":
        json.dump(dict(value=1.0, val_macro_f1=0.5, code_sha256=sha), open(record, "w"))
    elif run.stage == "diffusion":
        json.dump(dict(fold=run.fold, code_sha256=sha), open(record, "w"))
        if result:
            json.dump({}, open(res, "w"))
    else:
        name = f"config_host_{sha[:8]}_20261201T000000Z.json"
        os.makedirs(d.out_dir(run), exist_ok=True)
        json.dump(dict(code_sha256=sha, pid=1), open(os.path.join(d.out_dir(run), name), "w"))
        json.dump(dict(fold=run.fold, model=run.model, strategy=run.name, config_file=name), open(record, "w"))
        if result:
            np.savez(res, probs=np.zeros(1))


def write_selection(d, models, sha=None):
    sha = sha or pipeline.code_digest(pipeline.REPO)
    os.makedirs(d.results, exist_ok=True)
    json.dump(dict(selected={m: {k: 1.0 for k in SELECTED_HPARAMS} for m in models},
                   provenance={m: dict(code_sha256=sha) for m in models}), open(d.selection, "w"))


# ---------------------------------------------------------------- the stages and their runs
def test_stage_runs_are_the_protocol():
    cfg = Config()
    for stage, n in COUNTS.items():
        runs = pipeline.stage_runs(stage)
        assert len(runs) == n and len(set(runs)) == n, stage
    assert pipeline.STAGES == ["test", "select", "diffusion", "full", "budget", "seeds", "sensitivity", "analyze"]
    assert COUNTS["full"] == len(DEFAULT_MODELS) * len(DEFAULT_FULL_STRATEGIES) * cfg.n_folds
    assert COUNTS["budget"] == (len(DEFAULT_BUDGET_MODELS) * len(DEFAULT_BUDGET_STRATEGIES) * len(DEFAULT_LABEL_BUDGETS)
                                * cfg.n_folds)
    assert COUNTS["seeds"] == len(DEFAULT_MODELS) * len(EXTRA_TRAIN_SEEDS) * cfg.n_folds
    assert {r.model for r in pipeline.stage_runs("budget")} == set(DEFAULT_BUDGET_MODELS)
    assert {r.name for r in pipeline.stage_runs("budget") if r.condition == "al_bald"} == {"al_bald_b10", "al_bald_b25", "al_bald_b50"}
    assert {r.model for r in pipeline.stage_runs("sensitivity")} == {"efficientnet_b0"}
    # a condition directly follows the one it starts from, so the weights it needs are used at once
    order = pipeline.full_order()
    assert sorted(order) == sorted(DEFAULT_FULL_STRATEGIES) and order[:3] == ["baseline", "crt", "posthoc_la"]
    for s, need in REQUIRES.items():
        if s in order:
            assert order.index(need) < order.index(s)


def test_selection_steps_and_sensitivity_values_match_their_scripts():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import select_lr
    assert pipeline.SELECT_STEPS == select_lr.STAGES
    sens = read("run_sensitivity.sh")
    for param, values, strategies, budget in pipeline.SENSITIVITY:
        assert f"for v in {' '.join(values)}; do" in sens and f"{param}=$v" in sens, param
        assert f"--strategies {' '.join(strategies)}" in sens
        if budget:
            assert f"--label-budget {budget}" in sens
    assert f"--models {pipeline.SENSITIVITY_MODEL}" in sens
    plan = read("ANALYSIS_PLAN.md").split("## 8. Sensitivity analyses")[1].split("## 9.")[0]
    assert "0.80 and 0.95" in plan and "1000\nand 2500" in plan and f"`{pipeline.SENSITIVITY_MODEL}`" in plan


def test_launchers_pass_no_protocol_value():
    """The only settings a launcher puts on a command line: machine settings, the PanDerm checkpoint and
    blocks, the training seed of the seed runs, and the sensitivity settings of the analysis plan."""
    for name in ("pipeline.py", "kaggle_run.py"):
        src = read(name)
        passed = (set(re.findall(r'f?"(\w+)=\{', src)) | set(re.findall(r'"(\w+)=[\w.]+"', src))) & set(Config().to_dict())
        assert passed <= {"panderm_checkpoint", "panderm_trainable_blocks", "train_seed"}, (name, passed)
        assert "dataset_download" not in src and "hf_hub_download" not in src       # nothing is downloaded here
    assert "kagglehub.notebook_output_download" in read("kaggle_run.py")            # only the earlier output, on request
    sh = read("run_all.sh")
    assert "--set" not in sh and re.search(r'STAGES="([\w ]+)"', sh).group(1).split() == pipeline.STAGES


# ---------------------------------------------------------------- slices: every run once, no overlap
@pytest.mark.parametrize("stage", pipeline.RUN_STAGES)
def test_two_gpu_slices_cover_every_run_exactly_once(stage):
    runs = pipeline.stage_runs(stage)
    cost = lambda r: pipeline.run_cost(r)
    a, b = pipeline.slice_runs(runs, 2, cost)
    assert not set(a) & set(b), "a run is in the slices of both GPU processes"
    assert sorted(a + b, key=runs.index) == runs and len(a) + len(b) == COUNTS[stage]
    assert a and b
    assert not {r.cell for r in a} & {r.cell for r in b}, "a cell is split over the two processes"
    # balanced: no process has more than its fair share plus one cell
    load = [sum(map(cost, part)) for part in (a, b)]
    largest_cell = max(sum(cost(r) for r in runs if r.cell == c) for c in {r.cell for r in runs})
    assert abs(load[0] - load[1]) <= largest_cell + 1e-9
    # deterministic
    assert pipeline.slice_runs(runs, 2, cost) == [a, b]


def test_slices_of_the_pending_runs_only(d):
    runs = pipeline.stage_runs("full")
    for r in runs[:40]:
        finish(r, d)
    table, current = fingerprints(d)
    pending = pipeline.pending_runs("full", Protocol(), Config(), d, table, current)
    assert pending == runs[40:]
    parts = pipeline.slice_runs(pending, 2)
    assert sorted(parts[0] + parts[1], key=runs.index) == pending and not set(parts[0]) & set(parts[1])
    one = pipeline.slice_runs(pending, 1)
    assert one == [pending]


def executed_by(cmd, monkeypatch):
    """The runs the real runner would do for a command line of stage full / budget / seeds / sensitivity:
    (output folder, fold, backbone, run name), read with the real argument parser."""
    import run_experiments
    assert os.path.basename(cmd[1]) == "run_experiments.py"
    monkeypatch.setattr(sys, "argv", cmd[1:])
    cfg, a = run_experiments.parse()
    out = []
    for k in cfg.folds:
        for m in cfg.models:
            for run, st, budget in run_experiments.planned_runs(cfg.strategies, cfg.label_budget):
                if budget is None or m in cfg.budget_models:
                    out.append((os.path.normpath(cfg.out_dir), k, m, run))
    return out, cfg, a


@pytest.mark.parametrize("stage", ["full", "budget", "seeds", "sensitivity"])
def test_the_commands_of_two_processes_run_every_run_once(stage, d, monkeypatch):
    """Not only the slices: the command lines made from them, as the real runner reads them."""
    runs = pipeline.stage_runs(stage)
    opts = Options(n_gpus=2, workers=2)
    seen = []
    for part in pipeline.slice_runs(runs, 2, pipeline.run_cost):
        mine = []
        for job in pipeline.jobs_of(part):
            got, cfg, a = executed_by(pipeline.job_command(job, d, opts, 3.5, ckpt="/in/panderm.pth"), monkeypatch)
            mine += got
            assert a.deadline_hours == 3.5 and cfg.num_workers == 2 and cfg.lr_selection == d.selection
            assert not a.no_lr_selection and not a.no_pretrained and cfg.data_dir == "ham"
            assert cfg.panderm_checkpoint == ("/in/panderm.pth" if job.model == "panderm" else Config().panderm_checkpoint)
            if stage == "sensitivity":                      # as run_sensitivity.sh: no external set
                assert (cfg.isic2019_dir, cfg.ph2_dir, cfg.derm7pt_dir) == ("", "", "")
                key, value = job.group.split("=")
                assert str(getattr(cfg, key)) == str(type(getattr(cfg, key))(value))
            else:
                assert (cfg.isic2019_dir, cfg.ph2_dir, cfg.derm7pt_dir) == ("isic", "ph2", "d7")
            assert cfg.train_seed == (int(job.group[4:]) if stage == "seeds" else 0)
            assert cfg.label_budget == ([0.5] if job.group.startswith("st_threshold") else DEFAULT_LABEL_BUDGETS)
        assert sorted(mine) == sorted((os.path.normpath(d.out_dir(r)), r.fold, r.model, r.name) for r in part)
        seen += mine
    assert len(seen) == len(set(seen)) == COUNTS[stage]


def test_select_and_diffusion_commands(d):
    opts = Options(n_gpus=2, workers=2, panderm_blocks=4)
    parts = pipeline.slice_runs(pipeline.stage_runs("select"), 2, pipeline.run_cost)
    models = [[j.model for j in pipeline.jobs_of(p)] for p in parts]
    assert sorted(models[0] + models[1]) == sorted(DEFAULT_MODELS) and not set(models[0]) & set(models[1])
    cmd = pipeline.job_command(pipeline.jobs_of([r for r in parts[0] + parts[1] if r.model == "panderm"])[0], d, opts, 2, "/in/p.pth")
    assert cmd[1].endswith(os.path.join("scripts", "select_lr.py")) and cmd[cmd.index("--models") + 1] == "panderm"
    assert cmd[cmd.index("--set") + 1:] == ["panderm_checkpoint=/in/p.pth", "panderm_trainable_blocks=4"]
    assert cmd[cmd.index("--lr-selection") + 1] == d.selection and "--deadline-hours" in cmd
    parts = pipeline.slice_runs(pipeline.stage_runs("diffusion"), 2, pipeline.run_cost)
    folds = [[f for j in pipeline.jobs_of(p) for f in j.folds] for p in parts]
    assert sorted(folds[0] + folds[1]) == [0, 1, 2, 3, 4] and not set(folds[0]) & set(folds[1])
    cmd = pipeline.job_command(pipeline.jobs_of(parts[0])[0], d, opts, 1.5)
    assert cmd[1].endswith("diffusion_sd.py") and cmd[cmd.index("--folds") + 1:cmd.index("--deadline-hours")] == list(map(str, folds[0]))
    assert "--set" not in cmd and "--sd-set" not in cmd     # the settings of the condition, unchanged
    # panderm_trainable_blocks: the option, else the outcome of the memory check, else 0; then on every command
    os.makedirs(d.results, exist_ok=True)
    assert pipeline.panderm_blocks(Options(), d) == 0
    json.dump(dict(panderm_trainable_blocks_decision=4), open(os.path.join(d.results, "gpu_memory.json"), "w"))
    assert pipeline.panderm_blocks(Options(), d) == 4 and pipeline.panderm_blocks(Options(panderm_blocks=0), d) == 0
    job = pipeline.jobs_of(pipeline.stage_runs("full")[:9])[0]
    assert "panderm_trainable_blocks=4" in pipeline.job_command(job, d, Options(), 0)
    assert "--deadline-hours" not in pipeline.job_command(job, d, Options(), 0)


# ---------------------------------------------------------------- code fingerprint
def copy_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for f in os.listdir(ROOT):
        if f.endswith(".py"):
            shutil.copy(os.path.join(ROOT, f), repo / f)
    for f in os.listdir(os.path.join(ROOT, "scripts")):
        if f.endswith(".py"):
            shutil.copy(os.path.join(ROOT, "scripts", f), repo / "scripts" / f)
    return str(repo)


def test_fingerprint_covers_the_code_a_run_executes_and_nothing_else(tmp_path):
    runner = set(pipeline.code_closure("run_experiments.py"))
    assert {"run_experiments.py", "config.py", "data.py", "strategies.py", "train.py", "losses.py", "metrics.py",
            "models.py", "fixmatch.py", "external.py", "diffusion_sd.py", "quality.py", "runinfo.py"} <= runner
    assert not runner & {"analyze.py", "stats.py", "supplement.py", "pipeline.py", "compute.py", "kaggle_run.py",
                         "fill_documents.py", "scripts/package_results.py", "scripts/check_gpu_memory.py"}
    assert set(pipeline.code_closure("scripts/select_lr.py")) == runner | {"scripts/select_lr.py"}
    sd = set(pipeline.code_closure("diffusion_sd.py"))
    assert {"diffusion_sd.py", "config.py", "data.py", "quality.py"} <= sd and not sd & {"strategies.py", "train.py"}
    repo = copy_repo(tmp_path)
    before = pipeline.current_fingerprints(repo)
    assert before == pipeline.current_fingerprints()        # the same code, another folder: the same fingerprint
    for name in ("analyze.py", "pipeline.py", "kaggle_run.py"):
        open(os.path.join(repo, name), "a").write("\n# changed\n")
    assert pipeline.current_fingerprints(repo) == before    # the analysis and the launchers are not part of a run
    open(os.path.join(repo, "train.py"), "a").write("\n# changed\n")
    after = pipeline.current_fingerprints(repo)
    assert after["run_experiments.py"] != before["run_experiments.py"]
    assert after["scripts/select_lr.py"] != before["scripts/select_lr.py"]
    assert after["diffusion_sd.py"] == before["diffusion_sd.py"]         # diffusion_sd.py does not import train.py
    open(os.path.join(repo, "quality.py"), "a").write("\n# changed\n")
    assert pipeline.current_fingerprints(repo)["diffusion_sd.py"] != before["diffusion_sd.py"]


# ---------------------------------------------------------------- resume
def test_resume_skips_finished_runs_and_reruns_those_of_other_code(d):
    runs = pipeline.stage_runs("full")
    cell = [r for r in runs if r.cell == runs[0].cell]
    other = [r for r in runs if r.cell == runs[20].cell]
    for r in cell:
        finish(r, d)                                        # finished with the current code
    for r in other:
        finish(r, d, sha="0" * 64)                          # finished with other code
    finish(runs[100], d, result=False)                      # a run record without its result file
    np.savez(pipeline.run_files(runs[101], d)[1], probs=np.zeros(1))     # a result file without its run record
    open(os.path.join(os.path.dirname(pipeline.run_files(other[0], d)[0]), "_baseline_state.pt"), "wb").write(b"old")
    table, current = fingerprints(d)
    state = {r: pipeline.run_state(r, d, table, current) for r in runs}
    assert all(state[r] == "done" for r in cell) and all(state[r] == "stale" for r in other)
    assert state[runs[100]] == "stale" and state[runs[101]] == "missing" and state[runs[150]] == "missing"
    configs = {p: open(p, "rb").read() for p in glob.glob(os.path.join(d.main, "config_*.json"))}
    assert len(configs) == 2
    said = []
    stale = pipeline.sweep_stale(runs, d, table, current, said.append)
    assert set(stale) == set(other) | {runs[100]} and "moved to" in said[0]
    # the stale runs are out of the way (kept under stale/), the finished ones and every config record untouched
    for r in other:
        assert not os.path.exists(pipeline.run_files(r, d)[0]) and not os.path.exists(pipeline.run_files(r, d)[1])
    kept = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(d.results, "stale")) for f in fs]
    assert len(kept) == 2 * len(other) + 1 and all(f.endswith((".json", ".npz")) for f in kept)
    assert not os.path.exists(os.path.join(os.path.dirname(pipeline.run_files(other[0], d)[0]), "_baseline_state.pt"))
    assert {p: open(p, "rb").read() for p in configs} == configs
    pending = pipeline.pending_runs("full", Protocol(), Config(), d, table, current)
    assert set(pending) == set(runs) - set(cell) and all(r in pending for r in other)
    assert pipeline.sweep_stale(runs, d, table, current, said.append) == []          # nothing is moved twice


def test_a_record_of_earlier_code_with_the_same_run_code_stays_finished(d):
    """analyze.py or the launcher changed between two sessions: code_sha256 differs, the fingerprint does not."""
    runs = pipeline.stage_runs("seeds")
    os.makedirs(d.results, exist_ok=True)
    current = pipeline.current_fingerprints()
    json.dump({"a" * 64: current, "b" * 64: {**current, "run_experiments.py": "x"}},
              open(os.path.join(d.results, "code_fingerprints.json"), "w"))
    finish(runs[0], d, sha="a" * 64)
    finish(runs[1], d, sha="b" * 64)
    finish(runs[2], d, sha="c" * 64)                        # a code version this results folder has never seen
    table, current = fingerprints(d)
    assert set(table) == {"a" * 64, "b" * 64, pipeline.code_digest(pipeline.REPO)}
    assert [pipeline.run_state(r, d, table, current) for r in runs[:4]] == ["done", "stale", "stale", "missing"]


def test_resume_of_selection_and_diffusion(d):
    runs = pipeline.stage_runs("select")
    eff = [r for r in runs if r.model == "efficientnet_b0"]
    for r in eff:
        finish(r, d)
    for r in [r for r in runs if r.model == "panderm"]:
        finish(r, d, sha="0" * 64)
    table, current = fingerprints(d)
    proto, cfg = Protocol(), Config()
    # candidates finished but the selection is not in the file yet: the backbone is started once more to write it
    pending = pipeline.pending_runs("select", proto, cfg, d, table, current)
    assert [r for r in pending if r.model == "efficientnet_b0"] == eff[-1:]
    write_selection(d, ["efficientnet_b0"])
    pending = pipeline.pending_runs("select", proto, cfg, d, table, current)
    assert not [r for r in pending if r.model == "efficientnet_b0"]
    assert len(pipeline.sweep_stale(runs, d, table, current, lambda *_: None)) == 7           # the panderm candidates
    assert len(pipeline.pending_runs("select", proto, cfg, d, table, current)) == 21
    # diffusion: ready.json of the current code = finished; of other code = the whole fold folder is set aside
    folds = pipeline.stage_runs("diffusion")
    finish(folds[0], d)
    finish(folds[1], d, sha="0" * 64)
    os.makedirs(os.path.join(d.diffusion_fold(2), "lora"))  # started, not ready
    assert [pipeline.run_state(r, d, table, current) for r in folds[:3]] == ["done", "stale", "missing"]
    pipeline.sweep_stale(folds, d, table, current, lambda *_: None)
    assert not os.path.exists(d.diffusion_fold(1)) and os.path.isdir(d.diffusion_fold(2))
    assert len([p for p, _, _ in os.walk(os.path.join(d.cache, "stale")) if p.endswith("diffusion_sd_fold1")]) == 1


# ---------------------------------------------------------------- selection before training
@pytest.mark.parametrize("stage", pipeline.NEEDS_SELECTION)
def test_no_training_stage_starts_before_the_selection_is_finished(stage, d):
    runs = pipeline.stage_runs(stage)
    models = list(dict.fromkeys(r.model for r in runs))
    table, current = fingerprints(d)
    with pytest.raises(SystemExit, match=f"stage '{stage}' refuses to start"):
        pipeline.require_selection(stage, runs, d, table, current)                    # no selection file
    write_selection(d, models[:-1])
    if len(models) > 1:
        with pytest.raises(SystemExit, match=models[-1]):
            pipeline.require_selection(stage, runs, d, table, current)                # one backbone missing
    write_selection(d, models, sha="0" * 64)
    with pytest.raises(SystemExit, match="made by other code"):
        pipeline.require_selection(stage, runs, d, table, current)                    # selected by other code
    write_selection(d, models)
    data = json.load(open(d.selection))
    del data["selected"][models[0]][SELECTED_HPARAMS[-1]]
    json.dump(data, open(d.selection, "w"))
    with pytest.raises(SystemExit, match="no selection"):
        pipeline.require_selection(stage, runs, d, table, current)                    # a value missing
    write_selection(d, models)
    pipeline.require_selection(stage, runs, d, table, current)                        # complete: starts
    for free in ("select", "diffusion"):
        pipeline.require_selection(free, pipeline.stage_runs(free), d, table, current)


def fake_runner(monkeypatch):
    real = pipeline.job_command

    def command(job, d, opts, deadline_hours=0.0, ckpt=""):
        cmd = real(job, d, opts, deadline_hours, ckpt)
        return [cmd[0], os.path.join(ROOT, "tests", "fake_runner.py")] + cmd[2:]
    monkeypatch.setattr(pipeline, "job_command", command)


def test_stage_full_end_to_end_with_two_processes(d, tmp_path, monkeypatch):
    """Two processes at once on a small protocol, with a stand-in for the runner that reads the real command
    lines: the guard, one configuration record per process, every run once, resume, the PanDerm weights."""
    fake_runner(monkeypatch)
    ckpt = tmp_path / "private" / pipeline.panderm_file()
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"x")
    proto = Protocol(models=["efficientnet_b0", "panderm"], budget_models=["efficientnet_b0"], folds=[0, 1])
    opts = Options(n_gpus=2, workers=0, panderm_ckpt=str(ckpt), stagger_seconds=0)
    said = []
    def started():                                          # the runs the stand-in processes started, with their pid
        files = sorted(glob.glob(os.path.join(d.main, "started_*.log")))
        return [line.split() for p in files for line in open(p).read().splitlines()]
    out = pipeline.run_stages(["full"], d, opts, proto, say=lambda *a, **k: said.append(" ".join(map(str, a))))
    assert out == {"full": "refused"} and not started(), "a training started without the selection"
    assert any("refuses to start" in s for s in said)
    write_selection(d, proto.models)
    out = pipeline.run_stages(["full"], d, opts, proto, say=lambda *a, **k: said.append(" ".join(map(str, a))))
    assert out == {"full": "complete"}, said[-12:]
    lines = started()
    expected = sorted(f"fold{r.fold}/{r.model}/{r.name}" for r in pipeline.stage_runs("full", proto))
    assert sorted(run for _, run in lines) == expected and len(expected) == 36       # every run, once
    by_pid = {}
    for pid, run in lines:
        by_pid.setdefault(pid, set()).add(run.rsplit("/", 1)[0])
    assert len(by_pid) >= 2 and sum(len(v) for v in by_pid.values()) == 4            # a cell belongs to one process
    configs = sorted(f for f in os.listdir(d.main) if f.startswith("config_"))
    assert len(configs) == len(by_pid) == len({json.load(open(os.path.join(d.main, f)))["pid"] for f in configs})
    used = {json.load(open(os.path.join(d.main, f)))["config"]["panderm_checkpoint"] for f in configs}
    assert str(ckpt) in used                                                         # read where it is
    # fine-tuned PanDerm weights are gone, the checkpoint was neither copied nor touched
    left = [os.path.join(dp, f) for dp, _, fs in os.walk(tmp_path) for f in fs if f.endswith(pipeline.WEIGHT_SUFFIXES)]
    assert str(ckpt) in left and not [f for f in left if "panderm" in f.replace(str(ckpt), "")]
    assert [f for f in left if "efficientnet_b0" in f]                               # other backbones keep theirs
    assert ckpt.read_bytes() == b"x"
    # resume: nothing is started again, no record is rewritten
    before = {f: os.path.getmtime(os.path.join(d.main, f)) for f in os.listdir(d.main)}
    assert pipeline.run_stages(["full"], d, opts, proto, say=lambda *a, **k: None) == {"full": "complete"}
    assert {f: os.path.getmtime(os.path.join(d.main, f)) for f in os.listdir(d.main)} == before
    # a session without time left starts nothing
    for r in pipeline.stage_runs("full", proto)[:9]:
        os.remove(pipeline.run_files(r, d)[0])
    out = pipeline.run_stages(["full"], d, Options(n_gpus=2, hours=0.2, reserve_hours=0.25, panderm_ckpt=str(ckpt)), proto,
                              say=lambda *a, **k: None)
    assert out == {"full": "incomplete"} and len(started()) == 36


# ---------------------------------------------------------------- PanDerm
def test_panderm_checkpoint_is_a_local_path_and_never_inside_the_outputs(tmp_path, monkeypatch):
    from models import PANDERM_FILE
    assert pipeline.panderm_file() == PANDERM_FILE
    monkeypatch.delenv("PANDERM_CKPT", raising=False)
    with pytest.raises(SystemExit, match="--panderm-ckpt"):
        pipeline.resolve_panderm_ckpt("")
    with pytest.raises(SystemExit, match="does not exist"):
        pipeline.resolve_panderm_ckpt(str(tmp_path / "nothing.pth"))
    private = tmp_path / "input" / "panderm-private" / "sub"
    private.mkdir(parents=True)
    (private / PANDERM_FILE).write_bytes(b"w")
    path = os.path.abspath(str(private / PANDERM_FILE))
    assert pipeline.resolve_panderm_ckpt(path) == path
    assert pipeline.resolve_panderm_ckpt(str(tmp_path / "input")) == path           # a folder is searched
    monkeypatch.setenv("PANDERM_CKPT", path)
    assert pipeline.resolve_panderm_ckpt("") == path                                # the environment variable
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no '"):
        pipeline.resolve_panderm_ckpt(str(tmp_path / "empty"))                      # a folder without the file
    with pytest.raises(SystemExit, match="lies inside"):
        pipeline.resolve_panderm_ckpt(path, forbidden=(str(tmp_path / "input"),))    # e.g. /kaggle/working
    # nothing in the launchers downloads or copies the checkpoint
    for name in ("pipeline.py", "kaggle_run.py", "run_all.sh"):
        src = read(name)
        assert "gdown" not in src and "drive.google" not in src and "urlretrieve" not in src and "requests" not in src


def test_purge_removes_fine_tuned_panderm_weights_only(tmp_path):
    res = tmp_path / "results"
    keep, gone = [], []
    for model, bucket in (("panderm", gone), ("dinov2_vitb14", keep)):
        work = res / "main" / "fold0" / model
        work.mkdir(parents=True)
        for f in ("_baseline_state.pt", "_sup_b10_state.pt", "x.pth", "y.safetensors", "z.ckpt"):
            (work / f).write_bytes(b"w")
            bucket.append(work / f)
        (work / "baseline.json").write_text("{}")
        (work / "baseline.npz").write_bytes(b"p")
        keep += [work / "baseline.json", work / "baseline.npz"]
    removed = pipeline.purge_panderm_weights(str(res), lambda *_: None)
    assert len(removed) == 5 and not any(p.exists() for p in gone) and all(p.exists() for p in keep)


# ---------------------------------------------------------------- data sets
def small_spec():
    spec = pipeline.load_datasets()
    for s in spec["datasets"].values():
        s["min_images"] = 2
    return spec


def make_inputs(root, skip=()):
    def touch(*parts):
        p = os.path.join(root, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").close()
    if "ham10000" not in skip:
        touch("skin-cancer-mnist-ham10000", "HAM10000_metadata.csv")
        for i in range(2):
            touch("skin-cancer-mnist-ham10000", "HAM10000_images_part_1", f"ISIC_{i}.jpg")
    if "isic2019" not in skip:
        touch("isic-2019", "ISIC_2019_Training_GroundTruth.csv")
        if "isic_metadata" not in skip:
            touch("isic-2019", "ISIC_2019_Training_Metadata.csv")
        for i in range(2):
            touch("isic-2019", "ISIC_2019_Training_Input", "ISIC_2019_Training_Input", f"ISIC_9{i}.jpg")
    if "ph2" not in skip:
        touch("ph2databaseaddi", "PH2Dataset", "PH2_dataset.txt")
        for i in range(2):
            touch("ph2databaseaddi", "PH2Dataset", "PH2 Dataset images", f"IMD00{i}", f"IMD00{i}_Dermoscopic_Image", f"IMD00{i}.bmp")
    if "derm7pt" not in skip:
        touch("some-other-name", "release_v0", "meta", "meta.csv")           # attached under another name
        for i in range(2):
            touch("some-other-name", "release_v0", "images", "A", f"a{i}.jpg")


def test_kaggle_datasets_are_found_or_named_as_missing(tmp_path):
    spec = pipeline.load_datasets()
    assert set(spec["datasets"]) == {"ham10000", "isic2019", "ph2", "derm7pt"} and spec["kaggle_input_root"] == "/kaggle/input"
    assert spec["datasets"]["ham10000"]["min_images"] == 10015 and spec["datasets"]["isic2019"]["min_images"] == 25331
    assert "ISIC_2019_Training_Metadata.csv" in spec["datasets"]["isic2019"]["also"] and "PRIVATE" in spec["panderm"]["kaggle"]
    readme = read("README.md")
    for s in spec["datasets"].values():                     # the README names the same data sets
        assert f"`{s['kaggle']}`" in readme, s["kaggle"]
    root = str(tmp_path / "input")
    make_inputs(root)
    found = pipeline.find_kaggle_datasets(root, spec=small_spec())
    assert found["ham10000"] == os.path.join(root, "skin-cancer-mnist-ham10000")
    assert found["isic2019"] == os.path.join(root, "isic-2019") and found["ph2"] == os.path.join(root, "ph2databaseaddi")
    assert found["derm7pt"] == os.path.join(root, "some-other-name")
    with pytest.raises(SystemExit, match="at least 10015 expected"):                # the real sizes are checked
        pipeline.find_kaggle_datasets(root)
    missing = str(tmp_path / "input2")
    make_inputs(missing, skip=("ph2", "isic_metadata"))
    with pytest.raises(SystemExit) as e:
        pipeline.find_kaggle_datasets(missing, spec=small_spec())
    msg = str(e.value)
    assert "PH2" in msg and "kliuiev/ph2databaseaddi" in msg and "ISIC_2019_Training_Metadata.csv" in msg
    assert "HAM10000" not in msg.replace("non-HAM", "")     # only what is missing is named
    # the same check for local folders (pipeline.py, run_all.sh)
    with pytest.raises(SystemExit, match="does not exist"):
        pipeline.check_dataset("ham10000", str(tmp_path / "nowhere"))
    assert pipeline.check_dataset("ph2", os.path.join(root, "ph2databaseaddi"), small_spec()["datasets"]["ph2"])


def test_restore_never_replaces_a_file(tmp_path):
    import kaggle_run
    prev, work = tmp_path / "prev", tmp_path / "work"
    for p, text in ((prev / "results" / "main" / "config_a.json", "old"), (prev / "results" / "main" / "fold0" / "m" / "baseline.json", "r"),
                    (prev / "cache" / "diffusion_sd_fold0" / "lora" / "checkpoint.pt", "lora"),
                    (prev / "cache" / "diffusion_sd_fold0" / "busy.lock", "lock"), (prev / "cache" / "images_224.npy", "big"),
                    (work / "results" / "main" / "config_a.json", "mine")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    assert kaggle_run.restore(str(prev), str(work), say=lambda *a, **k: None) == 2
    assert (work / "results" / "main" / "config_a.json").read_text() == "mine"       # not replaced
    assert (work / "results" / "main" / "fold0" / "m" / "baseline.json").read_text() == "r"
    assert (work / "cache" / "diffusion_sd_fold0" / "lora" / "checkpoint.pt").exists()        # the LoRA continues
    assert not (work / "cache" / "diffusion_sd_fold0" / "busy.lock").exists() and not (work / "cache" / "images_224.npy").exists()
    with pytest.raises(SystemExit, match="no results/ folder"):
        kaggle_run.restore(str(tmp_path / "work" / "cache"), str(work))


# ---------------------------------------------------------------- compute estimate and session plan
def test_work_of_a_run_follows_the_config():
    cfg, sizes = Config(), compute.default_sizes()
    n, v = sizes["n_train"], sizes["n_val"]
    assert 6700 < n < 6900 and abs(compute.synthetic_images(sizes, cfg.synth_target_per_class) - 6750) < 60
    w = compute.run_work("full", "baseline", sizes=sizes)
    assert w["train"] == pytest.approx(cfg.max_epochs * n) and w["lora"] == w["sample"] == 0
    assert compute.run_work("full", "posthoc_la", sizes=sizes) == dict(train=0, infer=0, lora=0, sample=0)
    assert compute.run_work("full", "crt", sizes=sizes)["train"] == 0
    assert compute.run_work("full", "diffusion_sd", sizes=sizes)["train"] > 1.9 * w["train"]
    assert compute.run_work("select", "baseline", sizes=sizes)["infer"] == pytest.approx(cfg.max_epochs * v)
    sup = [compute.run_work("budget", "sup", b, sizes=sizes)["train"] for b in cfg.label_budget]
    assert sup == pytest.approx([cfg.max_epochs * b * n for b in cfg.label_budget])
    fm = compute.run_work("budget", "fixmatch_da", 0.5, sizes=sizes)["train"]
    assert fm == pytest.approx(cfg.fixmatch_epochs * 0.5 * n * (1 + 2 * cfg.fixmatch_mu))
    al = {c: compute.run_work("budget", c, 0.25, sizes=sizes) for c in ("random", "al_entropy", "al_bald", "al_coreset")}
    assert al["al_entropy"]["train"] == al["al_bald"]["train"] == al["al_coreset"]["train"] < al["random"]["train"]
    assert al["al_bald"]["infer"] > al["al_entropy"]["infer"] > 0
    d = compute.run_work("diffusion", "diffusion_sd", sizes=sizes)
    assert d["lora"] == 4000 and d["train"] == 0 and d["sample"] == pytest.approx(compute.synthetic_images(sizes, 1500))
    more = compute.run_work("sensitivity", "diffusion_sd", group="synth_target_per_class=2500", sizes=sizes)
    assert more["sample"] == pytest.approx(compute.synthetic_images(sizes, 2500) - compute.synthetic_images(sizes, 1500))
    assert compute.run_work("sensitivity", "diffusion_sd", group="synth_target_per_class=1000", sizes=sizes)["sample"] == 0
    assert compute.run_hours("full", "panderm", "baseline") > compute.run_hours("full", "efficientnet_b0", "baseline") > 0
    assert compute.run_hours("full", "panderm", "baseline", epoch_share=0.5) < compute.run_hours("full", "panderm", "baseline")


def test_speeds_say_whether_they_were_measured(tmp_path):
    assert compute.ASSUMED_SPEEDS["source"] == "assumed, not measured"
    assert compute.load_speeds(str(tmp_path))["source"] == "assumed, not measured"
    measured = {m: dict(train_images_per_sec=100.0, infer_images_per_sec=300.0) for m in DEFAULT_MODELS}
    json.dump(dict(gpu="Tesla T4", backbones={"panderm": measured["panderm"]}), open(tmp_path / "backbone_benchmark.json", "w"))
    assert compute.load_speeds(str(tmp_path))["source"].startswith("measured: panderm; the rest assumed")
    json.dump(dict(gpu="Tesla T4", backbones=measured), open(tmp_path / "backbone_benchmark.json", "w"))
    json.dump(dict(gpu="Tesla T4", train_steps_per_sec=0.5, sample_images_per_sec=0.4, train_peak_gb=9.0),
              open(tmp_path / "diffusion_sd_benchmark.json", "w"))
    s = compute.load_speeds(str(tmp_path))
    assert s["source"] == "measured" and s["gpu"] == "Tesla T4" and s["diffusion_sd"]["sample_images_per_sec"] == 0.4
    plan = pipeline.stage_plan(speeds=s)
    assert plan["measured_on"] == "Tesla T4"
    assert pipeline.stage_plan()["measured_on"] is None and "assumed" in pipeline.stage_plan()["speeds_source"]


def test_stage_plan_fits_the_sessions_and_keeps_the_order():
    opts = Options()
    plan = pipeline.stage_plan(n_gpus=2, hours=11.0, opts=opts)
    assert [(r["stage"], r["runs"]) for r in plan["stages"]] == [(s, COUNTS[s]) for s in pipeline.RUN_STAGES]
    assert plan["total_runs"] == sum(COUNTS.values())
    assert all(0 < r["gpu_hours_typical"] <= r["gpu_hours_max"] for r in plan["stages"])
    assert plan["total_gpu_hours_max"] == pytest.approx(sum(r["gpu_hours_max"] for r in plan["stages"]))
    sessions = plan["sessions"]
    assert plan["n_sessions_max"] == len(sessions) >= plan["n_sessions_typical"] > 0
    finished = {s: 0 for s in pipeline.RUN_STAGES}
    for x in sessions:
        assert x["hours"] <= 11.0 - opts.reserve_hours + 1e-6, x                     # every session fits 11 h
        assert [s for s in pipeline.STAGES if s in x["stages"]] == x["stages"]        # in the order of the stages
        for p in x["parts"]:
            assert len(p["gpu_busy_hours"]) <= 2 and max(p["gpu_busy_hours"]) <= 11.0
            if p["stage"] in pipeline.NEEDS_SELECTION:
                assert finished["select"] == COUNTS["select"], "a training is planned before the selection is complete"
            finished[p["stage"]] += p["runs_finished"]
    assert finished == COUNTS                                                        # every run is planned exactly once
    assert sessions[-1]["stages"][-1] == "analyze" and sessions[0]["stages"][0] == "select"
    # the sessions never use more GPU time than the stages need, and two GPUs cannot do it in fewer sessions
    busy = sum(sum(p["gpu_busy_hours"]) for x in sessions for p in x["parts"])
    assert busy >= plan["total_gpu_hours_max"] - 1e-6
    assert len(sessions) >= plan["total_gpu_hours_max"] / (2 * 11.0)
    one = pipeline.stage_plan(n_gpus=1, hours=0.0)                                    # one GPU, no limit: one session
    assert one["n_sessions_max"] == 1 and one["sessions"][0]["stages"] == pipeline.RUN_STAGES + ["analyze"]
    assert one["sessions"][0]["hours"] == pytest.approx(one["total_gpu_hours_max"] + 0.5, abs=0.1)


def test_deadline_leaves_room_for_the_longest_run():
    opts = Options(hours=11.0, max_slack_hours=2.0)
    job = pipeline.jobs_of([r for r in pipeline.stage_runs("full") if r.model == "efficientnet_b0" and r.fold == 0])[0]
    cost = lambda r: 0.5
    assert pipeline.deadline_for(job, 10.0, cost, opts) == 9.5
    assert pipeline.deadline_for(job, 10.0, lambda r: 5.0, opts) == 8.0               # at most max_slack_hours
    sd = pipeline.jobs_of(pipeline.stage_runs("diffusion")[:1])[0]
    assert pipeline.deadline_for(sd, 10.0, lambda r: 12.0, opts) == 10.0              # stops by itself, keeps its work
    assert pipeline.exit_code({"full": "complete"}) == 0 and pipeline.exit_code({"full": "incomplete"}) == 3
    assert pipeline.exit_code({"select": "complete", "full": "refused"}) == 1 == pipeline.exit_code({"full": "failed"})


def test_largest_number_of_panderm_blocks_that_fits():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        import check_gpu_memory as m
    except ImportError:
        pytest.skip("scripts/check_gpu_memory.py needs torch")
    tried = []
    fits = lambda b: tried.append(b) or b <= 7
    assert m.largest_blocks_that_fit(fits) == 7 and tried == [11, 10, 9, 8, 7]       # from the top, stops at the first fit
    assert m.largest_blocks_that_fit(lambda b: False) is None
    assert m.largest_blocks_that_fit(lambda b: True) == m.PANDERM_DEPTH - 1 == 11


def test_readme_compute_table_is_the_estimate_of_the_code():
    """The README table: the stages and run counts of pipeline.py, placeholders for the measurement, and in the
    last column the estimate the code makes from the assumed speeds (labelled as not measured)."""
    readme = read("README.md")
    block = readme.split("**Compute.**")[1].split("\n\n")
    rows = [[c.strip().strip("*") for c in line.strip("|").split("|")] for line in block[1].splitlines()[2:]]
    plan = pipeline.stage_plan(n_gpus=2, hours=11.0)
    assert plan["measured_on"] is None
    by_label = {r["label"].split(" (")[0]: r for r in plan["stages"]}
    for label, runs, cap, typical, measured, est in rows[:6]:
        r = by_label[label.split(" (")[0]]
        assert int(runs) == r["runs"] and int(est) == round(r["gpu_hours_max"]), label
        assert (cap, typical, measured) == ("`<hours>`", "`<hours>`", "measured on: `<GPU>`"), label
    assert rows[6][0] == "Total" and int(rows[6][1]) == plan["total_runs"] == 618
    assert int(rows[6][5]) == round(plan["total_gpu_hours_max"])
    assert rows[7][5] == f"{plan['n_sessions_max']} ({plan['n_sessions_typical']} typical)"
    text = " ".join(block[2].split())
    assert "an estimate, not a measurement" in text and f"{compute.TYPICAL_EPOCH_SHARE:.0%}".replace("%", " %") in text
    b = compute.ASSUMED_SPEEDS["backbones"]
    assert " / ".join(f"{b[m]['train_images_per_sec']:g}" for m in DEFAULT_MODELS) + " images per second" in text
    sd = compute.ASSUMED_SPEEDS["diffusion_sd"]
    assert f"LoRA {sd['train_steps_per_sec']:g} steps per second, sampling {sd['sample_images_per_sec']:g} images" in text
    # the Kaggle steps name every stage, in order, and the private PanDerm dataset
    kaggle = readme.split("**Kaggle (GPU T4 x2, sessions of at most 11 h):**")[1].split("**What `results_release/` holds**")[0]
    assert "--stage " + " ".join(pipeline.STAGES[1:]) in kaggle and "--stage test" in kaggle and "--prev" in kaggle
    assert "private dataset" in kaggle and "PANDERM_CKPT=/kaggle/input/" in kaggle and pipeline.panderm_file() in kaggle
    assert "bash run_all.sh data/HAM10000 data/ISIC2019 data/PH2 data/Derm7pt" in readme and "git tag v2-results" in readme


def test_sizes_from_data_count_the_real_folds(tiny):
    images, meta, cfg, folds, splits = tiny
    s = compute.sizes_from_data(meta, cfg)
    assert s["n_train"] + s["n_val"] + s["n_test"] == pytest.approx(len(meta))
    assert sum(s["train_per_class"].values()) == pytest.approx(s["n_train"]) and s["n_external"] == 0
    assert s["n_train"] == pytest.approx(sum(len(fold_splits_of(meta, folds, k, cfg)) for k in range(cfg.n_folds)) / cfg.n_folds)
    json.dumps(s)                                           # written to results/fold_sizes.json by stage test
    assert pipeline.stage_plan(sizes=s)["sizes"] == s and compute.run_hours("full", "panderm", "baseline", sizes=s) > 0


def fold_splits_of(meta, folds, k, cfg):
    from data import fold_splits
    return fold_splits(meta, folds, k, cfg)["train"]


def test_readme_session_table_is_the_plan_of_the_code():
    readme = read("README.md")
    table = readme.split("Which stage in which session")[1].split("\n\n")[1].splitlines()[2:]
    rows = {c[0].strip("`"): c[1] for c in ([x.strip() for x in line.strip("|").split("|")] for line in table)}
    plan = pipeline.stage_plan(n_gpus=2, hours=11.0)
    assert list(rows) == pipeline.STAGES and rows["test"] == "0"
    for stage in pipeline.STAGES[1:]:
        s = [x["session"] for x in plan["sessions"] if stage in x["stages"]]
        assert rows[stage] == (str(s[0]) if s[0] == s[-1] else f"{s[0]} to {s[-1]}"), stage
