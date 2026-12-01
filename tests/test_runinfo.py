"""Per-process configuration files, selected hyper-parameters, and the pre-registered statistics rules."""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import runinfo
from config import Config, DEFAULT_FULL_STRATEGIES, EXTRA_TRAIN_SEEDS
from runinfo import (config_differences, load_selection, locked_update_json, read_process_configs,
                     resolve_hparams, write_process_config)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_two_processes_keep_two_configuration_files(tmp_path):
    """The v1 bug: results/main/config.json was overwritten by the last process."""
    code = ("import sys; sys.path.insert(0, {root!r})\n"
            "from config import Config; from runinfo import write_process_config\n"
            "cfg = Config(); cfg.models = [sys.argv[2]]; cfg.folds = [int(sys.argv[3])]\n"
            "print(write_process_config(sys.argv[1], cfg, dict(pretrained=True)))\n").format(root=ROOT)
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), m, str(k)], stdout=subprocess.PIPE, text=True)
             for m, k in (("efficientnet_b0", 0), ("panderm", 1))]
    paths = [p.communicate()[0].strip() for p in procs]
    assert all(p.returncode == 0 for p in procs)
    files = sorted(os.path.basename(f) for f in glob.glob(str(tmp_path / "config_*.json")))
    assert len(files) == 2 and sorted(os.path.basename(p) for p in paths) == files
    recs = read_process_configs(str(tmp_path))
    assert len({r["pid"] for r in recs}) == 2
    for r in recs:                                            # config_<hostname>_<pid>_<timestamp>.json
        assert re.fullmatch(rf"config_[A-Za-z0-9.-]+_{r['pid']}_\d{{8}}T\d{{6}}Z\.json", r["_file"]), r["_file"]
    assert sorted(r["models"] for r in recs) == [["efficientnet_b0"], ["panderm"]]
    assert sorted(r["folds"] for r in recs) == [[0], [1]]
    for r in recs:
        for key in ("git_commit", "models", "budget_models", "strategies", "folds", "config", "code_sha256"):
            assert key in r
        assert re.fullmatch(r"[0-9a-f]{40}", r["git_commit"]), "the commit hash of the checkout is recorded"
        assert r["config"]["max_epochs"] == 40 and r["budget_models"] == Config().budget_models
    assert not os.path.exists(tmp_path / "config.json")
    assert config_differences(recs) == {}                     # models and folds may differ between processes


def test_a_record_is_never_replaced(tmp_path, monkeypatch):
    cfg = Config()
    first = write_process_config(str(tmp_path), cfg)
    monkeypatch.setattr(runinfo.time, "strftime", lambda *a: os.path.basename(first).rsplit("_", 1)[1][:-5])
    with pytest.raises(FileExistsError):                      # same host, pid and second: refuse, do not overwrite
        write_process_config(str(tmp_path), cfg)


def test_differing_protocol_settings_are_reported(tmp_path):
    a, b = Config(), Config()
    b.max_epochs, b.models = 30, ["panderm"]
    recs = [dict(config=a.to_dict(), git_commit="x", hparams={"panderm": {"lr": 1e-5}}),
            dict(config=b.to_dict(), git_commit="y", hparams={"panderm": {"lr": 3e-5}})]
    diff = config_differences(recs)
    assert set(diff) == {"max_epochs", "git_commit", "hparams.panderm"}


def test_selected_hyperparameters_are_read_and_explicit_values_win(tmp_path):
    path = str(tmp_path / "lr_selection.json")
    locked_update_json(path, lambda d: dict(d, selected={"panderm": dict(lr=1e-5, focal_gamma=1.0, ldam_max_margin=0.3)}))
    locked_update_json(path, lambda d: dict(d, selected=dict(d["selected"], convnext_tiny=dict(
        lr=1e-4, focal_gamma=2.0, ldam_max_margin=0.5))))
    sel = load_selection(path)
    assert set(sel) == {"panderm", "convnext_tiny"} and not os.path.exists(path + ".lock")
    cfg = Config()
    cfg.lr_selection = path
    assert resolve_hparams(cfg, "panderm", sel) == dict(lr=1e-5, focal_gamma=1.0, ldam_max_margin=0.3)
    cfg.lr = 3e-4                                             # e.g. --set lr=0.0003
    assert resolve_hparams(cfg, "panderm", sel, explicit=["lr"])["lr"] == 3e-4
    with pytest.raises(SystemExit, match="select_lr.py"):     # no silent default for a backbone without a selection
        resolve_hparams(cfg, "dinov2_vitb14", sel)
    assert resolve_hparams(cfg, "dinov2_vitb14", sel, require=False)["focal_gamma"] == cfg.focal_gamma
    assert load_selection(str(tmp_path / "absent.json")) == {}


def test_selection_rule_prefers_validation_macro_f1_then_the_smaller_value():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from select_lr import pick, STAGES, FOLD
    rows = [dict(value=1e-4, val_macro_f1=0.70), dict(value=3e-5, val_macro_f1=0.74), dict(value=1e-5, val_macro_f1=0.72)]
    assert pick(rows) == 3e-5
    tie = [dict(value=1e-4, val_macro_f1=0.74), dict(value=3e-5, val_macro_f1=0.74), dict(value=1e-5, val_macro_f1=0.70)]
    assert pick(tie) == 3e-5
    assert FOLD == 0
    assert [(p, v, k) for p, v, k in STAGES] == [("lr", [1e-4, 3e-5, 1e-5], "baseline"), ("focal_gamma", [1.0, 2.0], "focal"),
                                                  ("ldam_max_margin", [0.3, 0.5], "ldam_drw")]


# ---------------------------------------------------------------- statistics of ANALYSIS_PLAN.md
def test_holm_adjustment_by_hand():
    from analyze import holm
    # sorted p: 0.01, 0.02, 0.03, 0.20 -> x4, x3, x2, x1 with a running maximum
    assert holm([0.03, 0.01, 0.20, 0.02]) == pytest.approx([0.06, 0.04, 0.20, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_decision_rule_needs_both_the_p_value_and_the_seed_noise_floor():
    from analyze import counts
    assert counts(delta=0.030, p_holm=0.01, floor=0.020) is True
    assert counts(delta=-0.030, p_holm=0.01, floor=0.020) is True        # a loss counts by the same rule
    assert counts(delta=0.015, p_holm=0.01, floor=0.020) is False        # inside the seed noise
    assert counts(delta=0.030, p_holm=0.05, floor=0.020) is False        # p must be below 0.05
    assert counts(delta=0.030, p_holm=0.01, floor=float("nan")) is False  # no seed runs: nothing counts
    assert counts(delta=0.030, p_holm=0.01, floor=None) is False
    assert counts(delta=0.020, p_holm=0.01, floor=0.020) is False        # must exceed the floor


def test_families_are_the_pre_registered_ones():
    from analyze import FULL_FAMILY, BUDGET_FAMILY, EXTERNAL_FAMILIES
    assert [s for s, ref in FULL_FAMILY] == ["cwl", "focal", "oversample", "diffusion_sd", "logit_adjusted_loss",
                                            "ldam_drw", "crt", "posthoc_la"]
    assert all(ref == "baseline" for _, ref in FULL_FAMILY)
    assert len(FULL_FAMILY) * len(Config().models) == 32 and len(BUDGET_FAMILY) * len(Config().budget_models) == 27
    assert EXTERNAL_FAMILIES == {"isic2019": "macro_f1", "ph2": "mel_auc"}
    assert EXTRA_TRAIN_SEEDS == [1, 2, 3] and DEFAULT_FULL_STRATEGIES[0] == "baseline"


def _fake_seed_run(root, seed, model, n_folds, accuracy, rng):
    """Baseline results of one extra seed: `accuracy` of the predictions are right, the rest are wrong."""
    for k in range(n_folds):
        d = os.path.join(root, f"seed{seed}", f"fold{k}", model)
        os.makedirs(d, exist_ok=True)
        y = np.tile(np.arange(7), 20)
        pred = np.where(rng.random(len(y)) < accuracy, y, (y + 1) % 7)
        probs = np.eye(7, dtype=np.float32)[pred]
        ids = np.array([f"f{k}_{i}" for i in range(len(y))])
        np.savez_compressed(os.path.join(d, "baseline.npz"), probs=probs, y=y, image_id=ids, lesion_id=ids)
        json.dump(dict(fold=k, model=model, strategy="baseline"), open(os.path.join(d, "baseline.json"), "w"))


def test_seed_noise_floor_is_twice_the_sd_over_the_three_extra_seeds(tmp_path):
    from analyze import load_runs, pooled, seed_noise_floors, statistic
    rng = np.random.default_rng(0)
    for seed, acc in zip(EXTRA_TRAIN_SEEDS, (0.70, 0.75, 0.80)):
        _fake_seed_run(str(tmp_path), seed, "panderm", 5, acc, rng)
    for seed in EXTRA_TRAIN_SEEDS[:2]:                                   # a backbone with only two of three seeds
        _fake_seed_run(str(tmp_path), seed, "convnext_tiny", 5, 0.7, rng)
    floors, table = seed_noise_floors(str(tmp_path), ["panderm", "convnext_tiny", "dinov2_vitb14"], 5)
    f1 = []
    for seed in EXTRA_TRAIN_SEEDS:
        p = pooled(load_runs(os.path.join(tmp_path, f"seed{seed}")), "panderm", "baseline")
        f1.append(statistic(p["y"], p["probs"], "macro_f1"))
    assert floors == {("panderm", "internal"): pytest.approx(2 * np.std(f1, ddof=1))}
    assert floors[("panderm", "internal")] > 0.05
    row = table[table.model == "convnext_tiny"].iloc[0]
    assert np.isnan(row.floor) and np.isnan(row.seed3)                   # incomplete: reported, but no floor
    assert seed_noise_floors(None, ["panderm"], 5)[0] == {}


def test_paired_bootstrap_detects_a_real_difference_and_not_a_copy():
    from analyze import paired_test
    rng = np.random.default_rng(0)
    n = 700
    y = np.tile(np.arange(7), n // 7)
    ids = np.array([f"i{i}" for i in range(n)])
    lesions = np.array([f"l{i // 2}" for i in range(n)])                 # two images per lesion
    good = np.eye(7, dtype=np.float32)[np.where(rng.random(n) < 0.9, y, (y + 1) % 7)]
    bad = np.eye(7, dtype=np.float32)[np.where(rng.random(n) < 0.6, y, (y + 1) % 7)]
    A, B = (dict(probs=p, y=y, image_id=ids, lesion_id=lesions) for p in (good, bad))
    t = paired_test(A, B, 400, seed=1)
    assert t["d_macro_f1"] > 0.2 and t["f1_lo"] > 0 and t["p_boot"] == pytest.approx(1 / 400)
    same = paired_test(A, dict(A), 400, seed=1)
    assert same["d_macro_f1"] == 0 and same["p_boot"] == 1.0
