"""analyze.py from run files to the supplement, on a small made-up results folder (no training).

The folder holds what run_experiments.py writes: one .npz/.json per fold, backbone and condition with the
test and external probabilities, the external label files, the quality reports of the generators, one
process record and the baseline of the 3 extra seeds. It holds `diffusion_sd` (the synthetic-image condition
of the protocol, Deviation 1 of the plan), the conditions outside the protocol (`diffusion`, `dcgan`,
`balanced_softmax`) and the label-budget conditions for one backbone.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from docx import Document

import analyze
import stats
from config import BUDGET_STRATEGIES, CLASSES, Config, EXTRA_TRAIN_SEEDS
from runinfo import write_process_config

C = len(CLASSES)
N_FOLDS = 2
MODELS = ["efficientnet_b0", "convnext_tiny"]           # the first one also runs the label-budget conditions
ACC = {"baseline": 0.50, "diffusion_sd": 0.90, "sup50": 0.45, "st_cwl": 0.85}     # every other condition: 0.55
AL = ["random", "al_lc", "al_entropy", "al_bald", "al_coreset", "al_cwl"]


def probs_for(rng, y, accuracy):
    p = rng.dirichlet(np.ones(C), size=len(y)) * 0.5
    p[np.arange(len(y)), np.where(rng.random(len(y)) < accuracy, y, (y + 1) % C)] += 0.5
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def external_sets():
    """Labels of the three external sets (the same in the main folder and in every seed folder)."""
    rng = np.random.default_rng(42)
    n = 168
    isic = pd.DataFrame(dict(image_id=[f"ISIC_{i:07d}" for i in range(n)], dx=[CLASSES[i % C] for i in range(n)]))
    isic["lesion_id"] = [f"BCN_{i // 2:05d}" if i % 3 else None for i in range(n)]       # a third has no lesion_id
    isic["cluster_id"] = isic.lesion_id.fillna(isic.image_id)
    isic["site"] = np.where(np.arange(n) % 2 == 0, "BCN", "MSK")
    ph2 = pd.DataFrame(dict(image_id=[f"IMD{i:03d}" for i in range(60)], dx=rng.choice(["mel", "nv"], size=60)))
    ph2["cluster_id"] = ph2.image_id
    d7 = pd.DataFrame(dict(image_id=[f"derm7pt_{i:04d}" for i in range(90)],
                           dx=[CLASSES[1 + i % (C - 1)] for i in range(90)]))               # no akiec
    d7["cluster_id"] = d7.image_id
    return {"isic2019": isic, "ph2": ph2, "derm7pt": d7}


def extras_for(s, rng):
    if s in stats.FULL_CONDITIONS:
        return dict(generator_seconds_fold=120.0) if s in analyze.GENERATORS else {}
    if s in AL:
        curve = [dict(frac_labelled=0.2 + 0.05 * i, test_macro_f1=0.4 + 0.02 * i,
                      queried_per_class={c: int(rng.integers(1, 9)) for c in CLASSES}) for i in range(7)]
        return dict(curve=curve, rounds=6, query_size=20, initial_labelled=80, n_labelled=200)
    if s in ("selftrain", "st_cwl"):
        rounds = [dict(test_macro_f1=0.5)] + [dict(n_pseudo=30 * i, pseudo_acc=0.9, test_macro_f1=0.5 + 0.01 * i,
                                                   pseudo_f1_per_class={c: 0.8 for c in CLASSES}) for i in (1, 2)]
        return dict(rounds=rounds, selected_iteration=1)
    return {}


def write_results(root, conditions, rng, accuracy, ext):
    """A results folder as run_experiments.py leaves it. conditions: {model: [condition, ...]}."""
    os.makedirs(root, exist_ok=True)
    for name, e in ext.items():
        e[["image_id", "dx", "cluster_id"]].to_csv(os.path.join(root, f"external_{name}.csv"), index=False)
        if "site" in e.columns:
            e.to_csv(os.path.join(root, f"external_{name}_meta.csv"), index=False)
    truth = {name: e.dx.map({c: i for i, c in enumerate(CLASSES)}).values for name, e in ext.items()}
    for k in range(N_FOLDS):
        y = np.tile(np.arange(C), 20)
        ids = np.array([f"HAM_f{k}_{i:04d}" for i in range(len(y))])
        lesions = np.array([f"HAM_L{k}_{i // 2:04d}" for i in range(len(y))])
        for m, conds in conditions.items():
            d = os.path.join(root, f"fold{k}", m)
            os.makedirs(d, exist_ok=True)
            for s in conds:
                acc = accuracy(s)
                np.savez_compressed(os.path.join(d, f"{s}.npz"), probs=probs_for(rng, y, acc), y=y, image_id=ids,
                                    lesion_id=lesions, **{f"ext_{n}": probs_for(rng, t, acc) for n, t in truth.items()})
                info = dict(fold=k, model=m, strategy=s, train_seconds=60.0, extras=extras_for(s, rng))
                if s == "baseline":
                    info["history"] = dict(epoch=[1, 2], train_loss=[1.0, 0.8], val_loss=[1.1, 0.9], train_acc=[0.5, 0.6],
                                           val_acc=[0.5, 0.55], val_macro_f1=[0.3, 0.4], best_epoch=2)
                json.dump(info, open(os.path.join(d, f"{s}.json"), "w"))


def run_analysis(monkeypatch, res, seeds, cache, bootstrap):
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--results", res, "--cache-dir", cache, "--seed-noise", seeds,
                                      "--lr-selection", os.path.join(res, "no_selection.json"),
                                      "--bootstrap", str(bootstrap)])
    analyze.main()
    out = os.path.join(res, "analysis")
    read = lambda name: pd.read_csv(os.path.join(out, name))
    return dict(out=out, internal=read("comparisons_internal.csv"), external=read("comparisons_external.csv"),
                runs=read("per_run_metrics.csv"), shift=read("external_prior_shift.csv"),
                values=json.load(open(os.path.join(out, "values.json"), encoding="utf-8")),
                gaps=json.load(open(os.path.join(out, "analysis_gaps.json"))))


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    res, seeds, cache = (str(root / n) for n in ("main", "seed_noise", "cache"))
    rng, ext = np.random.default_rng(0), external_sets()
    conditions = {MODELS[0]: stats.FULL_CONDITIONS + BUDGET_STRATEGIES, MODELS[1]: stats.FULL_CONDITIONS}
    write_results(res, conditions, rng, lambda s: ACC.get(s, 0.55), ext)
    for seed, acc in zip(EXTRA_TRAIN_SEEDS, (0.49, 0.50, 0.51)):
        write_results(os.path.join(seeds, f"seed{seed}"), {m: ["baseline"] for m in MODELS}, rng, lambda s: acc, ext)
    for k in range(N_FOLDS):                                 # what run_experiments.py writes for diffusion_sd
        json.dump({c: dict(n_real=50, n_generated=100, fid=80.0 + k, kid=0.02, nn_ssim=0.31, nn_lpips=0.52,
                           frac_nn_ssim_above_threshold=0.01, train_seconds=600.0, sample_seconds=300.0)
                   for c in CLASSES if c != "nv"}, open(os.path.join(res, f"diffusion_sd_report_fold{k}.json"), "w"))
    os.makedirs(os.path.join(cache, "diffusion_sd_fold0"))
    for c in CLASSES:
        np.save(os.path.join(cache, "diffusion_sd_fold0", f"{c}_examples.npy"), np.zeros((8, 16, 16, 3), np.uint8))
    cfg = Config()
    cfg.n_folds, cfg.folds, cfg.models, cfg.budget_models = N_FOLDS, list(range(N_FOLDS)), MODELS, MODELS[:1]
    write_process_config(res, cfg, dict(sd_config=dict(lora_rank=16, train_steps=4000)))
    mp = pytest.MonkeyPatch()
    try:
        # 700 resamples: the smallest bootstrap p (1/700) stays below 0.05 after Holm in a family of 32
        yield dict(run_analysis(mp, res, seeds, cache, 700), res=res, seeds=seeds, cache=cache)
    finally:
        mp.undo()


def test_diffusion_sd_is_tested_like_every_other_full_label_condition(results):
    i, e = results["internal"], results["external"]
    full = [s for s, _ in stats.FULL_FAMILY]
    assert "diffusion_sd" in full and len(full) == 8 and results["gaps"] == []
    f1 = i[i.family == "F1"]
    for m in MODELS:
        assert list(f1[f1.model == m].strategy) == full and set(f1.reference) == {"baseline"}
    for fam in ("E1", "E1-em", "E1-BCN", "E1-BCN-em", "E1-MSK", "E1-MSK-em", "E2", "E3", "E3-em"):
        g = e[e.family == fam]
        assert len(g) == 16 and set(g.reference) == {"baseline"} and set(g.family_size) == {32}, fam
        for m in MODELS:
            assert list(g[g.model == m].strategy) == full, (fam, m)
    # the decision rule applies to it: a clear gain over the baseline is found inside and on the multi-class sets
    # (PH2 has 60 images here and a wide seed-noise floor: the comparison is made and need not count)
    assert (e[(e.strategy == "diffusion_sd") & (e.family == "E2")].delta > 0).all()
    for table, fams in ((i, ["F1"]), (e, ["E1", "E3", "E1-BCN-em"])):
        rows = table[(table.strategy == "diffusion_sd") & table.family.isin(fams)]
        assert len(rows) == len(fams) * len(MODELS) and rows.meaningful.all() and (rows.delta > 0.1).all()
        assert (rows.p_boot_holm < 0.05).all() and (rows.delta.abs() > rows.floor).all()
    for m in MODELS:                                                     # the other conditions: 0.55 against 0.50
        g = f1[f1.model == m].set_index("strategy").delta
        assert g.idxmax() == "diffusion_sd" and g.drop("diffusion_sd").max() < g["diffusion_sd"] / 2


def test_conditions_outside_the_protocol_are_described_and_never_tested(results):
    i, e, runs = results["internal"], results["external"], results["runs"]
    outside = {"diffusion", "dcgan", "balanced_softmax"}
    assert outside <= set(runs.strategy) and "diffusion_sd" in set(runs.strategy)
    assert not outside & (set(i.strategy) | set(i.reference) | set(e.strategy) | set(e.reference))
    V = results["values"]
    assert "DIF_EFF_MF1" in V and "DSD_EFF_MF1" in V and "DSD_CNX_MF1" in V       # both are in the descriptive tables
    assert "CMP_DSDvsBASE_EFF" in V and "CMP_DIFvsBASE_EFF" not in V and "ECMP_ISIC2019_DIF_EFF" not in V
    assert set(results["shift"].strategy) >= outside | {"diffusion_sd", "sup50"}  # macro-F1 under the three priors


def test_values_sentences_figures_and_supplement_name_diffusion_sd(results):
    V, out = results["values"], results["out"]
    assert V["CMP_DSDvsBASE_EFF"].split("\n")[0].endswith("*") and V["CMP_DSDvsBASE_CNX"].split("\n")[0].endswith("*")
    for key in ("ECMP_ISIC2019_DSD_EFF", "ECMP_PH2_DSD_CNX", "ECMP_DERM7PT_DSD_EFF", "ECMP_ISIC2019_MSK_EM_DSD_CNX",
                "PS_ISIC2019_ALL_EM_DSD_EFF", "PS_DERM7PT_ALL_ORACLE_DSD_CNX", "RANK_DSD", "TIME_DSD", "PCF1_DSD_MEL",
                "EXT_ISIC2019_DSD_MF1", "EXT_D_DSD", "Q_DSD_MEL_FID", "Q_DSD_MEL_NN_LPIPS", "Q_DSD_MEAN_KID",
                "Q_DSD_MEAN_FRAC_NN_SSIM_ABOVE_THRESHOLD", "Q_DSD_MINUTES"):
        assert key in V, key
    assert V["Q_DSD_MEAN_FID"] == "80.5" and V["Q_DSD_MEAN_KID"] == "20.0" and V["Q_DSD_MEL_NGEN"] == "100"
    assert V["Q_DSD_MEAN_FRAC_NN_SSIM_ABOVE_THRESHOLD"] == "1.0" and V["Q_DSD_MINUTES"] == "90.0"
    assert V["TXT_DSDvsBASE"].startswith("Stable Diffusion augmentation improved macro-F1 significantly over standard "
                                         "training for 2 of 2 architectures")
    assert V["TXT_TOP_FULL"] == "Stable Diffusion augmentation" and V["TXT_TOP_FULL_SIG"] == "2 of 2"
    assert V["N_CMP_FULL"] == "16" and V["N_CMP_ISIC2019"] == "16" and V["N_COUNT_ISIC2019"] == "2"
    assert V["N_ANALYSIS_GAPS"] == "0" and V["N_PROCESSES"] == "1"
    for fig in ("effects_full", "effects_budget", "per_class_f1", "external", "synthetic_examples", "roc"):
        assert os.path.getsize(os.path.join(out, f"fig_{fig}.png")) > 0, fig
    doc = Document(os.path.join(out, "Supplementary_Material.docx"))
    heads = [p.text for p in doc.paragraphs]
    for n in (1, 2, 3, 4, 6, 7, 8, 9, 10, 12):
        assert any(h.startswith(f"Table S{n}.") for h in heads), n
    table = lambda first, second: next(t for t in doc.tables if [c.text for c in t.rows[0].cells][:2] == [first, second])
    name = "Stable Diffusion + LoRA aug."
    s1 = {row.cells[1].text for row in table("Model", "Condition").rows[1:]}
    assert {name, "DDPM aug.", "DCGAN aug.", "Baseline"} <= s1
    s3 = [[c.text for c in row.cells] for row in table("Family", "Model").rows[1:]]
    assert [r[8] for r in s3 if r[2] == name] == ["yes", "yes"] and not any(r[2] == "DDPM aug." for r in s3)
    s7 = [[c.text for c in row.cells] for row in table("Family", "Set").rows[1:]]
    assert sum(r[6] == name and r[7] == "Baseline" for r in s7) == 9 * len(MODELS)
    s6 = pd.read_csv(os.path.join(out, "process_configs.csv"))            # the settings of diffusion_sd are in Table S6
    assert json.loads(s6[s6.setting == "sd_config"].value.iloc[0]) == dict(lora_rank=16, train_steps=4000)


def test_label_budget_comparisons_are_made_on_every_external_set(results):
    e, V = results["external"], results["values"]
    budget = e[e.regime == "budget"]
    want = {"EB1", "EB1-em", "EB1-BCN", "EB1-BCN-em", "EB1-MSK", "EB1-MSK-em", "EB2", "EB3", "EB3-em"}
    assert set(budget.family) == want and set(e[e.regime == "full"].family) == {f.replace("EB", "E") for f in want}
    pairs = [f"{s} vs {r}" for s, r in stats.BUDGET_FAMILY]
    for fam, g in budget.groupby("family"):
        assert list(g.strategy + " vs " + g.reference) == pairs, fam     # the 9 comparisons of F2
        assert set(g.model) == {MODELS[0]} and set(g.family_size) == {27} and not g.pre_registered.any()
        assert g.p_boot_holm.values == pytest.approx(stats.holm(g.p_boot.values, 27))
    assert set(budget[budget.family == "EB2"].metric) == {"mel_auc"} and set(budget[budget.family == "EB1"].metric) == {"macro_f1"}
    unit = budget.groupby("family").bootstrap_unit.first()
    assert unit["EB1"] == "lesion+image" and unit["EB2"] == "image" and unit["EB3"] == "image"
    # the floor of a label-budget comparison is the one of its set, site and adjustment (the full-label baseline)
    full = e[e.regime == "full"]
    for key, g in budget.groupby(["dataset", "site", "adjustment"]):
        ref = full[(full.dataset == key[0]) & (full.site == key[1]) & (full.adjustment == key[2]) & (full.model == MODELS[0])]
        assert g.floor.notna().all() and set(g.floor) == set(ref.floor), key
    # st_cwl (0.85) against sup50 (0.45) and against selftrain (0.55): two different comparisons, both found
    for ref, key in (("sup50", "STCvsSUP"), ("selftrain", "STCvsST")):
        rows = budget[(budget.strategy == "st_cwl") & (budget.reference == ref) & budget.family.isin(["EB1", "EB2", "EB3"])]
        assert len(rows) == 3 and (rows.delta > 0).all() and rows[rows.family != "EB2"].meaningful.all()
        for cell in ("ISIC2019", "DERM7PT", "ISIC2019_BCN_EM"):
            assert V[f"ECMP_BUDGET_{cell}_{key}_EFF"].split("\n")[0].endswith("*"), (cell, key)
        assert f"ECMP_BUDGET_PH2_{key}_EFF" in V and f"ECMP_BUDGET_PH2_{key}_EFF_PBS" in V
    assert V["N_CMP_BUDGET_ISIC2019"] == "9" and V["N_COUNT_BUDGET_ISIC2019"] == "2" and V["BOOT_UNIT_BUDGET_PH2"] == "image"
    assert "ECMP_BUDGET_ISIC2019_STCvsSUP_CNX" not in V                  # a backbone without label-budget runs
    doc = Document(os.path.join(results["out"], "Supplementary_Material.docx"))
    s7 = next(t for t in doc.tables if [c.text for c in t.rows[0].cells][:2] == ["Family", "Set"])
    assert [c.text for c in s7.rows[0].cells][6:8] == ["Condition", "Reference"]
    rows = [[c.text for c in row.cells] for row in s7.rows[1:]]
    assert sum(r[0] == "EB2" for r in rows) == 9 and ["Self-training + CWL", "Self-training"] in [r[6:8] for r in rows if r[0] == "EB3"]


def test_without_diffusion_sd_results_the_gap_is_named_and_diffusion_does_not_take_its_place(results, monkeypatch, tmp_path):
    """A folder of runs made before diffusion_sd existed: F1 and the E families lack one comparison per backbone."""
    import shutil
    res = str(tmp_path / "main")
    shutil.copytree(results["res"], res, ignore=shutil.ignore_patterns("analysis", "diffusion_sd*"))
    r = run_analysis(monkeypatch, res, results["seeds"], str(tmp_path / "no_cache"), 40)
    assert "diffusion_sd" not in set(r["runs"].strategy) and "diffusion" in set(r["runs"].strategy)
    assert "diffusion" not in set(r["internal"].strategy) | set(r["external"].strategy)
    assert set(r["internal"][r["internal"].family == "F1"].family_size) == {32}        # the family does not shrink
    assert "family F1: 14 of 16 comparisons (runs or external predictions are missing)" in r["gaps"]
    assert "family E3-em: 14 of 16 comparisons (runs or external predictions are missing)" in r["gaps"]
    assert not any(g.startswith("family F2") or g.startswith("family EB") for g in r["gaps"])
    assert r["values"]["N_ANALYSIS_GAPS"] == str(len(r["gaps"])) == "10"
