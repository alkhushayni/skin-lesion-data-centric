"""analyze.py from run files to the supplement, on a small made-up results folder (no training).

The folder holds what run_experiments.py writes: one .npz/.json per fold, backbone and condition with the
test and external probabilities, the external label files, the quality reports of the generators, one
process record and the baseline of the 3 extra seeds. It holds `diffusion_sd` (the synthetic-image condition
of the protocol, Deviation 1 of the plan), the conditions outside the protocol (`diffusion`, `dcgan`,
`balanced_softmax`) and, for one backbone, every label-budget condition at the three budgets (files named
<condition>_b10 / _b25 / _b50), also the four conditions that are outside the protocol.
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
from config import AL_STRATEGIES, CLASSES, Config, DEFAULT_LABEL_BUDGETS, EXTRA_TRAIN_SEEDS, parse_run_name
from runinfo import write_process_config

C = len(CLASSES)
N_FOLDS = 2
MODELS = ["efficientnet_b0", "convnext_tiny"]           # the first one also runs the label-budget conditions
# accuracy of the made-up predictions; every other run: 0.55. At the 10 % budget fixmatch_da is far better than
# its reference sup_b10 (a gain); at the 50 % budget the reference sup_b50 is far better than the two
# semi-supervised conditions (two losses). Against the reference of another budget neither would show.
ACC = {"baseline": 0.50, "diffusion_sd": 0.90, "fixmatch_da_b10": 0.90, "sup_b50": 0.90}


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
    cond, budget = parse_run_name(s)
    if cond in AL_STRATEGIES:
        curve = [dict(frac_labelled=budget * (0.5 + i / 12), test_macro_f1=0.4 + 0.02 * i,
                      queried_per_class={c: int(rng.integers(1, 9)) for c in CLASSES}) for i in range(7)]
        return dict(curve=curve, rounds=6, query_size=20, initial_labelled=int(400 * budget), n_labelled=int(800 * budget))
    if cond in ("selftrain", "st_cwl"):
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
    conditions = {MODELS[0]: stats.CONDITIONS, MODELS[1]: stats.FULL_CONDITIONS}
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
        # 1000 resamples: the smallest bootstrap p (1/1000) stays below 0.05 after Holm in a family of 45
        yield dict(run_analysis(mp, res, seeds, cache, 1000), res=res, seeds=seeds, cache=cache)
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
    assert set(results["shift"].strategy) >= outside | {"diffusion_sd", "sup_b50"}  # macro-F1 under the three priors
    # the label-budget conditions outside the protocol: in the descriptive tables at every budget, in no test
    extra = {f"{s}_b{p}" for s in ("fixmatch", "st_cwl", "al_lc", "al_cwl") for p in (10, 25, 50)}
    assert extra <= set(runs.strategy) and extra <= set(results["shift"].strategy)
    assert not extra & (set(i.strategy) | set(i.reference) | set(e.strategy) | set(e.reference))
    assert "FXM_B50_EFF_MF1" in V and "CMP_FXM_B50vsSUP_B50_EFF" not in V and "CMP_FDA_B50vsSUP_B50_EFF" in V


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
    assert V["N_CMP_FULL"] == "16" and V["N_CMP_ISIC2019"] == "16"
    # the count is the one of the table: the two diffusion_sd comparisons, and whichever of the small real gains
    # of this made-up folder (0.55 against 0.50) pass the rule with these random draws
    e1 = results["external"][results["external"].family == "E1"]
    assert e1[e1.strategy == "diffusion_sd"].meaningful.all() and len(e1[e1.strategy == "diffusion_sd"]) == 2
    assert V["N_COUNT_ISIC2019"] == str(int(e1.meaningful.sum())) and int(V["N_COUNT_ISIC2019"]) >= 2
    assert V["N_ANALYSIS_GAPS"] == "0" and V["N_PROCESSES"] == "1"
    for fig in ("effects_full", "effects_budget", "per_class_f1", "external", "synthetic_examples", "roc",
                "active_learning", "self_training"):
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
    for fam, g in budget.groupby("family"):                   # a family is an external set, never a budget
        assert list(g.strategy + " vs " + g.reference) == pairs, fam     # the comparisons of F2: 5 at each budget
        assert g.groupby("label_budget").size().to_dict() == {b: 5 for b in DEFAULT_LABEL_BUDGETS}, fam
        assert set(g.model) == {MODELS[0]} and set(g.family_size) == {45} and not g.pre_registered.any()
        assert g.p_boot_holm.values == pytest.approx(stats.holm(g.p_boot.values, 45))
        for r in g.itertuples():                              # each against the reference of the same budget
            assert parse_run_name(r.strategy)[1] == parse_run_name(r.reference)[1] == r.label_budget
    assert set(budget[budget.family == "EB2"].metric) == {"mel_auc"} and set(budget[budget.family == "EB1"].metric) == {"macro_f1"}
    unit = budget.groupby("family").bootstrap_unit.first()
    assert unit["EB1"] == "lesion+image" and unit["EB2"] == "image" and unit["EB3"] == "image"
    # the floor of a label-budget comparison is the one of its set, site and adjustment (the full-label baseline)
    full = e[e.regime == "full"]
    for key, g in budget.groupby(["dataset", "site", "adjustment"]):
        ref = full[(full.dataset == key[0]) & (full.site == key[1]) & (full.adjustment == key[2]) & (full.model == MODELS[0])]
        assert g.floor.notna().all() and set(g.floor) == set(ref.floor), key
    # fixmatch_da at 10 % (0.90) against sup at 10 % (0.55): a gain. The two semi-supervised conditions at 50 %
    # (0.55) against sup at 50 % (0.90): losses. Each is found only because the reference is the one of its budget.
    main = budget[budget.family.isin(["EB1", "EB2", "EB3"])]
    for strategy, ref, key, sign in (("fixmatch_da_b10", "sup_b10", "FDA_B10vsSUP_B10", 1),
                                     ("selftrain_b50", "sup_b50", "ST_B50vsSUP_B50", -1),
                                     ("fixmatch_da_b50", "sup_b50", "FDA_B50vsSUP_B50", -1)):
        rows = main[main.strategy == strategy]
        assert len(rows) == 3 and set(rows.reference) == {ref} and (sign * rows.delta > 0).all()
        assert rows[rows.family != "EB2"].meaningful.all()
        for cell in ("ISIC2019", "DERM7PT", "ISIC2019_BCN_EM"):
            assert V[f"ECMP_BUDGET_{cell}_{key}_EFF"].split("\n")[0].endswith("*"), (cell, key)
        assert f"ECMP_BUDGET_PH2_{key}_EFF" in V and f"ECMP_BUDGET_PH2_{key}_EFF_PBS" in V
    rest = main[~main.strategy.isin(["fixmatch_da_b10", "selftrain_b50", "fixmatch_da_b50"]) & (main.family != "EB2")]
    assert len(rest) == 24 and not rest.meaningful.any()     # 0.55 against 0.55 at every budget: nothing counts
    assert V["N_CMP_BUDGET_ISIC2019"] == "15" and V["N_COUNT_BUDGET_ISIC2019"] == "3" and V["BOOT_UNIT_BUDGET_PH2"] == "image"
    assert "ECMP_BUDGET_ISIC2019_FDA_B10vsSUP_B10_CNX" not in V          # a backbone without label-budget runs
    doc = Document(os.path.join(results["out"], "Supplementary_Material.docx"))
    s7 = next(t for t in doc.tables if [c.text for c in t.rows[0].cells][:2] == ["Family", "Set"])
    head = [c.text for c in s7.rows[0].cells]
    assert head[6:8] == ["Condition", "Reference"] and head[-1] == "Label budget"
    rows = [[c.text for c in row.cells] for row in s7.rows[1:]]
    assert sum(r[0] == "EB2" for r in rows) == 15
    assert ["Self-training (50%)", "Supervised (50%)", "50%"] in [r[6:8] + r[-1:] for r in rows if r[0] == "EB3"]
    assert ["AL: BALD (10%)", "Random sampling (10%)", "10%"] in [r[6:8] + r[-1:] for r in rows if r[0] == "EB1"]
    assert {r[-1] for r in rows if r[0] == "E1"} == {"–"}                # a full-label comparison has no budget


def test_internal_label_budget_family_holds_every_budget_with_its_own_reference(results):
    i, V = results["internal"], results["values"]
    f2 = i[i.family == "F2"]
    assert list(zip(f2.strategy, f2.reference)) == stats.BUDGET_FAMILY and set(f2.model) == {MODELS[0]}
    assert set(f2.family_size) == {45} and f2.groupby("label_budget").size().to_dict() == {b: 5 for b in DEFAULT_LABEL_BUDGETS}
    assert f2.p_boot_holm.values == pytest.approx(stats.holm(f2.p_boot.values, 45))      # one family over the budgets
    assert set(f2.reference) == {f"{r}_b{p}" for r in ("sup", "random") for p in (10, 25, 50)}
    counted = f2[f2.meaningful].set_index("strategy").delta
    assert set(counted.index) == {"fixmatch_da_b10", "selftrain_b50", "fixmatch_da_b50"}
    assert counted["fixmatch_da_b10"] > 0.1 and counted["selftrain_b50"] < -0.1 and counted["fixmatch_da_b50"] < -0.1
    assert i[i.family == "F1"].label_budget.isna().all()
    # values.json: a label-budget run has the key of its condition and its budget
    assert V["LABEL_BUDGETS"] == "10%, 25%, 50%" and V["N_CMP_BUDGET"] == "15" and V["N_CMP_FULL"] == "16"
    assert V["CMP_FDA_B10vsSUP_B10_EFF"].split("\n")[0].endswith("*")
    assert not V["CMP_FDA_B25vsSUP_B25_EFF"].split("\n")[0].endswith("*")
    for key in ("SUP_B10_EFF_MF1", "ALB_B25_EFF_MF1", "FDA_B50_MEAN_MF1", "RANK_ALB_B10", "RANK_SUP_B50", "PCF1_ST_B25_MEL",
                "MINSHARE_ALB_B50", "MINSHARE_RND_B10", "AL_ROUNDS_B10", "AL_QUERY_B25", "AL_INIT_N_B50", "AL_FINAL_N_B50",
                "ST_NPSEUDO_IT1_B10", "ST_SEL_ITER_MEDIAN_B25", "ST_SEL_ITER_RANGE_B50", "EXT_ISIC2019_ALS_B10_MF1",
                "PS_ISIC2019_ALL_EM_SUP_B25_EFF", "TXT_FDA_B10vsSUP_B10", "TXT_ALB_B50vsRND_B50", "TXT_FAM_SEMI_B10",
                "TXT_FAM_AL_B25", "TXT_FAM_AL_B50", "TXT_ABS_BUDGET_B10", "TXT_ABS_BUDGET_B50", "TXT_TOP_BUDGET_B25"):
        assert key in V, key
    assert V["AL_INIT_N_B10"] == "40" and V["AL_FINAL_N_B50"] == "400" and V["AL_ROUNDS_B25"] == "6"
    assert V["TXT_FDA_B10vsSUP_B10"].startswith("FixMatch with distribution alignment improved macro-F1 significantly "
                                                "over supervised training on the same 10% of the labels for 1 of 1")
    assert V["TXT_ST_B50vsSUP_B50"].startswith("Self-training reduced macro-F1 significantly relative to supervised "
                                               "training on the same 50% of the labels")
    assert "random sampling at the 25% budget" in V["TXT_FAM_AL_B25"] and V["TXT_ABS_BUDGET_B10"].startswith("With 10% of the labels")
    assert not any(k in V for k in ("AL_ROUNDS", "ST_SEL_ITER_MEDIAN", "TXT_ABS_BUDGET", "CMP_STvsSUP_EFF"))   # no key without a budget
    doc = Document(os.path.join(results["out"], "Supplementary_Material.docx"))
    table = lambda first, second: next(t for t in doc.tables if [c.text for c in t.rows[0].cells][:2] == [first, second])
    s1 = {row.cells[1].text for row in table("Model", "Condition").rows[1:]}
    assert {"Supervised (10%)", "AL: BALD (25%)", "FixMatch + distr. alignment (50%)", "FixMatch (50%)", "Baseline"} <= s1
    s3 = table("Family", "Model")
    assert [c.text for c in s3.rows[0].cells][-1] == "Label budget"
    rows = [[c.text for c in row.cells] for row in s3.rows[1:]]
    assert [r[2:4] + r[8:9] + r[-1:] for r in rows if r[0] == "F2"][:2] == [
        ["Self-training (10%)", "Supervised (10%)", "no", "10%"],
        ["FixMatch + distr. alignment (10%)", "Supervised (10%)", "yes", "10%"]]
    assert sum(r[0] == "F2" for r in rows) == 15 and {r[-1] for r in rows if r[0] == "F1"} == {"–"}


def test_a_label_budget_file_without_its_budget_is_named_and_left_out(results, monkeypatch, tmp_path, capsys):
    """A results folder written before the budgets existed (sup50.json, selftrain.json): the analysis cannot
    know the budget of such a file. It says so and tests nothing with it."""
    import shutil
    res = str(tmp_path / "main")
    shutil.copytree(results["res"], res, ignore=shutil.ignore_patterns("analysis", "*_b10.*", "*_b25.*"))
    for k in range(N_FOLDS):
        d = os.path.join(res, f"fold{k}", MODELS[0])
        for old in ("sup50", "selftrain"):
            shutil.copyfile(os.path.join(d, "sup_b50.npz"), os.path.join(d, old + ".npz"))
            info = json.load(open(os.path.join(d, "sup_b50.json")))
            json.dump(dict(info, strategy=old), open(os.path.join(d, old + ".json"), "w"))
    r = run_analysis(monkeypatch, res, results["seeds"], str(tmp_path / "no_cache"), 40)
    printed = capsys.readouterr().out
    assert "a label-budget condition whose file name has no budget): selftrain, sup50" in printed
    i, e = r["internal"], r["external"]
    assert not {"sup50", "selftrain"} & (set(i.strategy) | set(i.reference) | set(e.strategy) | set(e.reference))
    assert not {"sup50", "selftrain"} & set(r["shift"].strategy)
    # only the 50 % budget is in this folder: its 5 comparisons are made, the family keeps its size, the gap is named
    f2 = i[i.family == "F2"]
    assert len(f2) == 5 and set(f2.label_budget) == {0.50} and set(f2.family_size) == {45}
    assert f2.p_boot_holm.values == pytest.approx(stats.holm(f2.p_boot.values, 45))
    assert "family F2: 5 of 15 comparisons (runs or external predictions are missing)" in r["gaps"]
    assert r["values"]["LABEL_BUDGETS"] == "50%"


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
