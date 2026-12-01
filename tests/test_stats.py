"""stats.py: the pre-registered statistics (ANALYSIS_PLAN.md sections 6 and 7) and those of Amendment 1."""
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd
import pytest

import stats
from config import (BUDGET_STRATEGIES, CLASSES, Config, DEFAULT_FULL_STRATEGIES, DEFAULT_LABEL_BUDGETS,
                    EXTRA_TRAIN_SEEDS, parse_run_name, run_name)
from stats import (BUDGET_FAMILY, BUDGET_PAIRS, EXTERNAL_FAMILIES, FULL_FAMILY, PLAN_FAMILIES, compare_external, compare_internal,
                   decide, em_prior_adaptation, external_views, family_id, holm, meaningful, paired_test,
                   prior_correction, prior_shift_tables, scope_key, statistic, write_comparisons)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = open(os.path.join(ROOT, "ANALYSIS_PLAN.md"), encoding="utf-8").read().replace("\r\n", "\n")
ORIGINAL, AMENDMENTS = PLAN.split("## Amendment 1", 1)
# Amendment 2: the three label budgets and the conditions of the label-budget arm
AMENDMENT, AMENDMENT_2 = AMENDMENTS.split("## Amendment 2", 1)
BUDGET_RUNS = [run_name(s, b) for b in DEFAULT_LABEL_BUDGETS for s in BUDGET_STRATEGIES]   # every condition, every budget
C = len(CLASSES)


def amendment_2_row(family):
    line = next(l for l in AMENDMENT_2.splitlines() if l.startswith(f"| {family} "))
    return [c.strip() for c in line.strip("|").split("|")]


def pairs_of(comparisons):
    """[('a', 'ref'), ('b', 'ref'), ...] from the text "`a`, `b` vs `ref`; ..." of a family row."""
    pairs = []
    for group in comparisons.split(";"):
        left, right = group.split(" vs ")
        pairs += [(s, re.findall(r"`(\w+)`", right)[0]) for s in re.findall(r"`(\w+)`", left)]
    return pairs


def onehot(pred):
    return np.eye(C, dtype=np.float32)[pred]


# ---------------------------------------------------------------- Holm, decision rule, families
def test_holm_adjustment_by_hand():
    # sorted p: 0.01, 0.02, 0.03, 0.20 -> x4, x3, x2, x1 with a running maximum
    assert holm([0.03, 0.01, 0.20, 0.02]) == pytest.approx([0.06, 0.04, 0.20, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_holm_keeps_the_size_of_a_fixed_family_when_comparisons_are_missing():
    # 2 of a family of 32 are there: the missing 30 count as p = 1, so the factors are 32 and 31
    assert holm([0.001, 0.002], m=32) == pytest.approx([0.032, 0.062])
    assert holm([0.03, 0.01, 0.20, 0.02], m=4) == pytest.approx(holm([0.03, 0.01, 0.20, 0.02]))
    assert holm([0.03, 0.01], m=1) == pytest.approx([0.03, 0.02])            # never smaller than what is there


def test_decision_rule_needs_both_the_p_value_and_the_seed_noise_floor():
    assert meaningful(delta=0.030, p_holm=0.01, floor=0.020) is True
    assert meaningful(delta=-0.030, p_holm=0.01, floor=0.020) is True        # a loss counts by the same rule
    assert meaningful(delta=0.015, p_holm=0.01, floor=0.020) is False        # inside the seed noise
    assert meaningful(delta=0.030, p_holm=0.05, floor=0.020) is False        # p must be below 0.05
    assert meaningful(delta=0.030, p_holm=0.01, floor=float("nan")) is False  # no seed runs: nothing counts
    assert meaningful(delta=0.030, p_holm=0.01, floor=None) is False
    assert meaningful(delta=0.020, p_holm=0.01, floor=0.020) is False        # must exceed the floor


def plan_row(family):
    line = next(l for l in ORIGINAL.splitlines() if l.startswith(f"| {family} "))
    return [c.strip() for c in line.strip("|").split("|")]


def test_holm_families_match_the_analysis_plan():
    """The four families of section 6, read from the text of the plan: comparisons, backbones, size."""
    name, comparisons, backbones, size = plan_row("F1")
    conds = re.findall(r"`(\w+)`", comparisons)
    assert name == "F1 full-label, internal" and conds[-1] == "baseline"
    # the row of the tag names `diffusion`; Deviation 1 puts `diffusion_sd` in its place (the next test)
    assert "diffusion" in conds and stats.REPLACED == {"diffusion": "diffusion_sd"}
    assert FULL_FAMILY == [(stats.REPLACED.get(s, s), "baseline") for s in conds[:-1]] and len(FULL_FAMILY) == 8
    assert PLAN_FAMILIES["F1"]["size"] == int(size) == 32 == len(FULL_FAMILY) * int(backbones)

    # F2: the row of the tag (9 comparisons at one budget, 27) is replaced by Amendment 2 (the next test)
    name, comparisons, backbones, size = plan_row("F2")
    assert name == "F2 label-budget, internal" and len(pairs_of(comparisons)) == 9 and int(size) == 27
    assert "This replaces the row F2 of section 6 (9 comparisons, 27)" in " ".join(AMENDMENT_2.split())

    for fam, data, metric, phrase in (("E1", "isic2019", "macro_f1", "Delta macro-F1"),
                                      ("E2", "ph2", "mel_auc", "Delta melanoma AUC")):
        name, comparisons, backbones, size = plan_row(fam)
        assert "the 8 comparisons of F1" in comparisons and phrase in comparisons
        f = PLAN_FAMILIES[fam]
        assert (f["data"], f["metric"], f["pairs"], f["size"]) == (data, metric, FULL_FAMILY, int(size))
        assert EXTERNAL_FAMILIES[data] == metric and stats.family_id(data) == fam
    assert list(PLAN_FAMILIES) == ["F1", "F2", "E1", "E2"]    # the plan pre-registers these four and no other
    assert len(FULL_FAMILY) * len(Config().models) == 32 and len(BUDGET_FAMILY) * len(Config().budget_models) == 45
    assert EXTRA_TRAIN_SEEDS == [1, 2, 3] and DEFAULT_FULL_STRATEGIES[0] == "baseline"
    assert stats.N_BOOT == 2000 and "2000 resamples" in ORIGINAL and stats.ALPHA == 0.05


def test_label_budget_family_is_the_one_of_amendment_2():
    """Amendment 2: three budgets, 5 comparisons at each (against the reference of the same budget), 3
    backbones: F2 is one family of 45, read from the text of the amendment."""
    name, comparisons, budgets, backbones, size = amendment_2_row("F2")
    assert name == "F2 label-budget, internal" and "each at the same budget" in comparisons
    assert pairs_of(comparisons) == BUDGET_PAIRS and len(BUDGET_PAIRS) == 5
    assert int(budgets) == len(DEFAULT_LABEL_BUDGETS) == 3 and int(backbones) == len(Config().budget_models) == 3
    assert BUDGET_FAMILY == [(run_name(s, b), run_name(ref, b)) for b in DEFAULT_LABEL_BUDGETS for s, ref in BUDGET_PAIRS]
    assert PLAN_FAMILIES["F2"]["pairs"] is BUDGET_FAMILY
    assert PLAN_FAMILIES["F2"]["size"] == int(size) == 45 == len(BUDGET_PAIRS) * int(budgets) * int(backbones)
    for s, ref in BUDGET_FAMILY:                              # never across budgets
        assert parse_run_name(s)[1] == parse_run_name(ref)[1]
    text = " ".join(AMENDMENT_2.split())
    for phrase in ("10 %, 25 % and 50 %", "nothing is compared across budgets", "F2 is one family over the three budgets",
                   "stays one family per external set (EB1 ISIC 2019, EB2 PH2, EB3 Derm7pt)",
                   "half the budget, and not from less than 5 % of the training fold", "6 query rounds of equal size",
                   "end with the same number of labelled images", "whole lesions are drawn class by class from the "
                   "training fold only", "`<condition>_b<percent>`", "(45 each)",
                   "`st_cwl`, `fixmatch` (without distribution alignment), `al_lc` and `al_cwl` are no longer conditions of the protocol",
                   "no label-budget condition is trained with extra seeds", "over the last 128 batches",
                   "no result of a real run existed when this was written",
                   "the tag `analysis-plan-v2` still points to the text of sections 1 to 9",
                   # distribution alignment as in ReMixMatch (A2.2), the way fixmatch.py does it
                   "Normalize(q x p(y) / p~(y))", "The 128 entries start uniform",
                   "a batch is aligned with the mean of the batches before it",
                   "the class frequencies of the labelled subset of the training fold at that budget",
                   "It is not uniform", "Both terms of the ratio get 1e-6 added",
                   "the aligned probabilities are not sharpened"):
        assert phrase in text, phrase
    # an amendment made before any real experiment, worded as Amendment 1, not a deviation
    assert AMENDMENT_2.startswith(" (2026-12-01, before any real experiment was run)")
    assert "Deviation 2" not in PLAN and "deviation" not in AMENDMENT_2.lower()
    assert [h for h in re.findall(r"^### (Deviation \d+)", PLAN, re.M)] == ["Deviation 1"]
    assert re.findall(r"^### (A2\.\d) ", AMENDMENT_2, re.M) == ["A2.1", "A2.2", "A2.3", "A2.4", "A2.5"]
    import fixmatch
    assert fixmatch.DA_EPS == 1e-6
    cfg = Config()
    assert (cfg.al_initial_share, cfg.al_min_initial_fraction, cfg.al_rounds, cfg.fixmatch_da_window) == (0.5, 0.05, 6, 128)
    assert "(5 %, 12.5 % and 25 % for the three budgets)" in text
    assert [cfg.al_initial_fraction(b) for b in DEFAULT_LABEL_BUDGETS] == [0.05, 0.125, 0.25]


def test_diffusion_sd_takes_the_place_of_diffusion_in_every_full_label_family():
    """Deviation 1: the same 8 conditions and 32 comparisons, whichever of the two names config.py lists."""
    full = [s for s, _ in FULL_FAMILY]
    assert full == ["cwl", "focal", "oversample", "diffusion_sd", "logit_adjusted_loss", "ldam_drw", "crt", "posthoc_la"]
    assert stats.PROTOCOL_FULL == ["baseline"] + full and "diffusion" not in stats.PROTOCOL_FULL
    assert ("diffusion_sd" in DEFAULT_FULL_STRATEGIES) != ("diffusion" in DEFAULT_FULL_STRATEGIES)   # one of the two
    for fam in ("F1", "E1", "E2"):
        assert PLAN_FAMILIES[fam]["pairs"] is FULL_FAMILY and PLAN_FAMILIES[fam]["size"] == 32
    for fam in ("E3", "E1-BCN-em", "E3-em"):
        assert stats.family_pairs(fam) is FULL_FAMILY and stats.family_size(fam) == 32
    # every condition has its place in the tables; those outside the protocol are described, never tested
    assert stats.CONDITIONS[:9] == stats.PROTOCOL_FULL and len(set(stats.CONDITIONS)) == len(stats.CONDITIONS)
    assert stats.FULL_CONDITIONS == stats.PROTOCOL_FULL + ["dcgan", "balanced_softmax", "diffusion"]
    # the runs of the tables: the full-label conditions, then every label-budget condition at every budget
    assert stats.CONDITIONS == stats.FULL_CONDITIONS + [run_name(s, b) for b in DEFAULT_LABEL_BUDGETS
                                                        for s in stats.BUDGET_CONDITIONS]
    assert set(stats.BUDGET_CONDITIONS) == set(BUDGET_STRATEGIES) and len(stats.CONDITIONS) == 12 + 11 * 3
    tested = {s for pair in FULL_FAMILY + BUDGET_FAMILY for s in pair}
    assert not tested & {"diffusion", "dcgan", "balanced_softmax"}
    import analyze
    import supplement
    conditions = {parse_run_name(s)[0] for s in stats.CONDITIONS}
    for names in (analyze.SKEY, analyze.SNAME, supplement.SNAME):
        assert conditions == set(names)
    assert len(set(analyze.SKEY.values())) == len(analyze.SKEY) and "diffusion_sd" in analyze.GENERATORS
    text = " ".join(AMENDMENT.split())
    assert "puts `diffusion_sd`" in text and "in the place of `diffusion` in F1, E1 and E2" in text
    assert "every family keeps 8 conditions and 32 comparisons" in text
    if "## 10. Deviations" in PLAN:                           # the deviation itself (it comes with the diffusion_sd code)
        assert "`diffusion_sd` takes the place of `diffusion` in the families F1, E1 and E2" in " ".join(PLAN.split())


def test_external_label_budget_families_are_the_ones_of_the_amendment():
    """A1.7: EB1, EB2, EB3 = the comparisons of F2 on the 3 label-budget backbones, on each external set
    (EB1 ISIC 2019, EB2 PH2, EB3 Derm7pt: one family per set, not per budget). Amendment 2: the comparisons
    of F2 are 5 at each of the 3 budgets, so each family holds 45."""
    rows = {}
    for line in AMENDMENT.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if re.match(r"\| EB\d ", line):
            rows[cells[0].split()[0]] = cells
    assert set(rows) == {"EB1", "EB2", "EB3"}
    for fam, data, metric, phrase in (("EB1", "isic2019", "macro_f1", "Delta macro-F1"),
                                      ("EB2", "ph2", "mel_auc", "Delta melanoma AUC"),
                                      ("EB3", "derm7pt", "macro_f1", "Delta macro-F1")):
        name, comparisons, backbones, size = rows[fam]                    # the row of A1.7: set and statistic
        assert "the 9 comparisons of F2" in comparisons and phrase in comparisons and "label-budget" in name
        assert stats.family_id(data, regime="budget") == fam and stats.EXTERNAL_METRIC[data] == metric
        assert stats.family_pairs(fam) is BUDGET_FAMILY and stats.family_regime(fam) == "budget"
        name2, comparisons2, budgets, backbones, size = amendment_2_row(fam)   # the row of Amendment 2: the size
        assert name2 == name and phrase in comparisons2
        assert "the 15 comparisons of F2 (5 at each budget)" in comparisons2
        assert stats.family_size(fam) == int(size) == 45 == len(BUDGET_FAMILY) * int(backbones)
        assert len(BUDGET_FAMILY) == 15 == len(BUDGET_PAIRS) * int(budgets)
        assert fam not in PLAN_FAMILIES
    ids = {family_id(d, s, a, "budget") for d, sites in (("isic2019", ["all", "BCN", "MSK"]), ("derm7pt", ["all"]))
           for s in sites for a in stats.PAIRED_ADJUSTMENTS}
    assert ids == {"EB1", "EB1-em", "EB1-BCN", "EB1-BCN-em", "EB1-MSK", "EB1-MSK-em", "EB3", "EB3-em"}
    for fam in ids:
        assert re.search(rf"\b{fam}\b", AMENDMENT), fam
        assert stats.family_size(fam) == 45 and stats.family_regime(fam) == "budget"
        assert fam in AMENDMENT_2 or fam in ("EB1", "EB3")                # the sensitivity families are named there
    assert stats.family_regime("F2") == "budget" and stats.family_regime("F1") == stats.family_regime("E1-em") == "full"
    assert stats.EXTERNAL_REGIMES["budget"]["size"] == 45 and stats.EXTERNAL_REGIMES["full"]["size"] == 32
    assert stats.REFERENCES == ["baseline", "random_b10", "random_b25", "random_b50", "sup_b10", "sup_b25", "sup_b50"]
    text = " ".join(AMENDMENT.split())
    for phrase in ("never replace it", "The seed-noise floor is the one of the same set",
                   "no label-budget condition is trained with extra seeds", "not counted as further gains or losses"):
        assert phrase in text, phrase


def test_amendment_families_are_the_ones_the_code_builds():
    assert AMENDMENT.startswith(" (2026-12-01, before any real experiment was run)")
    ids = {family_id(d, s, a) for d, sites in (("isic2019", ["all", "BCN", "MSK"]), ("derm7pt", ["all"]))
           for s in sites for a in stats.PAIRED_ADJUSTMENTS}
    assert ids == {"E1", "E1-em", "E1-BCN", "E1-BCN-em", "E1-MSK", "E1-MSK-em", "E3", "E3-em"}
    for fam in ids - {"E1"}:
        assert re.search(rf"\b{fam}\b", AMENDMENT), fam
        assert fam not in PLAN_FAMILIES and stats.family_size(fam) == 32
    assert stats.AMENDMENT_EXTERNAL == {"derm7pt": "macro_f1"} and stats.SITE_ANALYSES == {"isic2019": ["BCN", "MSK"]}
    assert scope_key("isic2019") == "isic2019" and scope_key("isic2019", "BCN", "em") == "isic2019/BCN/em"
    for phrase in ("Saerens", "mean class probability of its pooled", "1e-8", "never tested", "not counted"):
        assert phrase in AMENDMENT, phrase


def test_the_pre_registered_text_is_unchanged():
    """The plan starts with the text the tag analysis-plan-v2 points to; what follows is appended: Amendment 1
    and, once the diffusion_sd code is merged, the section of deviations."""
    r = subprocess.run(["git", "-C", ROOT, "show", "analysis-plan-v2:ANALYSIS_PLAN.md"], capture_output=True)
    if r.returncode != 0:
        pytest.skip("tag analysis-plan-v2 is not in this checkout")
    tagged = r.stdout.decode("utf-8").replace("\r\n", "\n")
    assert PLAN.startswith(tagged)
    appended = re.findall(r"^## .*$", PLAN[len(tagged):], re.M)
    assert "## Amendment 1 (2026-12-01, before any real experiment was run)" in appended
    assert "## Amendment 2 (2026-12-01, before any real experiment was run)" in appended
    assert set(appended) <= {"## Amendment 1 (2026-12-01, before any real experiment was run)",
                             "## Amendment 2 (2026-12-01, before any real experiment was run)",
                             "## 10. Deviations from the plan tagged `analysis-plan-v2`"}, appended
    # what main held before Amendment 2 (sections 1 to 10 and Amendment 1) is unchanged too: Amendment 2 is appended
    assert PLAN.index("## Amendment 2") > PLAN.index("### A1.8") > PLAN.index("## Amendment 1") > PLAN.index("## 10. Deviations")


# ---------------------------------------------------------------- paired bootstrap
def test_paired_bootstrap_detects_a_real_difference_and_not_a_copy():
    rng = np.random.default_rng(0)
    n = 700
    y = np.tile(np.arange(7), n // 7)
    ids = np.array([f"i{i}" for i in range(n)])
    lesions = np.array([f"l{i // 2}" for i in range(n)])                 # two images per lesion
    good = onehot(np.where(rng.random(n) < 0.9, y, (y + 1) % 7))
    bad = onehot(np.where(rng.random(n) < 0.6, y, (y + 1) % 7))
    A, B = (dict(probs=p, y=y, image_id=ids, lesion_id=lesions) for p in (good, bad))
    t = paired_test(A, B, 400, seed=1)
    assert t["delta"] > 0.2 and t["lo"] > 0 and t["p_boot"] == pytest.approx(1 / 400)
    assert t["delta"] == pytest.approx(t["stat_strategy"] - t["stat_reference"])
    assert t["bootstrap_unit"] == "lesion" and t["n_clusters"] == n // 2 and t["n"] == n
    assert t["n10"] > t["n01"] and t["p_mcnemar"] < 1e-6                 # exact McNemar on the discordant pairs
    same = paired_test(A, dict(A), 400, seed=1)
    assert same["delta"] == 0 and same["p_boot"] == 1.0 and same["p_mcnemar"] == 1.0


def test_a_set_with_one_class_gives_no_interval_instead_of_a_crash():
    """Melanoma AUC does not exist without both classes (e.g. a label file read wrongly): no interval, p = 1."""
    rng = np.random.default_rng(0)
    y = np.full(40, CLASSES.index("nv"))
    ids = np.array([f"i{i}" for i in range(40)])
    A, B = (dict(probs=rng.dirichlet(np.ones(C), size=40), y=y, image_id=ids, lesion_id=ids) for _ in range(2))
    t = paired_test(A, B, 50, seed=0, metric="mel_auc")
    assert np.isnan(t["lo"]) and np.isnan(t["hi"]) and np.isnan(t["delta"]) and t["p_boot"] == 1.0
    assert not meaningful(t["delta"], 1.0, 0.01)


def test_exact_mcnemar_is_the_binomial_test_on_the_discordant_pairs():
    from scipy.stats import binom
    assert stats.mcnemar_exact(2, 9) == pytest.approx(2 * binom.cdf(2, 11, 0.5))
    assert stats.mcnemar_exact(0, 0) == 1.0 and stats.mcnemar_exact(5, 5) == pytest.approx(1.0)


def clustered_pair(rng, n_lesions=140, per_lesion=8):
    """Model A is right or wrong for a whole lesion at a time; model B is right for 60 % of the images."""
    y = np.repeat(np.arange(n_lesions) % 7, per_lesion)
    lesion = np.repeat(np.array([f"L{i:04d}" for i in range(n_lesions)]), per_lesion)
    ids = np.array([f"img{i:05d}" for i in range(len(y))])
    a_right = np.repeat(rng.random(n_lesions) < 0.7, per_lesion)
    b_right = rng.random(len(y)) < 0.6
    wrong = (y + 1) % 7
    return y, ids, lesion, onehot(np.where(a_right, y, wrong)), onehot(np.where(b_right, y, wrong))


def test_clustered_bootstrap_gives_wider_intervals_than_image_level_on_clustered_data():
    y, ids, lesion, pa, pb = clustered_pair(np.random.default_rng(3))
    by_lesion = paired_test(dict(probs=pa, y=y, image_id=ids, lesion_id=lesion),
                            dict(probs=pb, y=y, image_id=ids, lesion_id=lesion), 1000, seed=5)
    by_image = paired_test(dict(probs=pa, y=y, image_id=ids, lesion_id=ids),
                           dict(probs=pb, y=y, image_id=ids, lesion_id=ids), 1000, seed=5)
    assert by_lesion["delta"] == pytest.approx(by_image["delta"])        # same data, same point estimate
    w_lesion, w_image = by_lesion["hi"] - by_lesion["lo"], by_image["hi"] - by_image["lo"]
    assert w_lesion > 1.5 * w_image, (w_lesion, w_image)
    acc_lesion, acc_image = by_lesion["acc_hi"] - by_lesion["acc_lo"], by_image["acc_hi"] - by_image["acc_lo"]
    assert acc_lesion > 1.5 * acc_image
    assert (by_lesion["bootstrap_unit"], by_lesion["n_clusters"]) == ("lesion", 140)
    assert (by_image["bootstrap_unit"], by_image["n_clusters"]) == ("image", 140 * 8)
    assert by_lesion["lesion_id_coverage"] == 1.0 and by_image["lesion_id_coverage"] == 0.0


def test_bootstrap_unit_is_reported_for_a_set_with_lesions_for_part_of_the_images():
    y, ids, lesion, pa, pb = clustered_pair(np.random.default_rng(4), n_lesions=70, per_lesion=4)
    mixed = np.where(np.arange(len(y)) < len(y) // 2, lesion, ids)       # second half: no lesion_id
    t = paired_test(dict(probs=pa, y=y, image_id=ids, lesion_id=mixed, has_lesion=mixed != ids),
                    dict(probs=pb, y=y, image_id=ids, lesion_id=mixed), 100, seed=0)
    assert t["bootstrap_unit"] == "lesion+image" and t["lesion_id_coverage"] == pytest.approx(0.5)
    assert t["n_clusters"] == 35 + len(y) // 2


# ---------------------------------------------------------------- prior shift
def gaussian_posteriors(rng, n, prior, source_prior, sep=2.0):
    """n points of 7 unit Gaussians with class frequencies `prior`; exact posteriors under `source_prior`."""
    y = rng.choice(C, size=n, p=prior)
    x = rng.normal(size=(n, C)) + sep * np.eye(C)[y]
    logp = -0.5 * ((x[:, None, :] - sep * np.eye(C)[None]) ** 2).sum(2) + np.log(source_prior)
    p = np.exp(logp - logp.max(1, keepdims=True))
    return y, p / p.sum(1, keepdims=True)


SOURCE = np.array([0.03, 0.05, 0.11, 0.01, 0.11, 0.67, 0.02])            # about the HAM10000 class frequencies
TARGET = np.array([0.07, 0.25, 0.18, 0.02, 0.30, 0.15, 0.03])            # a shifted external set


def test_em_prior_adaptation_recovers_known_priors():
    rng = np.random.default_rng(0)
    y, p = gaussian_posteriors(rng, 20000, TARGET, SOURCE)
    q, prior, n_iter, converged = em_prior_adaptation(p, SOURCE)
    assert converged and 1 < n_iter < 10000
    assert prior.sum() == pytest.approx(1) and np.abs(prior - TARGET).max() < 0.015, prior
    assert np.abs(SOURCE - TARGET).max() > 0.5                           # the shift was large
    assert q.sum(1) == pytest.approx(np.ones(len(q)))
    oracle = prior_correction(p, SOURCE, TARGET)                         # the exact posteriors under the target prior
    assert np.abs(q - oracle).max() < 0.05
    f1 = lambda probs: statistic(y, probs, "macro_f1")
    assert f1(q) > f1(p) + 0.01 and f1(q) == pytest.approx(f1(oracle), abs=0.01)
    assert (q.argmax(1) == y).mean() > (p.argmax(1) == y).mean() + 0.03


def test_em_prior_adaptation_changes_nothing_without_shift():
    rng = np.random.default_rng(1)
    y, p = gaussian_posteriors(rng, 20000, SOURCE, SOURCE)
    q, prior, _, converged = em_prior_adaptation(p, SOURCE)
    assert converged and np.abs(prior - SOURCE).max() < 0.01
    # with the mean prediction as the source prior (the rule of Amendment 1) the fixed point is exact,
    # also for a classifier whose outputs are not posteriors under the label frequencies
    sharpened = p ** 2 / (p ** 2).sum(1, keepdims=True)
    q, prior, n_iter, converged = em_prior_adaptation(sharpened, sharpened.mean(0))
    assert converged and n_iter == 1 and prior == pytest.approx(sharpened.mean(0)) and q == pytest.approx(sharpened)


def test_oracle_correction_uses_the_true_class_frequencies_and_handles_an_absent_class():
    rng = np.random.default_rng(2)
    target = np.array([0.0, 0.2, 0.2, 0.1, 0.3, 0.15, 0.05])             # no akiec, as in Derm7pt
    y, p = gaussian_posteriors(rng, 3000, target, SOURCE)
    q, d = stats.adjust(p, "oracle", SOURCE, y)
    assert d["prior"] == pytest.approx(np.bincount(y, minlength=C) / len(y)) and d["prior"][0] == 0
    assert (q[:, 0] == 0).all() and q.sum(1) == pytest.approx(np.ones(len(q)))
    raw, d = stats.adjust(p, "raw")
    assert raw is not None and d == {} and (raw == p).all()


def test_macro_f1_on_a_set_without_a_class_is_the_mean_over_the_classes_it_has():
    y = np.array([1, 1, 2, 2, 4, 4, 5, 5])                               # no akiec, df, vasc
    pred = np.array([1, 1, 2, 0, 4, 4, 5, 5])                            # one bkl image called akiec
    present = np.unique(y)
    f1 = statistic(y, onehot(pred), "macro_f1", classes=present)
    assert f1 == pytest.approx((1 + 2 / 3 + 1 + 1) / 4)                  # the error costs bkl its recall
    assert statistic(y, onehot(pred), "macro_f1") == pytest.approx((1 + 2 / 3 + 1 + 1) / 7)   # all 7: absent ones are 0
    from metrics import compute_metrics
    m = compute_metrics(y, onehot(pred), present_only=True)
    assert m["macro_f1"] == pytest.approx(f1) and np.isnan(m["f1_akiec"]) and m["f1_bkl"] == pytest.approx(2 / 3)
    assert compute_metrics(y, onehot(pred))["macro_f1"] == pytest.approx((1 + 2 / 3 + 1 + 1) / 7)


# ---------------------------------------------------------------- the comparison tables
def fake_truth(rng, n, sites=None, lesions=True, classes=range(C)):
    y = rng.choice(list(classes), size=n)
    ids = np.array([f"x{i:05d}" for i in range(n)])
    cluster = np.where(np.arange(n) % 3 > 0, np.array([f"les{i // 3:04d}" for i in range(n)]), ids) if lesions else ids
    return dict(y=y, image_id=ids, lesion_id=cluster, has_lesion=cluster != ids,
                site=None if sites is None else np.array(sites)[np.arange(n) % len(sites)])


def fake_probs(rng, y, accuracy):
    p = rng.dirichlet(np.ones(C), size=len(y)) * 0.6
    right = rng.random(len(y)) < accuracy
    p[np.arange(len(y)), np.where(right, y, (y + 1) % C)] += 0.4
    return p / p.sum(1, keepdims=True)


@pytest.fixture(scope="module")
def external_tables():
    rng = np.random.default_rng(0)
    truths = {"isic2019": fake_truth(rng, 420, sites=["BCN", "MSK", "BCN", "unknown"]),
              "ph2": fake_truth(rng, 90, lesions=False, classes=[CLASSES.index("mel"), CLASSES.index("nv")]),
              "derm7pt": fake_truth(rng, 150, lesions=False, classes=range(1, C))}
    acc = {s: 0.55 + 0.04 * i for i, s in enumerate(stats.PROTOCOL_FULL)}
    probs = {(d, s): fake_probs(rng, t["y"], acc[s]) for d, t in truths.items() for s in stats.PROTOCOL_FULL}
    source = np.full(C, 1 / C)
    get_views = lambda d, m, s: external_views(d, truths[d], probs[(d, s)], source) if s in acc else None
    # B = 700: the smallest bootstrap p (1/700) is below 0.05 after Holm in a family of 32
    return truths, get_views, compare_external(get_views, ["efficientnet_b0"], B=700)


def test_external_comparisons_build_every_family_with_its_bootstrap_unit(external_tables):
    truths, get_views, e = external_tables
    assert set(e.family) == {"E1", "E1-em", "E1-BCN", "E1-BCN-em", "E1-MSK", "E1-MSK-em", "E2", "E3", "E3-em"}
    assert (e.groupby("family").size() == 8).all()                      # the 8 comparisons of F1, one backbone
    assert set(e[e.pre_registered].family) == {"E1", "E2"}
    assert set(e[e.family == "E2"].metric) == {"mel_auc"} and set(e[e.family == "E3"].metric) == {"macro_f1"}
    unit = e.groupby("family").bootstrap_unit.first()
    assert unit["E1"] == "lesion+image" and unit["E2"] == "image" and unit["E3"] == "image"
    n = e.groupby("family").n.first()
    assert n["E1"] == 420 and n["E1-BCN"] == 210 and n["E1-MSK"] == 105 and n["E3"] == 150   # 'unknown' is in no site
    assert set(e[e.family == "E1-BCN-em"].floor_scope) == {"isic2019/BCN/em"}
    assert set(e[e.family == "E1"].floor_scope) == {"isic2019"} and set(e.reference) == {"baseline"}
    views = get_views("derm7pt", "efficientnet_b0", "cwl")
    assert set(views) == {("all", "raw"), ("all", "em"), ("all", "oracle")} and 0 not in views[("all", "raw")]["classes"]
    assert set(get_views("ph2", "efficientnet_b0", "cwl")) == {("all", "raw")}   # no prior-shift analysis for PH2
    assert set(e.regime) == {"full"} and "diffusion_sd" in set(e.strategy) and "diffusion" not in set(e.strategy)


def test_label_budget_comparisons_on_the_external_sets_form_their_own_families():
    rng = np.random.default_rng(5)
    truths = {"isic2019": fake_truth(rng, 210, sites=["BCN", "MSK"]),
              "ph2": fake_truth(rng, 60, lesions=False, classes=[CLASSES.index("mel"), CLASSES.index("nv")]),
              "derm7pt": fake_truth(rng, 90, lesions=False, classes=range(1, C))}
    conds = stats.PROTOCOL_FULL + BUDGET_RUNS
    probs = {(d, s): fake_probs(rng, t["y"], 0.5 + 0.005 * i) for d, t in truths.items() for i, s in enumerate(conds)}
    asked = []
    def get_views(d, m, s):
        asked.append((d, m, s))
        # the second backbone has no fixmatch_da predictions at 25 %; the third has no label-budget runs at all
        if (m == "panderm" and s == "fixmatch_da_b25") or (m == "convnext_tiny" and s in BUDGET_RUNS):
            return None
        return external_views(d, truths[d], probs[(d, s)], np.full(C, 1 / C))
    e = compare_external(get_views, ["efficientnet_b0", "convnext_tiny"], B=30,
                         budget_models=["efficientnet_b0", "panderm"])
    full, budget = e[e.regime == "full"], e[e.regime == "budget"]
    assert set(full.family) == {"E1", "E1-em", "E1-BCN", "E1-BCN-em", "E1-MSK", "E1-MSK-em", "E2", "E3", "E3-em"}
    assert set(budget.family) == {f.replace("E", "EB", 1) for f in set(full.family)}
    assert set(budget.model) == {"efficientnet_b0", "panderm"} and set(full.model) == {"efficientnet_b0", "convnext_tiny"}
    assert not any(m == "convnext_tiny" and s in BUDGET_RUNS for _, m, s in asked)   # only the label-budget backbones
    # conditions outside the protocol (fixmatch, st_cwl, al_lc, al_cwl) are never asked for: they are not tested
    assert {parse_run_name(s)[0] for _, _, s in asked if s in BUDGET_RUNS} == \
        {"sup", "selftrain", "fixmatch_da", "random", "al_entropy", "al_bald", "al_coreset"}
    for fam, g in budget.groupby("family"):                   # a family is an external set, over all three budgets
        eff = g[g.model == "efficientnet_b0"]
        assert list(zip(eff.strategy, eff.reference)) == BUDGET_FAMILY, fam
        assert eff.groupby("label_budget").size().to_dict() == {0.10: 5, 0.25: 5, 0.50: 5}, fam
        for r in g.itertuples():                              # each comparison against the reference of its own budget
            assert parse_run_name(r.strategy)[1] == parse_run_name(r.reference)[1] == r.label_budget
        assert len(g[g.model == "panderm"]) == 14 and "fixmatch_da_b25" not in set(g[g.model == "panderm"].strategy)
        assert not g.pre_registered.any()
    assert full.label_budget.isna().all()
    assert set(budget[budget.family == "EB1-MSK-em"].floor_scope) == {"isic2019/MSK/em"}        # the floor of the set
    assert set(budget[budget.family == "EB2"].floor_scope) == {"ph2"} and set(budget[budget.family == "EB2"].metric) == {"mel_auc"}
    # the same condition at two budgets is two comparisons, each with its own reference and bootstrap seed
    two = budget[(budget.family == "EB1") & (budget.model == "efficientnet_b0")
                 & budget.strategy.isin(["al_bald_b10", "al_bald_b50"])]
    assert list(two.reference) == ["random_b10", "random_b50"] and two.delta.nunique() == 2
    floors = {(m, scope): 0.01 for m in ("efficientnet_b0", "convnext_tiny", "panderm") for scope in set(e.floor_scope)}
    d = decide(e, floors)
    assert set(d[d.regime == "budget"].family_size) == {45} and set(d[d.regime == "full"].family_size) == {32}
    g = d[d.family == "EB3"]
    assert g.p_boot_holm.values == pytest.approx(holm(g.p_boot.values, 45))                   # 29 of 45 are there
    assert stats.gaps(d, {"default": 2, "budget": 2}) == [
        f"family {fam}: 29 of 30 comparisons (runs or external predictions are missing)"
        for fam in ("EB1", "EB1-em", "EB1-BCN", "EB1-BCN-em", "EB1-MSK", "EB1-MSK-em", "EB2", "EB3", "EB3-em")]
    assert compare_external(get_views, ["efficientnet_b0"], B=5).regime.unique().tolist() == ["full"]   # no budget backbone


def test_every_comparison_table_gets_holm_within_its_family_and_the_meaningful_column(external_tables, tmp_path):
    _, get_views, e = external_tables
    none = decide(e, {})                                                 # no seed runs: nothing is meaningful
    assert not none.meaningful.any() and none.floor.isna().all() and (none.family_size == 32).all()
    floors = {("efficientnet_b0", scope): 0.02 for scope in set(e.floor_scope)}
    d = decide(e, floors)
    for fam, g in d.groupby("family"):
        assert g.p_boot_holm.values == pytest.approx(holm(g.p_boot.values, 32))
        assert g.p_mcnemar_holm.values == pytest.approx(holm(g.p_mcnemar.values, 32))
    expected = (d.p_boot_holm < 0.05) & (d.delta.abs() > 0.02)
    assert (d.meaningful == expected).all() and d.meaningful.any() and not d.meaningful.all()

    rng = np.random.default_rng(1)
    y = np.tile(np.arange(C), 60)
    ids = np.array([f"i{i}" for i in range(len(y))])
    les = np.array([f"HAM_{i // 2}" for i in range(len(y))])
    pooled = {s: dict(probs=fake_probs(rng, y, 0.5 + 0.005 * i), y=y, image_id=ids, lesion_id=les)
              for i, s in enumerate(stats.CONDITIONS)}
    i = decide(compare_internal(lambda m, s: pooled[s], lambda m, s: s != "fixmatch_da_b25", ["efficientnet_b0"],
                                ["efficientnet_b0"], B=40), {("efficientnet_b0", "internal"): 0.01})
    assert set(i.family) == {"F1", "F2"} and i.pre_registered.all() and set(i.bootstrap_unit) == {"lesion"}
    assert dict(zip(i.family, i.regime)) == {"F1": "full", "F2": "budget"}
    assert "diffusion_sd" in set(i.strategy) and not {"diffusion", "dcgan", "balanced_softmax"} & set(i.strategy)
    assert len(i[i.family == "F1"]) == 8 and len(i[i.family == "F2"]) == 14         # fixmatch_da_b25 is incomplete: not tested
    assert set(i[i.family == "F2"].family_size) == {45} and set(i[i.family == "F1"].family_size) == {32}
    assert i[i.family == "F2"].groupby("label_budget").size().to_dict() == {0.10: 5, 0.25: 4, 0.50: 5}
    paths = write_comparisons(str(tmp_path), i, d)
    assert sorted(os.path.basename(p) for p in paths.values()) == ["comparisons_external.csv", "comparisons_internal.csv"]
    for p in paths.values():
        t = pd.read_csv(p)
        for col in ("family", "delta", "lo", "hi", "p_boot", "p_boot_holm", "p_mcnemar", "p_mcnemar_holm",
                    "bootstrap_unit", "floor", "meaningful", "label_budget"):
            assert col in t.columns, (p, col)
        assert t.meaningful.dtype == bool
    assert write_comparisons(str(tmp_path / "x"), pd.DataFrame(), pd.DataFrame()) == {}
    # a later analysis without external comparisons removes the old file: the supplement cannot show stale rows
    assert write_comparisons(str(tmp_path), i, pd.DataFrame()) == {"internal": paths["internal"]}
    assert os.path.exists(paths["internal"]) and not os.path.exists(paths["external"])


def test_gaps_name_families_with_missing_comparisons_or_without_a_floor(external_tables):
    _, _, e = external_tables
    full = decide(e, {("efficientnet_b0", scope): 0.02 for scope in set(e.floor_scope)})
    assert stats.gaps(full, {"default": 1}) == [] and stats.gaps(pd.DataFrame(), {"default": 1}) == []
    two = stats.gaps(full, {"default": 2})                               # a second backbone has no external predictions
    assert len(two) == full.family.nunique() and "family E1: 8 of 16 comparisons" in two[0]
    part = decide(e[~((e.family == "E3") & (e.strategy == "crt"))],     # Derm7pt missing for one condition, and no
                  {("efficientnet_b0", s): 0.02 for s in set(e.floor_scope) if not s.startswith("derm7pt")})   # seed runs
    notes = stats.gaps(part, {"default": 1})
    assert notes == ["family E3: 7 of 8 comparisons (runs or external predictions are missing)",
                     "family E3: no seed-noise floor for efficientnet_b0; nothing is counted there",
                     "family E3-em: no seed-noise floor for efficientnet_b0; nothing is counted there"]


def test_prior_shift_table_reports_raw_em_and_oracle_for_every_site(external_tables):
    _, get_views, _ = external_tables
    shift, priors = prior_shift_tables(get_views, ["efficientnet_b0"], ["baseline", "cwl", "sup_b50"])
    assert set(zip(shift.dataset, shift.site)) == {("isic2019", "all"), ("isic2019", "BCN"), ("isic2019", "MSK"),
                                                    ("derm7pt", "all")}
    assert set(shift.strategy) == {"baseline", "cwl"} and "ph2" not in set(shift.dataset)
    assert shift[["macro_f1_raw", "macro_f1_em", "macro_f1_oracle"]].notna().all().all() and shift.em_converged.all()
    assert (shift[shift.dataset == "derm7pt"].classes.str.split().str.len() == 6).all()
    g = priors[(priors.dataset == "derm7pt") & (priors.strategy == "cwl")]
    assert list(g["class"]) == CLASSES and g.true_prior.sum() == pytest.approx(1) and g.em_prior.sum() == pytest.approx(1)
    assert g[g["class"] == "akiec"].true_prior.iloc[0] == 0


# ---------------------------------------------------------------- seed-noise floor (analyze.py)
def _fake_seed_run(root, seed, model, n_folds, accuracy, rng, external=False):
    """Baseline results of one extra seed: `accuracy` of the predictions are right, the rest are wrong."""
    d0 = os.path.join(root, f"seed{seed}")
    ext = {}
    if external:
        t = fake_truth(np.random.default_rng(9), 140, sites=["BCN", "MSK"])
        pd.DataFrame(dict(image_id=t["image_id"], dx=[CLASSES[c] for c in t["y"]], cluster_id=t["lesion_id"])
                     ).to_csv(os.path.join(root, f"seed{seed}", "external_isic2019.csv"), index=False)
        pd.DataFrame(dict(image_id=t["image_id"], dx=[CLASSES[c] for c in t["y"]], cluster_id=t["lesion_id"],
                          lesion_id=np.where(t["has_lesion"], t["lesion_id"], None), site=t["site"])
                     ).to_csv(os.path.join(root, f"seed{seed}", "external_isic2019_meta.csv"), index=False)
        ext = dict(ext_isic2019=fake_probs(rng, t["y"], accuracy).astype(np.float32))
    for k in range(n_folds):
        d = os.path.join(d0, f"fold{k}", model)
        os.makedirs(d, exist_ok=True)
        y = np.tile(np.arange(7), 20)
        pred = np.where(rng.random(len(y)) < accuracy, y, (y + 1) % 7)
        ids = np.array([f"f{k}_{i}" for i in range(len(y))])
        np.savez_compressed(os.path.join(d, "baseline.npz"), probs=onehot(pred), y=y, image_id=ids, lesion_id=ids, **ext)
        json.dump(dict(fold=k, model=model, strategy="baseline"), open(os.path.join(d, "baseline.json"), "w"))


def test_seed_noise_floor_is_twice_the_sd_over_the_three_extra_seeds(tmp_path):
    from analyze import load_runs, pooled, seed_noise_floors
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


def test_every_external_analysis_gets_its_own_seed_noise_floor(tmp_path):
    from analyze import ensemble_views, external_truth, load_runs, seed_noise_floors
    rng = np.random.default_rng(0)
    for seed, acc in zip(EXTRA_TRAIN_SEEDS, (0.5, 0.6, 0.7)):
        os.makedirs(tmp_path / f"seed{seed}")
        _fake_seed_run(str(tmp_path), seed, "panderm", 5, acc, rng, external=True)
    floors, table = seed_noise_floors(str(tmp_path), ["panderm"], 5)
    scopes = {s for _, s in floors}
    assert scopes == {"internal", "isic2019", "isic2019/all/em", "isic2019/BCN/raw", "isic2019/BCN/em",
                      "isic2019/MSK/raw", "isic2019/MSK/em"}
    vals = []
    for seed in EXTRA_TRAIN_SEEDS:                                       # the floor of one analysis, by hand
        d = str(tmp_path / f"seed{seed}")
        v = ensemble_views(load_runs(d), "panderm", "baseline", "isic2019", external_truth(d, "isic2019"), 5)
        vals.append(stats.view_statistic("isic2019", v[("BCN", "em")]))
    assert floors[("panderm", "isic2019/BCN/em")] == pytest.approx(2 * np.std(vals, ddof=1))
    assert set(table.metric) == {"macro_f1"} and len(table) == 7
    t = external_truth(str(tmp_path / "seed1"), "isic2019")
    assert set(t["site"]) == {"BCN", "MSK"} and 0 < t["has_lesion"].mean() < 1
