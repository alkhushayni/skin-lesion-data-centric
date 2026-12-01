"""Statistics of ANALYSIS_PLAN.md (sections 5 to 7 and Amendment 1). Used by analyze.py; no file layout here.

Paired comparisons
    internal: pooled out-of-fold predictions of the 5 folds (families F1 full-label, F2 label-budget);
    external: mean class probabilities of the 5 fold models. Full-label comparisons (the 8 of F1): E1
              ISIC 2019, E2 PH2; Amendment 1: E3 Derm7pt. Label-budget comparisons (those of F2, Amendment 1):
              EB1 ISIC 2019, EB2 PH2, EB3 Derm7pt.
    Label budgets (Amendment 2 of the plan): the label-budget conditions are run at each budget of
    config.DEFAULT_LABEL_BUDGETS and a run is named <condition>_b<percent>. A comparison is made at one budget,
    against the reference of the same budget (BUDGET_PAIRS at every budget = BUDGET_FAMILY). F2 is one family
    over all budgets, and so is each EB family: EB1, EB2 and EB3 are the three external sets, not the three
    budgets. The column `label_budget` of the tables gives the budget of a comparison.
    The synthetic-image condition of the full-label families is `diffusion_sd` (Deviation 1 of the plan: it
    takes the place of `diffusion`, see REPLACED below); every other full-label condition is unchanged.
    Each comparison: delta of the statistic, paired bootstrap (2000 resamples) clustered by lesion wherever a
    lesion_id exists and by image otherwise (column `bootstrap_unit` says which), 95 % percentile interval,
    two-sided bootstrap p, exact McNemar test, Holm within the family, and the column `meaningful`
    (Holm-adjusted bootstrap p < 0.05 AND |delta| above the seed-noise floor).

Prior shift (Amendment 1), for every external multi-class set and each of its sites:
    raw     the probabilities as predicted;
    em      prior adaptation by EM (Saerens, Latinne & Decaestecker 2002) on the unlabelled external images;
    oracle  the same correction with the true class frequencies of the external images (an upper reference,
            it uses the labels; reported, never tested).
    The source prior of a condition is the mean class probability of its pooled out-of-fold predictions on
    HAM10000, not the label frequencies: a condition trained with re-weighting or re-sampling does not
    output posteriors under the training frequencies, and with this choice EM leaves predictions on data
    without shift unchanged (Alexandari et al. 2020). The probabilities are not re-calibrated. The priors
    are estimated once per set (or site) and held fixed in the bootstrap.

compare_internal(), compare_external() and decide() build the two tables; write_comparisons() writes
comparisons_internal.csv and comparisons_external.csv.
"""
import os
import zlib

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from config import (BUDGET_STRATEGIES, CLASSES, DEFAULT_BUDGET_MODELS, DEFAULT_BUDGET_STRATEGIES,
                    DEFAULT_FULL_STRATEGIES, DEFAULT_LABEL_BUDGETS, DEFAULT_MODELS, FULL_STRATEGIES, parse_run_name,
                    run_name)

C = len(CLASSES)
MEL = CLASSES.index("mel")
ALPHA = 0.05
N_BOOT = 2000

# ------------------------------------------------------------------ conditions
# Deviation 1 of ANALYSIS_PLAN.md (section 10): `diffusion_sd` (Stable Diffusion 1.5 + LoRA per training fold)
# takes the place of `diffusion` (DDPM trained from scratch) in the full-label families, which keep their 8
# conditions. The replacement is made here, so the families are the same whether config.py already lists
# `diffusion_sd` among the protocol conditions or still lists `diffusion`.
REPLACED = {"diffusion": "diffusion_sd"}
PROTOCOL_FULL = list(dict.fromkeys(REPLACED.get(s, s) for s in DEFAULT_FULL_STRATEGIES))
# Every condition the tables know, protocol conditions first. A full-label condition outside the protocol
# (dcgan, balanced_softmax, diffusion) is described but never tested.
FULL_CONDITIONS = PROTOCOL_FULL + [s for s in FULL_STRATEGIES if s not in PROTOCOL_FULL]
# Label-budget conditions (Amendment 2): the conditions of the protocol first. A condition outside it
# (st_cwl, fixmatch, al_lc, al_cwl) is described but never tested.
BUDGET_CONDITIONS = DEFAULT_BUDGET_STRATEGIES + [s for s in BUDGET_STRATEGIES if s not in DEFAULT_BUDGET_STRATEGIES]
PROTOCOL_BUDGETS = list(DEFAULT_LABEL_BUDGETS)                      # 10 %, 25 %, 50 % of the training fold
# The runs of the protocol, in the order of the tables: the full-label conditions, then budget by budget the
# label-budget conditions under their run names (sup_b10, ..., al_coreset_b50).
CONDITIONS = FULL_CONDITIONS + [run_name(s, b) for b in PROTOCOL_BUDGETS for s in BUDGET_CONDITIONS]


def order_runs(names):
    """(known, unknown). known: the run names this analysis can place, in the order of the tables: full-label
    conditions, then the label-budget runs by budget (any budget, not only those of the protocol) and
    condition. unknown: every other name, e.g. a label-budget condition whose file name has no budget."""
    names = set(names)
    parsed = {n: parse_run_name(n) for n in names}
    known = [s for s in FULL_CONDITIONS if s in names]
    budget = [n for n, (cond, b) in parsed.items() if cond is not None and b is not None]
    known += sorted(budget, key=lambda n: (parsed[n][1], BUDGET_CONDITIONS.index(parsed[n][0])))
    return known, sorted(n for n, (cond, _) in parsed.items() if cond is None)


def label_budget_of(name):
    """The label budget of a run name (0.10 for 'al_bald_b10'); nan for a full-label condition."""
    budget = parse_run_name(name)[1]
    return np.nan if budget is None else budget


def is_budget_run(name):
    return parse_run_name(name)[1] is not None


def budget_key(budget):
    """'B10' for 0.10: the part of a values.json key that names a budget."""
    return f"B{round(100 * budget):02d}"


def run_label(name, names):
    """Display name of a run from the names of the conditions: 'AL: BALD (10%)' for al_bald_b10. A name the
    analysis does not know is returned as it is."""
    cond, budget = parse_run_name(name)
    if cond is None:
        return names.get(name, name)
    return names.get(cond, cond) if budget is None else f"{names.get(cond, cond)} ({100 * budget:.0f}%)"


# ------------------------------------------------------------------ families (fixed, ANALYSIS_PLAN.md section 6)
FULL_FAMILY = [(s, "baseline") for s in PROTOCOL_FULL if s != "baseline"]
# Amendment 2: at every budget, each condition against the reference of the same budget (sup for the
# semi-supervised conditions, random for active learning). Nothing is compared across budgets.
BUDGET_PAIRS = [("selftrain", "sup"), ("fixmatch_da", "sup"), ("al_entropy", "random"), ("al_bald", "random"),
                ("al_coreset", "random")]
BUDGET_FAMILY = [(run_name(s, b), run_name(ref, b)) for b in PROTOCOL_BUDGETS for s, ref in BUDGET_PAIRS]
EXTERNAL_FAMILIES = {"isic2019": "macro_f1", "ph2": "mel_auc"}      # pre-registered: external set -> statistic
AMENDMENT_EXTERNAL = {"derm7pt": "macro_f1"}                        # Amendment 1
EXTERNAL_METRIC = {**EXTERNAL_FAMILIES, **AMENDMENT_EXTERNAL}
EXTERNAL_ID = {"isic2019": "E1", "ph2": "E2", "derm7pt": "E3"}
SITE_ANALYSES = {"isic2019": ["BCN", "MSK"]}                        # sites analysed on their own (Amendment 1)
ADJUSTMENTS = ["raw", "em", "oracle"]                               # macro-F1 is reported under all three
PAIRED_ADJUSTMENTS = ["raw", "em"]                                  # paired comparisons under these two
PLAN_FAMILIES = {
    "F1": dict(name="internal-full", data="ham10000", pairs=FULL_FAMILY, metric="macro_f1",
               size=len(FULL_FAMILY) * len(DEFAULT_MODELS)),
    "F2": dict(name="internal-budget", data="ham10000", pairs=BUDGET_FAMILY, metric="macro_f1",
               size=len(BUDGET_FAMILY) * len(DEFAULT_BUDGET_MODELS)),
    "E1": dict(name="external ISIC 2019", data="isic2019", pairs=FULL_FAMILY, metric="macro_f1",
               size=len(FULL_FAMILY) * len(DEFAULT_MODELS)),
    "E2": dict(name="external PH2", data="ph2", pairs=FULL_FAMILY, metric="mel_auc",
               size=len(FULL_FAMILY) * len(DEFAULT_MODELS)),
}
# The comparisons made on an external set. full: the 8 of F1 on every backbone (families E...); budget
# (Amendment 1, A1.7, with the budgets of Amendment 2): those of F2, i.e. 5 at each of the 3 budgets, on the
# label-budget backbones (families EB...; one family per external set, over all budgets).
EXTERNAL_REGIMES = {
    "full": dict(prefix="E", pairs=FULL_FAMILY, size=len(FULL_FAMILY) * len(DEFAULT_MODELS)),
    "budget": dict(prefix="EB", pairs=BUDGET_FAMILY, size=len(BUDGET_FAMILY) * len(DEFAULT_BUDGET_MODELS)),
}
EXTERNAL_SIZE = EXTERNAL_REGIMES["full"]["size"]                    # 8 comparisons x 4 backbones
REFERENCES = sorted({ref for _, ref in FULL_FAMILY + BUDGET_FAMILY})


def family_id(dataset, site="all", adjustment="raw", regime="full"):
    """E1, E2 (pre-registered), E3 (Derm7pt) for a whole set as predicted; E1-BCN, E1-em, E1-MSK-em, ... for
    the per-site and prior-adapted families of Amendment 1; EB1, EB2, EB3, EB1-BCN, ... for the label-budget
    comparisons on the same sets (regime='budget')."""
    return (EXTERNAL_REGIMES[regime]["prefix"] + EXTERNAL_ID[dataset][1:] + ("" if site == "all" else f"-{site}")
            + ("" if adjustment == "raw" else f"-{adjustment}"))


def family_regime(family):
    """'budget' for the label-budget families (F2 and EB...), 'full' for the others."""
    return "budget" if family == "F2" or family.startswith("EB") else "full"


def family_pairs(family):
    """The (condition, reference) pairs of a family."""
    return PLAN_FAMILIES[family]["pairs"] if family in PLAN_FAMILIES else EXTERNAL_REGIMES[family_regime(family)]["pairs"]


def scope_key(dataset, site="all", adjustment="raw"):
    """Key of the seed-noise floor of an external analysis ('isic2019', 'isic2019/BCN/em', ...)."""
    return dataset if (site, adjustment) == ("all", "raw") else f"{dataset}/{site}/{adjustment}"


# ------------------------------------------------------------------ statistics of a comparison
def macro_f1_w(y, pred, w, classes=None):
    """Macro-F1 with resampling weights; `classes` = the classes averaged over (default: all 7)."""
    cm = np.bincount(y * C + pred, weights=w, minlength=C * C).reshape(C, C)
    tp, d = np.diag(cm), cm.sum(0) + cm.sum(1)
    f1 = np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)
    return f1.mean() if classes is None else f1[np.asarray(classes)].mean()


def mel_auc_w(y, p_mel, w):
    """Melanoma-vs-rest AUC with resampling weights (nan if a resample has one class only)."""
    pos, keep = y == MEL, w > 0
    if pos[keep].all() or not pos[keep].any():
        return np.nan
    return roc_auc_score(pos[keep], p_mel[keep], sample_weight=w[keep])


def statistic(y, probs, metric, w=None, classes=None):
    """The statistic a comparison is made on: 'macro_f1' (arg-max prediction) or 'mel_auc' (p of melanoma)."""
    w = np.ones(len(y)) if w is None else w
    return macro_f1_w(y, probs.argmax(1), w, classes) if metric == "macro_f1" else mel_auc_w(y, probs[:, MEL], w)


def mcnemar_exact(n01, n10):
    """Exact (binomial) McNemar test on the discordant pairs."""
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0


def bootstrap_unit(image_id, cluster_id, has_lesion=None):
    """('lesion' | 'image' | 'lesion+image', share of images with a lesion_id). Without `has_lesion`, an
    image whose cluster is not its own image_id counts as having a lesion_id."""
    has = np.asarray(has_lesion, bool) if has_lesion is not None else \
        np.asarray(cluster_id).astype(str) != np.asarray(image_id).astype(str)
    cover = float(has.mean()) if len(has) else 0.0
    return ("lesion" if cover == 1 else "image" if cover == 0 else "lesion+image"), cover


def paired_test(a, b, B=N_BOOT, seed=0, metric="macro_f1", classes=None):
    """Paired cluster bootstrap of delta = statistic(a) - statistic(b).

    a, b: dicts with probs, y, image_id and lesion_id (the bootstrap cluster: the lesion where one is
    known, else the image itself; optional has_lesion marks the images with a real lesion_id). Whole
    clusters are drawn with replacement. Returns delta, the 95 % percentile interval, the two-sided
    bootstrap p (not below 1/B), the exact McNemar test on correct/incorrect arg-max predictions, and the
    unit the bootstrap resampled."""
    ib = {x: j for j, x in enumerate(b["image_id"])}
    pairs = [(i, ib[x]) for i, x in enumerate(a["image_id"]) if x in ib]
    ia, jb = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    y = a["y"][ia]
    qa, qb = a["probs"][ia], b["probs"][jb]
    pa, pb = qa.argmax(1), qb.argmax(1)
    ca, cb = pa == y, pb == y
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    uniq, inv = np.unique(a["lesion_id"][ia], return_inverse=True)
    unit, cover = bootstrap_unit(a["image_id"][ia], a["lesion_id"][ia],
                                 None if a.get("has_lesion") is None else np.asarray(a["has_lesion"])[ia])
    rng = np.random.default_rng(seed)
    d_stat, d_acc = np.empty(B), np.empty(B)
    for r in range(B):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))[inv].astype(float)
        d_stat[r] = statistic(y, qa, metric, w, classes) - statistic(y, qb, metric, w, classes)
        d_acc[r] = ((w * ca).sum() - (w * cb).sum()) / w.sum()
    d_stat = d_stat[~np.isnan(d_stat)]
    sa, sb = statistic(y, qa, metric, None, classes), statistic(y, qb, metric, None, classes)
    if len(d_stat):
        lo, hi = np.percentile(d_stat, 2.5), np.percentile(d_stat, 97.5)
        p_boot = max(min(1.0, 2 * min((d_stat <= 0).mean(), (d_stat >= 0).mean())), 1 / B)
    else:                                   # the statistic exists in no resample (melanoma AUC of one class)
        lo, hi, p_boot = np.nan, np.nan, 1.0
    return dict(n=len(y), n_clusters=len(uniq), bootstrap_unit=unit, lesion_id_coverage=cover,
                stat_strategy=sa, stat_reference=sb, delta=sa - sb, lo=lo, hi=hi, p_boot=p_boot,
                d_acc=ca.mean() - cb.mean(), acc_lo=np.percentile(d_acc, 2.5), acc_hi=np.percentile(d_acc, 97.5),
                n01=n01, n10=n10, p_mcnemar=mcnemar_exact(n01, n10))


def holm(p, m=None):
    """Holm-adjusted p-values. m = size of the family when it is larger than len(p): the comparisons that
    are missing count as p = 1, so a fixed family does not shrink when a run is incomplete."""
    p = np.asarray(p, float)
    m = max(len(p), int(m or 0))
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def meaningful(delta, p_holm, floor):
    """Decision rule of ANALYSIS_PLAN.md section 7: a gain (or loss) counts only if the Holm-adjusted
    bootstrap p is below 0.05 AND |delta| exceeds the seed-noise floor. Without a floor nothing counts."""
    return bool(floor is not None and np.isfinite(floor) and p_holm < ALPHA and abs(delta) > floor)


def family_size(family):
    """The fixed size of a family: its pairs x the backbones of the protocol (32, or 45 for a label-budget
    family: 5 comparisons x 3 budgets x 3 backbones)."""
    return PLAN_FAMILIES[family]["size"] if family in PLAN_FAMILIES else EXTERNAL_REGIMES[family_regime(family)]["size"]


def decide(cdf, floors):
    """Holm within each family (at its fixed size), the seed-noise floor of the backbone for the analysis
    (floors: {(model, floor_scope): floor}) and the column `meaningful`."""
    if cdf.empty:
        return cdf
    cdf = cdf.copy()
    for fam in cdf.family.unique():
        i = cdf.family == fam
        cdf.loc[i, "family_size"] = family_size(fam)
        cdf.loc[i, "p_boot_holm"] = holm(cdf.loc[i, "p_boot"], family_size(fam))
        cdf.loc[i, "p_mcnemar_holm"] = holm(cdf.loc[i, "p_mcnemar"], family_size(fam))
    cdf["family_size"] = cdf.family_size.astype(int)
    cdf["floor"] = [floors.get((r.model, r.floor_scope), np.nan) for r in cdf.itertuples()]
    cdf["meaningful"] = [meaningful(r.delta, r.p_boot_holm, r.floor) for r in cdf.itertuples()]
    return cdf


def gaps(cdf, n_backbones):
    """What a decided comparison table lacks: one line per family with fewer comparisons than its pairs x
    the backbones that were run (n_backbones: {'default': backbones, 'budget': label-budget backbones}), or
    with comparisons that have no seed-noise floor (nothing in them can be meaningful)."""
    notes = []
    if cdf is None or cdf.empty:
        return notes
    for fam, g in cdf.groupby("family", sort=False):
        n = n_backbones.get("budget", n_backbones["default"]) if family_regime(fam) == "budget" else n_backbones["default"]
        want = len(family_pairs(fam)) * n
        if len(g) < want:
            notes.append(f"family {fam}: {len(g)} of {want} comparisons (runs or external predictions are missing)")
        no_floor = sorted(set(g[g.floor.isna()].model))
        if no_floor:
            notes.append(f"family {fam}: no seed-noise floor for {', '.join(no_floor)}; nothing is counted there")
    return notes


# ------------------------------------------------------------------ prior shift
def _normalise(prior, eps=1e-6):
    prior = np.clip(np.asarray(prior, float), eps, None)
    return prior / prior.sum()


def prior_correction(probs, source_prior, target_prior):
    """Posteriors under another class prior: q_c proportional to p_c x target_c / source_c."""
    q = np.asarray(probs, float) * (np.asarray(target_prior, float) / _normalise(source_prior))
    return q / np.clip(q.sum(1, keepdims=True), 1e-300, None)


def em_prior_adaptation(probs, source_prior, max_iter=10000, tol=1e-8):
    """EM of Saerens, Latinne & Decaestecker (2002): the class prior of an unlabelled set, from the
    posteriors of a classifier trained under `source_prior`. E-step: q_ic proportional to
    p_ic x prior_c / source_c; M-step: prior_c = mean_i q_ic; start at the source prior.
    Returns (adapted posteriors, estimated prior, iterations, converged)."""
    p, src = np.asarray(probs, float), _normalise(source_prior)
    prior, converged, it = src.copy(), False, 0
    for it in range(1, max_iter + 1):
        new = prior_correction(p, src, prior).mean(0)
        converged = np.abs(new - prior).max() < tol
        prior = new
        if converged:
            break
    return prior_correction(p, src, prior), prior, it, bool(converged)


def adjust(probs, how, source_prior=None, y=None):
    """(probabilities under the adjustment, details). how: 'raw', 'em' or 'oracle' (needs the labels)."""
    if how == "raw":
        return np.asarray(probs, float), {}
    if how == "em":
        q, prior, it, conv = em_prior_adaptation(probs, source_prior)
        return q, dict(prior=prior, em_iterations=it, em_converged=conv)
    if how == "oracle":
        prior = np.bincount(y, minlength=C) / len(y)
        return prior_correction(probs, source_prior, prior), dict(prior=prior)
    raise ValueError(how)


def external_views(dataset, truth, probs, source_prior=None):
    """Every analysis of one prediction on one external set: {(site, adjustment): view}.

    truth: dict with y, image_id, lesion_id (bootstrap cluster) and optionally has_lesion and site.
    Sites: 'all' and each site of SITE_ANALYSES[dataset] that has images. Adjustments: raw; for a
    multi-class set with a source prior also em and oracle, estimated within the site. A view holds the
    arrays of its images, the adjusted probabilities, `classes` (the classes that have an image in the
    view: macro-F1 is their mean) and the estimated prior."""
    metric = EXTERNAL_METRIC[dataset]
    sites = [("all", np.ones(len(truth["y"]), bool))]
    if truth.get("site") is not None:
        sites += [(s, np.asarray(truth["site"]) == s) for s in SITE_ANALYSES.get(dataset, [])]
    hows = ADJUSTMENTS if metric == "macro_f1" and source_prior is not None else ["raw"]
    views = {}
    for site, mask in sites:
        if not mask.any():
            continue
        base = {k: np.asarray(truth[k])[mask] for k in ("y", "image_id", "lesion_id", "has_lesion")
                if truth.get(k) is not None}
        for how in hows:
            q, details = adjust(np.asarray(probs)[mask], how, source_prior, base["y"])
            views[(site, how)] = dict(base, probs=q, classes=np.unique(base["y"]) if metric == "macro_f1" else None,
                                      source_prior=source_prior, **details)
    return views


def view_statistic(dataset, view):
    return statistic(view["y"], view["probs"], EXTERNAL_METRIC[dataset], None, view["classes"])


# ------------------------------------------------------------------ the comparison tables
ID_COLS = ["family", "regime", "pre_registered", "dataset", "site", "adjustment", "metric", "model", "strategy",
           "reference", "label_budget"]


def _seed(*parts):
    return zlib.crc32("|".join(parts).encode())


def compare_internal(get_pooled, complete, models, budget_models, B=N_BOOT):
    """Families F1 and F2 on the pooled out-of-fold predictions. get_pooled(model, strategy) -> dict or
    None; complete(model, strategy) -> True if every fold is there (other comparisons are not tested)."""
    rows = []
    for fam, ms in (("F1", models), ("F2", budget_models)):
        for m in ms:
            for s, ref in PLAN_FAMILIES[fam]["pairs"]:
                if not (complete(m, s) and complete(m, ref)):
                    continue
                a, b = get_pooled(m, s), get_pooled(m, ref)
                if a is not None and b is not None:
                    rows.append(dict(family=fam, regime=family_regime(fam), pre_registered=True, dataset="ham10000",
                                     site="all", adjustment="raw", metric="macro_f1", model=m, strategy=s, reference=ref,
                                     label_budget=label_budget_of(s), floor_scope="internal",
                                     **paired_test(a, b, B, _seed(m, s, ref))))
    return pd.DataFrame(rows)


def compare_external(get_views, models, B=N_BOOT, budget_models=()):
    """External families on every external set: the 8 comparisons of F1 for `models` (E1, E2, E3) and the
    comparisons of F2 (5 at each budget) for `budget_models` (EB1, EB2, EB3: one family per set, over all
    budgets); for the multi-class sets again per site and after
    EM prior adaptation (Amendment 1). The seed-noise floor of a comparison is that of its set, site and
    adjustment (the baseline over the extra seeds), for both regimes.
    get_views(dataset, model, strategy) -> external_views(...) of the 5-fold ensemble, or None."""
    rows = []
    for regime, ms in (("full", models), ("budget", budget_models)):
        for dataset, metric in EXTERNAL_METRIC.items():
            for m in ms:
                refs = {}                                  # the views of the references of this set and backbone
                for s, ref in EXTERNAL_REGIMES[regime]["pairs"]:
                    if ref not in refs:
                        refs[ref] = get_views(dataset, m, ref)
                    views, ref_views = get_views(dataset, m, s), refs[ref]
                    if views is None or ref_views is None:
                        continue
                    for (site, how), a in views.items():
                        if how not in PAIRED_ADJUSTMENTS or (site, how) not in ref_views:
                            continue
                        plain = (site, how) == ("all", "raw")
                        seed = _seed(dataset, m, s, ref) if plain else _seed(dataset, site, how, m, s, ref)
                        fam = family_id(dataset, site, how, regime)
                        rows.append(dict(family=fam, regime=regime, pre_registered=fam in PLAN_FAMILIES,
                                         dataset=dataset, site=site, adjustment=how, metric=metric, model=m,
                                         strategy=s, reference=ref, label_budget=label_budget_of(s),
                                         floor_scope=scope_key(dataset, site, how),
                                         **paired_test(a, ref_views[(site, how)], B, seed, metric, a["classes"])))
    return pd.DataFrame(rows)


def prior_shift_tables(get_views, models, strategies):
    """Macro-F1 of every condition on every external multi-class set and site under raw / em / oracle, and
    the priors behind it (source, EM estimate, true) in long form."""
    rows, priors = [], []
    for dataset, metric in EXTERNAL_METRIC.items():
        if metric != "macro_f1":
            continue
        for m in models:
            for s in strategies:
                views = get_views(dataset, m, s)
                if not views:
                    continue
                for site in dict.fromkeys(k[0] for k in views):
                    v = {how: views[(site, how)] for how in ADJUSTMENTS if (site, how) in views}
                    raw = v["raw"]
                    row = dict(dataset=dataset, site=site, model=m, strategy=s, n=len(raw["y"]),
                               classes=" ".join(CLASSES[c] for c in raw["classes"]))
                    for how in ADJUSTMENTS:
                        row[f"macro_f1_{how}"] = view_statistic(dataset, v[how]) if how in v else np.nan
                    if "em" in v:
                        row.update(em_iterations=v["em"]["em_iterations"], em_converged=v["em"]["em_converged"])
                        true = np.bincount(raw["y"], minlength=C) / len(raw["y"])
                        for c, name in enumerate(CLASSES):
                            priors.append(dict(dataset=dataset, site=site, model=m, strategy=s, **{"class": name},
                                               source_prior=raw["source_prior"][c], em_prior=v["em"]["prior"][c],
                                               true_prior=true[c]))
                    rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(priors)


def write_comparisons(out, internal, external):
    """comparisons_internal.csv and comparisons_external.csv. A table that is empty is not written, and the
    file of an earlier analysis is removed, so the supplement never shows comparisons that no longer exist."""
    lead = ID_COLS + ["n", "n_clusters", "bootstrap_unit", "lesion_id_coverage", "stat_strategy", "stat_reference",
                      "delta", "lo", "hi", "p_boot", "p_boot_holm", "family_size", "floor", "meaningful"]
    paths = {}
    for name, df in (("internal", internal), ("external", external)):
        path = os.path.join(out, f"comparisons_{name}.csv")
        if df is None or df.empty:
            if os.path.exists(path):
                os.remove(path)
            continue
        cols = [c for c in lead if c in df.columns] + [c for c in df.columns if c not in lead]
        paths[name] = path
        df[cols].to_csv(path, index=False)
    return paths
