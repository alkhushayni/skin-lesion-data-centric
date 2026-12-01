"""Aggregate all runs into the manuscript's tables, statistics, figures and generated sentences.

    python analyze.py --results results/main --cache-dir cache --seed-noise results/seed_noise \
        [--sensitivity results/sens] [--lr-selection results/lr_selection.json]

Statistics follow ANALYSIS_PLAN.md and live in stats.py: macro-F1 on pooled out-of-fold predictions, paired
bootstrap clustered by lesion wherever a lesion_id exists, exact McNemar, Holm within the fixed families
(F1 full-label, F2 label-budget, E1 external ISIC 2019, E2 external PH2), and the decision rule
"Holm-adjusted bootstrap p < 0.05 AND |delta| above the seed-noise floor (2 x SD of the baseline over the
3 extra training seeds in --seed-noise)", written to the column `meaningful`. Amendment 1 adds Derm7pt
(E3), the label-budget comparisons on the external sets (EB1, EB2, EB3) and, for the external multi-class
sets (ISIC 2019, Derm7pt): the prior-shift analysis (raw, EM-adapted and oracle priors) and the same
analyses per site (BCN, MSK). The synthetic-image condition of the full-label families is `diffusion_sd`
(Deviation 1 of the plan); `diffusion`, `dcgan` and `balanced_softmax` are described and never tested.

Label budgets (Amendment 2 of the plan): a label-budget run is the file <condition>_b<percent>.npz/.json
(al_bald_b10 = al_bald at the 10 % budget; config.parse_run_name). In every table the run name is the
"strategy"; a comparison is made at one budget against the reference of the same budget (sup or random),
F2 is one Holm family over all budgets, and EB1, EB2, EB3 are one family per external set over all budgets.
In values.json a label-budget run has the key of its condition followed by _B<percent> (ALB_B10).

Writes to <results>/analysis/: per_run_metrics.csv, summary.csv, comparisons_internal.csv,
comparisons_external.csv, external_prior_shift.csv, external_priors.csv, seed_noise.csv, per_class_f1.csv,
external_metrics.csv, external_sets.csv, process_configs.csv, values.json (all numbers/sentences used by
fill_documents.py), fig_*.png (300 dpi) and Supplementary_Material.docx (supplement.py, from these files).
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc as sk_auc

from config import CLASSES, MODELS, AL_STRATEGIES, EXTRA_TRAIN_SEEDS, parse_run_name
from metrics import compute_metrics, binary_melanoma_metrics, confusion
from models import DISPLAY_NAMES
from runinfo import read_process_configs, config_differences, process_config_table
from stats import (BUDGET_FAMILY, EXTERNAL_METRIC, FULL_FAMILY, PAIRED_ADJUSTMENTS, REFERENCES, budget_key,
                   compare_external, compare_internal, decide, external_views, family_id, gaps, is_budget_run,
                   order_runs, prior_shift_tables, run_label, scope_key, statistic, view_statistic,
                   write_comparisons)

C = len(CLASSES)
MEL = CLASSES.index("mel")
MKEY = {"cnn": "CNN", "resnet50": "RES", "inceptionv3": "INC", "mobilenetv2": "MOB", "efficientnet_b0": "EFF",
        "vit_b16": "VIT", "convnext_tiny": "CNX", "dinov2_vitb14": "DIN", "panderm": "PAN"}
SKEY = {"baseline": "BASE", "cwl": "CWL", "focal": "FOC", "oversample": "OVS", "dcgan": "DCG", "diffusion": "DIF",
        "diffusion_sd": "DSD", "logit_adjusted_loss": "LAL", "ldam_drw": "LDM", "crt": "CRT", "posthoc_la": "PLA", "balanced_softmax": "BSM",
        "sup": "SUP", "selftrain": "ST", "st_cwl": "STC", "fixmatch": "FXM", "fixmatch_da": "FDA", "random": "RND",
        "al_lc": "ALC", "al_entropy": "ALE", "al_bald": "ALB", "al_coreset": "ALS", "al_cwl": "ALW"}
SNAME = {"baseline": "Baseline", "cwl": "Class-weighted loss", "focal": "Focal loss", "oversample": "Oversampling",
         "dcgan": "DCGAN augmentation", "diffusion": "DDPM augmentation",
         "diffusion_sd": "Stable Diffusion + LoRA augmentation",
         "logit_adjusted_loss": "Logit-adjusted loss", "ldam_drw": "LDAM-DRW", "crt": "Classifier re-training",
         "posthoc_la": "Post-hoc logit adjustment", "balanced_softmax": "Balanced softmax",
         "sup": "Supervised",
         "selftrain": "Self-training", "st_cwl": "Self-training + CWL", "fixmatch": "FixMatch",
         "fixmatch_da": "FixMatch + distribution alignment",
         "random": "Random sampling", "al_lc": "AL: least confidence", "al_entropy": "AL: entropy",
         "al_bald": "AL: BALD", "al_coreset": "AL: core-set", "al_cwl": "AL: least confidence + CWL"}
METRICS = {"accuracy": "ACC", "balanced_accuracy": "BACC", "macro_f1": "MF1", "mcc": "MCC", "auc": "AUC",
           "mel_auc": "MAUC", "mel_sens_at_spec80": "MSENS", "mel_spec_at_sens90": "MSPEC", "ece": "ECE",
           "brier": "BRIER"}
PCT = {"accuracy", "balanced_accuracy", "mel_sens_at_spec80", "mel_spec_at_sens90"}
MINORITY = [c for c in CLASSES if c != "nv"]
GENERATORS = {"dcgan": "DCGAN", "diffusion": "DDPM", "diffusion_sd": "SD + LoRA"}   # conditions with synthetic images
# quality of the synthetic images: (key of the report, format, factor). FID, KID x 1000 and nearest-neighbour
# SSIM for every generator; diffusion_sd also reports nearest-neighbour LPIPS and the share of generated
# images whose nearest-neighbour SSIM is above the memorisation threshold (in %).
QUALITY = [("fid", "{:.1f}", 1), ("kid", "{:.1f}", 1000), ("nn_ssim", "{:.3f}", 1), ("nn_lpips", "{:.3f}", 1),
           ("frac_nn_ssim_above_threshold", "{:.1f}", 100)]


def skey(run):
    """Key of a run in values.json: the key of its condition, and for a label-budget run the budget
    (al_bald_b10 -> ALB_B10)."""
    cond, budget = parse_run_name(run)
    return SKEY[cond] if budget is None else f"{SKEY[cond]}_{budget_key(budget)}"


def sname(run):
    """Display name of a run (al_bald_b10 -> 'AL: BALD (10%)')."""
    return run_label(run, SNAME)


condition_of = lambda run: parse_run_name(run)[0]
budget_of = lambda run: parse_run_name(run)[1]
pct = lambda budget: f"{100 * budget:.0f}%"


# ------------------------------------------------------------------ loading
def load_runs(res_dir):
    """Every finished run of a results folder: {(fold, model, run name): ...}. The run name is the file
    name: <condition> for a full-label run, <condition>_b<percent> for a label-budget run. The record
    inside the file must name the same run."""
    runs = {}
    for js in glob.glob(os.path.join(res_dir, "fold*", "*", "*.json")):
        info = json.load(open(js))
        name = os.path.basename(js)[:-5]
        if info.get("strategy", name) != name:
            raise SystemExit(f"{js}: the file is named '{name}' but its record says '{info['strategy']}'; "
                             f"result files must not be renamed")
        z = np.load(js[:-5] + ".npz", allow_pickle=True)
        runs[(info["fold"], info["model"], name)] = dict(
            info=info, probs=z["probs"], y=z["y"], image_id=z["image_id"], lesion_id=z["lesion_id"],
            ext={k[4:]: z[k] for k in z.files if k.startswith("ext_")})
    if not runs:
        raise SystemExit(f"no finished runs under {res_dir}")
    return runs


def pooled(runs, m, s):
    parts = [runs[k] for k in sorted(runs) if k[1] == m and k[2] == s]
    if not parts:
        return None
    return dict(probs=np.concatenate([p["probs"] for p in parts]), y=np.concatenate([p["y"] for p in parts]),
                image_id=np.concatenate([p["image_id"] for p in parts]),
                lesion_id=np.concatenate([p["lesion_id"] for p in parts]))


# ------------------------------------------------------------------ external sets and seed noise
def external_truth(res_dir, name):
    """Labels, bootstrap clusters and sites of an external set, in the order of the saved probabilities.
    external_<name>.csv (run_experiments.py) fixes the order; external_<name>_meta.csv (external.py) adds
    lesion_id and site and is used when it lists the same images."""
    path = os.path.join(res_dir, f"external_{name}.csv")
    if not os.path.exists(path):
        return None
    e = pd.read_csv(path)
    full = os.path.join(res_dir, f"external_{name}_meta.csv")
    if os.path.exists(full):
        f = pd.read_csv(full)
        if list(f.image_id.astype(str)) == list(e.image_id.astype(str)):
            e = f
        else:
            print(f"WARNING: {full} does not list the images of {path}; lesion_id and site are not used for '{name}'")
    y = e.dx.map({c: i for i, c in enumerate(CLASSES)}).values.astype(int)
    ids = e.image_id.astype(str).values
    cluster = (e.cluster_id if "cluster_id" in e.columns else e.image_id).astype(str).values
    has = e.lesion_id.notna().values if "lesion_id" in e.columns else cluster != ids
    site = e.site.astype(str).values if "site" in e.columns else None
    return dict(y=y, image_id=ids, lesion_id=cluster, has_lesion=has, site=site)


def external_ensemble(runs, m, s, name, truth, n_folds):
    """Mean class probabilities of the fold models of one condition on an external set (None unless every
    fold is there)."""
    parts = [runs[k]["ext"][name] for k in sorted(runs) if k[1] == m and k[2] == s and name in runs[k]["ext"]]
    if truth is None or len(parts) != n_folds or any(len(p) != len(truth["y"]) for p in parts):
        return None
    return dict(truth, probs=np.mean(parts, axis=0))


def ensemble_views(runs, m, s, name, truth, n_folds):
    """Every analysis (site x prior adjustment, stats.external_views) of the 5-fold ensemble of one
    condition on one external set. The source prior of the condition is the mean class probability of
    its pooled out-of-fold predictions."""
    e = external_ensemble(runs, m, s, name, truth, n_folds)
    if e is None:
        return None
    src = pooled(runs, m, s)
    return external_views(name, e, e["probs"], None if src is None else src["probs"].astype(float).mean(0))


def seed_noise_floors(seed_root, models, n_folds):
    """Seed-noise floor per backbone and scope: 2 x SD (n - 1) of the baseline statistic over the extra
    training seeds. Scopes: 'internal', and one per external analysis (stats.scope_key: the set, or
    set/site/adjustment). A backbone without all extra seeds on all folds gets no floor."""
    rows, floors = [], {}
    if not seed_root:
        return floors, pd.DataFrame(rows)
    stats = {}
    for seed in EXTRA_TRAIN_SEEDS:
        d = os.path.join(seed_root, f"seed{seed}")
        if not glob.glob(os.path.join(d, "fold*", "*", "baseline.json")):
            continue
        runs = load_runs(d)
        truths = {name: external_truth(d, name) for name in EXTERNAL_METRIC}
        for m in models:
            if sum(1 for k in runs if k[1] == m and k[2] == "baseline") != n_folds:
                continue
            p = pooled(runs, m, "baseline")
            stats.setdefault((m, "internal"), {})[seed] = statistic(p["y"], p["probs"], "macro_f1")
            for name in EXTERNAL_METRIC:
                views = ensemble_views(runs, m, "baseline", name, truths[name], n_folds) or {}
                for (site, how), v in views.items():
                    if how in PAIRED_ADJUSTMENTS:
                        stats.setdefault((m, scope_key(name, site, how)), {})[seed] = view_statistic(name, v)
    for (m, scope), by_seed in sorted(stats.items()):
        complete = sorted(by_seed) == sorted(EXTRA_TRAIN_SEEDS)
        vals = [by_seed[s] for s in sorted(by_seed)]
        floor = 2 * float(np.std(vals, ddof=1)) if complete else np.nan
        if complete:
            floors[(m, scope)] = floor
        rows.append(dict(model=m, scope=scope,
                         metric="macro_f1" if scope == "internal" else EXTERNAL_METRIC[scope.split("/")[0]],
                         **{f"seed{s}": by_seed.get(s, np.nan) for s in EXTRA_TRAIN_SEEDS}, floor=floor))
    return floors, pd.DataFrame(rows)


# ------------------------------------------------------------------ formatting
fmt_ms = lambda m, s, pct: f"{100 * m:.1f} ± {100 * s:.1f}" if pct else f"{m:.3f} ± {s:.3f}"
f_p = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
f_d = lambda d, lo, hi: f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
sig = lambda r: bool(r.meaningful)      # the pre-registered decision rule (stats.meaningful)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/main")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--sensitivity", default=None, help="folder with one sub-folder per setting (run_sensitivity.sh)")
    ap.add_argument("--seed-noise", default=None,
                    help="folder with seed1/ seed2/ seed3/ (run_seed_noise.sh); without it no gain or loss is counted")
    ap.add_argument("--lr-selection", default="results/lr_selection.json", help="file written by scripts/select_lr.py")
    a = ap.parse_args()
    out = os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    runs = load_runs(a.results)
    V = {}

    # ---------------- per-run metrics (internal + external)
    # External metrics are computed here from the saved probabilities (macro-F1 over the classes the set
    # holds); the numbers stored at training time are used only where the labels of the set are missing.
    ext_names = sorted({n for r in runs.values() for n in r["ext"]} | set(EXTERNAL_METRIC))
    truths = {name: external_truth(a.results, name) for name in ext_names}
    rows, erows = [], []
    for (k, m, s), r in sorted(runs.items()):
        info = r["info"]
        gen_min = info["extras"].get("generator_seconds_fold", 0) / 60
        rows.append(dict(fold=k, model=m, strategy=s, **compute_metrics(r["y"], r["probs"]),
                         train_minutes=info["train_seconds"] / 60, generator_minutes=gen_min))
        for name, p in r["ext"].items():
            t = truths.get(name)
            if t is not None and len(t["y"]) == len(p):
                met = binary_melanoma_metrics(t["y"], p) if EXTERNAL_METRIC.get(name) == "mel_auc" \
                    else compute_metrics(t["y"], p, present_only=True)
            else:
                met = info.get("external_metrics", {}).get(name, {})
            erows.append(dict(fold=k, model=m, strategy=s, dataset=name, **met))
    df, edf = pd.DataFrame(rows), pd.DataFrame(erows)
    df.to_csv(os.path.join(out, "per_run_metrics.csv"), index=False)
    edf.to_csv(os.path.join(out, "external_metrics.csv"), index=False)
    models = [m for m in MODELS if m in set(df.model)]
    strategies, unknown = order_runs(df.strategy)       # run names: conditions, label-budget runs with their budget
    if unknown:
        print(f"WARNING: runs this analysis cannot place are left out of every table (unknown condition, or a "
              f"label-budget condition whose file name has no budget): {', '.join(unknown)}")
    budget_models = [m for m in models if any(is_budget_run(s) for s in set(df[df.model == m].strategy))]
    budgets = sorted({budget_of(s) for s in strategies if is_budget_run(s)})
    V["LABEL_BUDGETS"] = ", ".join(pct(b) for b in budgets)
    df.groupby(["model", "strategy"]).agg(["mean", "std"]).to_csv(os.path.join(out, "summary.csv"))
    V["N_FOLDS"] = str(df.fold.nunique())
    V["N_MODELS"] = str(len(models))

    sd = lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0
    for m in models:
        for s in strategies:
            sub = df[(df.model == m) & (df.strategy == s)]
            if sub.empty:
                continue
            for met, key in METRICS.items():
                V[f"{skey(s)}_{MKEY[m]}_{key}"] = fmt_ms(sub[met].mean(), sd(sub[met]), met in PCT)
    for s in strategies:   # mean over architectures (fold means first)
        sub = df[df.strategy == s].groupby("model").mean(numeric_only=True)
        for met, key in METRICS.items():
            V[f"{skey(s)}_MEAN_{key}"] = fmt_ms(sub[met].mean(), sd(sub[met]), met in PCT)
        t = df[df.strategy == s]
        V[f"TIME_{skey(s)}"] = f"{t.train_minutes.mean() + t.generator_minutes.mean() / max(1, len(models)):.1f}"

    # ---------------- external validation
    if not edf.empty:
        for name in edf.dataset.unique():
            e = edf[edf.dataset == name]
            for s in strategies:
                sub = e[e.strategy == s].groupby("model").mean(numeric_only=True)
                if sub.empty:
                    continue
                cols = ["macro_f1", "balanced_accuracy", "accuracy", "mel_auc", "mel_sens_at_spec80"] \
                    if EXTERNAL_METRIC.get(name) != "mel_auc" \
                    else ["mel_auc", "mel_sens_at_spec80", "mel_spec_at_sens90", "mel_vs_nv_accuracy"]
                for met in [c for c in cols if c in sub.columns]:
                    V[f"EXT_{name.upper()}_{skey(s)}_{METRICS.get(met, met.upper())}"] = fmt_ms(
                        sub[met].mean(), sd(sub[met]), met in PCT or met == "mel_vs_nv_accuracy")
            for m in models:
                sub = e[(e.strategy == "baseline") & (e.model == m)]
                if not sub.empty:
                    met = EXTERNAL_METRIC.get(name, "macro_f1")
                    V[f"EXT_{name.upper()}_BASE_{MKEY[m]}_{METRICS[met]}"] = fmt_ms(sub[met].mean(), sd(sub[met]), False)
        if "isic2019" in set(edf.dataset):
            i_mf1 = df[df.strategy == "baseline"].macro_f1.mean()
            e_mf1 = edf[(edf.dataset == "isic2019") & (edf.strategy == "baseline")].macro_f1.mean()
            V["DROP_ISIC_MF1"] = f"{i_mf1:.3f} to {e_mf1:.3f}"
        ip = os.path.join(a.results, "external_isic2019.csv")
        if os.path.exists(ip):
            vc = pd.read_csv(ip).dx.value_counts()
            for c in CLASSES:
                V[f"EXTN_{c.upper()}"] = str(int(vc.get(c, 0)))
        for name in edf.dataset.unique():
            V[f"N_EXT_{name.upper()}"] = str(len(truths[name]["y"])) if truths.get(name) is not None else ""
    srows = []
    for name, t in truths.items():
        if t is None:
            continue
        site = t["site"] if t["site"] is not None else np.full(len(t["y"]), "all")
        for sname in ["all"] + sorted(set(site) - {"all"}):
            i = np.ones(len(site), bool) if sname == "all" else site == sname
            srows.append(dict(dataset=name, site=sname, images=int(i.sum()), clusters=len(set(t["lesion_id"][i])),
                              images_with_lesion_id=int(t["has_lesion"][i].sum()),
                              **{c: int((t["y"][i] == j).sum()) for j, c in enumerate(CLASSES)}))
            V[f"N_EXT_{name.upper()}_{sname.upper()}"] = str(int(i.sum()))
        V[f"EXT_{name.upper()}_LESION_COVERAGE"] = f"{100 * t['has_lesion'].mean():.1f}"
    pd.DataFrame(srows).to_csv(os.path.join(out, "external_sets.csv"), index=False)

    # ---------------- per-class F1 (pooled out-of-fold), mean over the architectures that ran the condition
    pcf = []
    for m in models:
        for s in strategies:
            p = pooled(runs, m, s)
            if p is not None:
                tm = compute_metrics(p["y"], p["probs"])
                pcf.append(dict(model=m, strategy=s, **{c: tm[f"f1_{c}"] for c in CLASSES}))
    pcf = pd.DataFrame(pcf)
    pcf.to_csv(os.path.join(out, "per_class_f1.csv"), index=False)
    for s in strategies:
        sub = pcf[pcf.strategy == s]
        for c in CLASSES:
            V[f"PCF1_{skey(s)}_{c.upper()}"] = f"{sub[c].mean():.3f}"

    # ---------------- completeness: tests are made on all folds only (the families are fixed, section 6)
    recs = read_process_configs(a.results)
    n_folds = int(recs[0]["config"]["n_folds"]) if recs else int(df.fold.nunique())
    done = df.groupby(["model", "strategy"]).fold.nunique()
    complete = lambda m, s: done.get((m, s), 0) == n_folds
    partial = [f"{m}/{s} ({k}/{n_folds})" for (m, s), k in done.items() if k < n_folds]
    V["N_INCOMPLETE"] = str(len(partial))
    if partial:
        print(f"WARNING: {len(partial)} conditions do not have all {n_folds} folds and are left out of the tests "
              f"(they are still in the descriptive tables): {', '.join(partial)}")

    # ---------------- seed-noise floor (ANALYSIS_PLAN.md section 7)
    floors, floor_df = seed_noise_floors(a.seed_noise, models, n_folds)
    floor_df.to_csv(os.path.join(out, "seed_noise.csv"), index=False)
    for (m, scope), f in floors.items():
        V[f"FLOOR_{MKEY[m]}" if scope == "internal" else f"FLOOR_{scope.replace('/', '_').upper()}_{MKEY[m]}"] = f"{f:.3f}"
    V["N_FLOOR_MODELS"] = str(sum(1 for m in models if (m, "internal") in floors))
    no_floor = [m for m in models if (m, "internal") not in floors]
    if no_floor:
        print(f"no complete seed-noise runs (--seed-noise) for {', '.join(no_floor)}: by the decision rule no gain "
              f"or loss is counted for {'them' if len(no_floor) > 1 else 'it'}")

    # ---------------- paired comparisons (stats.py): internal families F1 full-label and F2 label-budget
    pooled_of = {}
    def get_pooled(m, s):
        if (m, s) not in pooled_of:
            pooled_of[(m, s)] = pooled(runs, m, s)
        return pooled_of[(m, s)]
    cdf = decide(compare_internal(get_pooled, complete, models, budget_models, a.bootstrap), floors)

    # ---------------- external families (E1 ISIC 2019, E2 PH2; Amendment 1: E3 Derm7pt, the label-budget
    # comparisons EB1 to EB3, per site, EM-adapted priors): ensembles of the fold models. Only the views of
    # the references are kept in memory.
    ref_views = {}
    def get_views(name, m, s):
        if s in REFERENCES:
            if (name, m, s) not in ref_views:
                ref_views[(name, m, s)] = ensemble_views(runs, m, s, name, truths.get(name), n_folds)
            return ref_views[(name, m, s)]
        return ensemble_views(runs, m, s, name, truths.get(name), n_folds)
    ecdf = decide(compare_external(get_views, models, a.bootstrap, budget_models), floors)
    write_comparisons(out, cdf, ecdf)
    # what is missing is said aloud: a set that was not predicted (e.g. Derm7pt without DERM7PT_DIR), a family
    # with fewer comparisons than planned, comparisons without a seed-noise floor
    n_run = {"default": len(models), "budget": len(budget_models)}
    notes = gaps(cdf, n_run) + gaps(ecdf, n_run)
    for regime, ms in (("full", models), ("budget", budget_models)):
        for name in EXTERNAL_METRIC:
            fam = family_id(name, regime=regime)
            if ms and (ecdf.empty or not (ecdf.family == fam).any()):
                notes.append(f"family {fam}: not run, this results folder has no complete predictions for the "
                             f"external set '{name}'")
    V["N_ANALYSIS_GAPS"] = str(len(notes))
    json.dump(notes, open(os.path.join(out, "analysis_gaps.json"), "w"), indent=1)
    for note in notes:
        print("WARNING:", note)
    shift, priors = prior_shift_tables(get_views, models, strategies)
    shift.to_csv(os.path.join(out, "external_prior_shift.csv"), index=False)
    priors.to_csv(os.path.join(out, "external_priors.csv"), index=False)

    # keys: ECMP_<SET>[_<SITE>_<ADJ>]_<COND>_<MODEL> for the comparisons with the baseline, and
    # ECMP_BUDGET_<SET>[_<SITE>_<ADJ>]_<COND>_B<percent>vs<REF>_B<percent>_<MODEL> for the label-budget comparisons
    cell = lambda r: ("BUDGET_" if r.regime == "budget" else "") + (
        r.dataset.upper() if (r.site, r.adjustment) == ("all", "raw") else f"{r.dataset}_{r.site}_{r.adjustment}".upper())
    if not ecdf.empty:
        for r in ecdf.itertuples():
            cond = skey(r.strategy) if r.regime == "full" else f"{skey(r.strategy)}vs{skey(r.reference)}"
            key = f"ECMP_{cell(r)}_{cond}_{MKEY[r.model]}"
            V[key] = f"{r.delta:+.3f}{'*' if r.meaningful else ''}\n[{r.lo:+.3f}, {r.hi:+.3f}]"
            V[key + "_PBS"] = f_p(r.p_boot_holm)
        for fam, sub in ecdf.groupby("family"):
            c = cell(sub.iloc[0])
            V[f"N_CMP_{c}"], V[f"N_COUNT_{c}"] = str(len(sub)), str(int(sub.meaningful.sum()))
            V[f"BOOT_UNIT_{c}"] = sub.bootstrap_unit.iloc[0]
    for r in shift.itertuples():
        for how in ("raw", "em", "oracle"):
            v = getattr(r, f"macro_f1_{how}")
            if not pd.isna(v):
                V[f"PS_{r.dataset}_{r.site}_{how}_{skey(r.strategy)}_{MKEY[r.model]}".upper()] = f"{v:.3f}"

    if not cdf.empty:
        for r in cdf.itertuples():
            key = f"CMP_{skey(r.strategy)}vs{skey(r.reference)}_{MKEY[r.model]}"
            V[key] = f"{r.delta:+.3f}{'*' if sig(r) else ''}\n[{r.lo:+.3f}, {r.hi:+.3f}]"
            V[key + "_DMF1"] = f_d(r.delta, r.lo, r.hi)
            V[key + "_PBS"] = f_p(r.p_boot_holm)
            V[key + "_PMN"] = f_p(r.p_mcnemar_holm)
        for fam, key in (("F1", "FULL"), ("F2", "BUDGET")):
            V[f"N_CMP_{key}"] = str(int((cdf.family == fam).sum()))

    # ---------------- ranking within regimes (a label-budget run: among the runs of the same budget)
    groups = [(models, [s for s in strategies if not is_budget_run(s)])]
    groups += [(budget_models, [s for s in strategies if budget_of(s) == b]) for b in budgets]
    for ms, present in groups:
        ranks = {s: [] for s in present}
        for m in ms:
            vals = {s: df[(df.model == m) & (df.strategy == s)].macro_f1.mean() for s in present}
            vals = {s: v for s, v in vals.items() if not np.isnan(v)}
            for i, s in enumerate(sorted(vals, key=lambda s: -vals[s])):
                ranks[s].append(i + 1)
        for s in present:
            if ranks[s]:
                V[f"RANK_{skey(s)}"] = f"{np.mean(ranks[s]):.1f}"

    # ---------------- split sizes
    sizes = [{k: len(v) for k, v in json.load(open(js)).items()} for js in glob.glob(os.path.join(a.results, "splits", "*.json"))]
    if sizes:
        sz = pd.DataFrame(sizes).mean()
        for k in sz.index:
            V[f"N_{k.upper()}"] = f"{sz[k]:.0f}"

    # ---------------- active learning mechanism and self-training behaviour, per budget (keys end in _B<percent>)
    al = {s: [r["info"]["extras"] for kk, r in runs.items() if kk[2] == s] for s in strategies
          if is_budget_run(s) and condition_of(s) in AL_STRATEGIES}
    def minority_share(infos):
        tot = mino = 0
        for e in infos:
            for pt in e["curve"][1:]:
                q = pt["queried_per_class"]
                tot += sum(q.values())
                mino += sum(q[c] for c in MINORITY)
        return 100 * mino / max(tot, 1)
    for s, infos in al.items():
        if infos:
            b = budget_key(budget_of(s))
            V[f"MINSHARE_{skey(s)}"] = f"{minority_share(infos):.1f}"
            V[f"AL_ROUNDS_{b}"] = str(infos[0]["rounds"])
            V[f"AL_QUERY_{b}"] = f"{np.mean([e['query_size'] for e in infos]):.0f}"
            V[f"AL_INIT_N_{b}"] = f"{np.mean([e['initial_labelled'] for e in infos]):.0f}"
            V[f"AL_FINAL_N_{b}"] = f"{np.mean([e['n_labelled'] for e in infos]):.0f}"
    for s in [s for s in strategies if is_budget_run(s) and condition_of(s) == "selftrain"]:
        st = [r["info"]["extras"] for kk, r in runs.items() if kk[2] == s]
        b = budget_key(budget_of(s))
        for it in range(1, 6):
            pts = [e["rounds"][it] for e in st if len(e["rounds"]) > it and e["rounds"][it].get("n_pseudo", 0) > 0]
            V[f"ST_NPSEUDO_IT{it}_{b}"] = f"{np.mean([p['n_pseudo'] for p in pts]):.0f}" if pts else "–"
            V[f"ST_PACC_IT{it}_{b}"] = f"{100 * np.mean([p['pseudo_acc'] for p in pts]):.1f}" if pts else "–"
            V[f"ST_PF1MIN_IT{it}_{b}"] = f"{np.mean([np.mean([p['pseudo_f1_per_class'][c] for c in MINORITY]) for p in pts]):.3f}" if pts else "–"
        sel = [e["selected_iteration"] for e in st]
        V[f"ST_SEL_ITER_MEDIAN_{b}"], V[f"ST_SEL_ITER_RANGE_{b}"] = f"{np.median(sel):.0f}", f"{min(sel)}–{max(sel)}"

    # ---------------- synthetic image quality (<generator>_report_fold<k>.json, written by run_experiments.py)
    for gen in GENERATORS:
        reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.results, f"{gen}_report_fold*.json")))]
        if not reps:
            continue
        g = SKEY[gen]
        for c in MINORITY:
            ent = [r[c] for r in reps if c in r]
            V[f"Q_{g}_{c.upper()}_NREAL"] = f"{np.mean([e['n_real'] for e in ent]):.0f}" if ent else "–"
            V[f"Q_{g}_{c.upper()}_NGEN"] = f"{np.mean([e['n_generated'] for e in ent]):.0f}" if ent else "–"
            for q, f, scale in QUALITY:
                vals = [e[q] * scale for e in ent if q in e]
                V[f"Q_{g}_{c.upper()}_{q.upper()}"] = f.format(np.mean(vals)) if vals else "–"
        for q, f, scale in QUALITY:
            vals = [e[q] * scale for r in reps for e in r.values() if q in e]
            V[f"Q_{g}_MEAN_{q.upper()}"] = f.format(np.mean(vals)) if vals else "–"
        V[f"Q_{g}_MINUTES"] = f"{np.mean([sum(e.get('train_seconds', 0) + e.get('sample_seconds', 0) for e in r.values()) for r in reps]) / 60:.1f}"

    # ---------------- what was run: one record per process (config_<hostname>_<pid>_<timestamp>.json)
    if recs:
        gpus = sorted({r.get("gpu") for r in recs if r.get("gpu")})
        V["GPU"] = " and ".join(f"NVIDIA {g.replace('NVIDIA ', '')}" for g in gpus) + " GPUs" if gpus else "a CPU"
        V["GIT_COMMIT"] = ", ".join(sorted({str(r.get("git_commit"))[:12] for r in recs}))
        pd.DataFrame(process_config_table(recs)).to_csv(os.path.join(out, "process_configs.csv"), index=False)
        V["N_PROCESSES"] = str(len(recs))
        diff = config_differences(recs)
        json.dump(diff, open(os.path.join(out, "config_differences.json"), "w"), indent=1)
        V["N_CONFIG_DIFFERENCES"] = str(len(diff))
        if diff:
            print(f"WARNING: {len(diff)} settings differ between the {len(recs)} processes of this run: "
                  f"{', '.join(diff)} (see analysis/config_differences.json)")

    # ---------------- hyper-parameters selected on validation data (scripts/select_lr.py)
    if a.lr_selection and os.path.exists(a.lr_selection):
        sel = json.load(open(a.lr_selection))
        for m, hp in sel.get("selected", {}).items():
            if m in MKEY:
                V[f"LR_{MKEY[m]}"] = f"{hp['lr']:g}"
                V[f"GAMMA_{MKEY[m]}"] = f"{hp['focal_gamma']:g}"
                V[f"LDAMM_{MKEY[m]}"] = f"{hp['ldam_max_margin']:g}"
        pd.DataFrame([dict(model=m, hyperparameter=p, **{k: r[k] for k in ("value", "val_macro_f1", "best_epoch")})
                      for m, t in sel.get("candidates", {}).items() for p, rows_ in t.items() for r in rows_]
                     ).to_csv(os.path.join(out, "hyperparameter_selection.csv"), index=False)

    if a.sensitivity:
        sensitivity(a.sensitivity, df, V, out)
    sentences(df, edf, cdf, models, budget_models, V)
    figures(runs, df, edf, pcf, cdf, models, budget_models, strategies, out, a.cache_dir, a.results, V)
    # UTF-8 on every platform: the values hold ± and –, and the file may be written on Linux and read on Windows
    json.dump(V, open(os.path.join(out, "values.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    try:
        from supplement import write_supplement
        write_supplement(out, a.results)
    except Exception as e:  # supplement is a convenience; never block the main outputs
        print("supplement not written:", e)
    print(f"{len(V)} values written to {os.path.join(out, 'values.json')}")


# ------------------------------------------------------------------ sensitivity analysis
def sensitivity(root, df, V, out):
    """Each sub-folder is named <param>=<value> and contains a run_experiments output for one model."""
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*=*"))):
        param, val = os.path.basename(d).split("=", 1)
        for js in glob.glob(os.path.join(d, "fold*", "*", "*.json")):
            info = json.load(open(js))
            z = np.load(js[:-5] + ".npz", allow_pickle=True)
            rows.append(dict(param=param, value=val, model=info["model"], strategy=info["strategy"], fold=info["fold"],
                             **compute_metrics(z["y"], z["probs"])))
    if not rows:
        return
    s = pd.DataFrame(rows)
    s = s[s.strategy.isin(order_runs(s.strategy)[0])]      # runs the analysis can place (see main)
    s.to_csv(os.path.join(out, "sensitivity.csv"), index=False)
    for (param, val, strat), g in s.groupby(["param", "value", "strategy"]):
        V[f"SENS_{param.upper()}_{val}_{skey(strat)}_MF1"] = f"{g.macro_f1.mean():.3f} ± {g.macro_f1.std(ddof=1) if len(g) > 1 else 0:.3f}"


# ------------------------------------------------------------------ generated sentences
def sentences(df, edf, cdf, models, budget_models, V):
    base = {m: df[(df.model == m) & (df.strategy == "baseline")].macro_f1.mean() for m in models}
    base = {m: v for m, v in base.items() if not np.isnan(v)}
    if base:
        best = max(base, key=base.get)
        V["TXT_BEST_MODEL"] = DISPLAY_NAMES[best]
        V["BEST_BASE_MF1"] = V.get(f"BASE_{MKEY[best]}_MF1", "")
        V["BEST_BASE_BACC"] = V.get(f"BASE_{MKEY[best]}_BACC", "")
        V["TXT_MODEL_ORDER"] = ", ".join(DISPLAY_NAMES[m] for m in sorted(base, key=lambda m: -base[m]))
    if cdf is None or cdf.empty:
        return
    def effect(s, ref):
        sub = cdf[(cdf.strategy == s) & (cdf.reference == ref)]
        if sub.empty:
            return None
        return dict(mean=sub.delta.mean(), up=[DISPLAY_NAMES[r.model] for r in sub.itertuples() if sig(r) and r.delta > 0],
                    down=[DISPLAY_NAMES[r.model] for r in sub.itertuples() if sig(r) and r.delta < 0], n=len(sub),
                    lo=sub.delta.min(), hi=sub.delta.max())
    def sentence(name, refname, e):
        rng = f"{e['lo']:+.3f} to {e['hi']:+.3f}" if e["n"] > 1 else f"{e['lo']:+.3f}"
        if e["up"] and not e["down"]:
            return f"{name} improved macro-F1 significantly over {refname} for {len(e['up'])} of {e['n']} architectures ({', '.join(e['up'])}; change {rng})."
        if e["down"] and not e["up"]:
            return f"{name} reduced macro-F1 significantly relative to {refname} for {len(e['down'])} of {e['n']} architectures ({', '.join(e['down'])}; change {rng})."
        if e["up"] and e["down"]:
            return f"The effect of {name.lower()} depended on the architecture: significant gains for {', '.join(e['up'])} and losses for {', '.join(e['down'])} (change {rng})."
        return f"{name} did not differ significantly from {refname} for any architecture under the pre-registered decision rule (change {rng})."
    cond_names = {"cwl": "class-weighted loss", "focal": "focal loss", "oversample": "oversampling", "dcgan": "DCGAN augmentation",
                  "diffusion": "DDPM augmentation", "diffusion_sd": "Stable Diffusion augmentation",
                  "logit_adjusted_loss": "logit-adjusted loss", "ldam_drw": "LDAM-DRW",
                  "crt": "classifier re-training", "posthoc_la": "post-hoc logit adjustment",
                  "selftrain": "self-training", "st_cwl": "self-training with CWL", "fixmatch": "FixMatch",
                  "fixmatch_da": "FixMatch with distribution alignment",
                  "al_lc": "least-confidence AL", "al_entropy": "entropy AL", "al_bald": "BALD AL",
                  "al_coreset": "core-set AL", "al_cwl": "least-confidence AL with CWL"}
    names = {s: cond_names[condition_of(s)] for s, _ in FULL_FAMILY + BUDGET_FAMILY}     # by run name
    # the reference of a label-budget comparison is the one of the same budget, and the sentence says which
    cond_refs = {"baseline": lambda b: "standard training",
                 "sup": lambda b: f"supervised training on the same {pct(b)} of the labels",
                 "random": lambda b: f"random sampling at the {pct(b)} budget"}
    refs = {ref: cond_refs[condition_of(ref)](budget_of(ref)) for _, ref in FULL_FAMILY + BUDGET_FAMILY}
    effs = {}
    for s, ref in FULL_FAMILY + BUDGET_FAMILY:
        e = effect(s, ref)
        if e:
            effs[(s, ref)] = e
            V[f"TXT_{skey(s)}vs{skey(ref)}"] = sentence(names[s][0].upper() + names[s][1:], refs[ref], e)
            V[f"TXT_{skey(s)}vs{skey(ref)}_LC"] = V[f"TXT_{skey(s)}vs{skey(ref)}"][0].lower() + V[f"TXT_{skey(s)}vs{skey(ref)}"][1:]
    def family(items, refname, noun):
        up, down, mixed, ns = [], [], [], []
        for n, e in items:
            (mixed if e["up"] and e["down"] else up if e["up"] else down if e["down"] else ns).append((n, e))
        parts = []
        for n, e in up:
            parts.append(f"{n} improved macro-F1 significantly over {refname} for {len(e['up'])} of {e['n']} architectures "
                         f"({', '.join(e['up'])}; mean change {e['mean']:+.3f})")
        for n, e in down:
            parts.append(f"{n} reduced macro-F1 significantly for {', '.join(e['down'])} (mean change {e['mean']:+.3f})")
        for n, e in mixed:
            parts.append(f"{n} had architecture-dependent effects, with significant gains for {', '.join(e['up'])} and "
                         f"losses for {', '.join(e['down'])}")
        if ns:
            lst = ", ".join(f"{n} {e['mean']:+.3f}" for n, e in ns)
            if len(ns) == len(items):
                W = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
                parts.append(f"none of the {W.get(len(items), len(items))} {noun} differed significantly from {refname} for any architecture "
                             f"under the pre-registered decision rule (mean changes: {lst})")
            else:
                names_ = [n for n, _ in ns]
                who = names_[0] if len(names_) == 1 else ", ".join(names_[:-1]) + " and " + names_[-1]
                parts.append(f"the differences for {who} were not significant for any architecture under the pre-registered decision rule "
                             f"(mean changes: {', '.join(f'{e[chr(109)+chr(101)+chr(97)+chr(110)]:+.3f}' for _, e in ns)})")
        txt = "; ".join(parts)
        return txt[0].upper() + txt[1:] + "." if txt else ""
    # one sentence per group of comparisons: the full-label ones, and at every budget the active-learning
    # criteria (TXT_FAM_AL_B<percent>) and the semi-supervised methods (TXT_FAM_SEMI_B<percent>)
    fams = {"FULL": (FULL_FAMILY, "full-label strategies")}
    family_budgets = sorted({budget_of(s) for s, _ in BUDGET_FAMILY})
    for b in family_budgets:
        at_b = [(s, r) for s, r in BUDGET_FAMILY if budget_of(s) == b]
        fams[f"AL_{budget_key(b)}"] = ([p for p in at_b if condition_of(p[1]) == "random"], "active-learning criteria")
        fams[f"SEMI_{budget_key(b)}"] = ([p for p in at_b if condition_of(p[1]) == "sup"], "semi-supervised methods")
    for key, (pairs, noun) in fams.items():
        items = [(names[s], effs[(s, ref)]) for s, ref in pairs if (s, ref) in effs]
        if items:
            V[f"TXT_FAM_{key}"] = family(items, refs[pairs[0][1]], noun)
    full = {s: effs[(s, r)] for s, r in FULL_FAMILY if (s, r) in effs}
    summaries = [("FULL", full, "With full labels", "standard training")]
    for b in family_budgets:                              # one summary per budget: TXT_ABS_BUDGET_B<percent>, ...
        group = {s: effs[(s, r)] for s, r in BUDGET_FAMILY if budget_of(s) == b and (s, r) in effs}
        summaries.append((f"BUDGET_{budget_key(b)}", group, f"With {pct(b)} of the labels", "the equal-budget references"))
    def sig_txt(e):
        a, b = len(e["up"]), len(e["down"])
        if a and b: return f"significant gain for {a}/{e['n']}, loss for {b}/{e['n']}"
        if a: return f"significant gain for {a}/{e['n']}"
        if b: return f"significant loss for {b}/{e['n']}"
        return "not significant for any architecture"
    for label, group, regime, refname in summaries:
        if not group:
            continue
        order = sorted(group, key=lambda s: -group[s]["mean"])
        top, worst = order[0], order[-1]
        V[f"TXT_ORDER_{label}"] = "; ".join(f"{names[s]} ({group[s]['mean']:+.3f}; {sig_txt(group[s])})" for s in order)
        V[f"TXT_TOP_{label}"] = names[top]
        V[f"TXT_TOP_{label}_D"] = f"{group[top]['mean']:+.3f}"
        V[f"TXT_TOP_{label}_SIG"] = f"{len(group[top]['up'])} of {group[top]['n']}"
        n_up = sum(len(e["up"]) for e in group.values()); n_dn = sum(len(e["down"]) for e in group.values())
        n_tot = sum(e["n"] for e in group.values())
        losers = [names[s] for s in order if group[s]["down"]]
        if group[top]["mean"] > 0:
            head = (f"{regime}, the largest mean change in macro-F1 relative to {refname} came from {names[top]} "
                    f"({group[top]['mean']:+.3f}; {sig_txt(group[top])})")
        else:
            head = (f"{regime}, no strategy improved mean macro-F1 over {refname}; mean changes ranged from "
                    f"{group[top]['mean']:+.3f} ({names[top]}) to {group[worst]['mean']:+.3f} ({names[worst]})")
        tail = f"; {n_up} of {n_tot} strategy–architecture comparisons showed a significant gain and {n_dn} a significant loss"
        if losers:
            tail += f" ({', '.join(losers)})"
        V[f"TXT_ABS_{label}"] = head + tail + "."
        V[f"TXT_ABS_{label}_LC"] = V[f"TXT_ABS_{label}"][0].lower() + V[f"TXT_ABS_{label}"][1:]
        rng = f"{group[top]['mean']:+.3f} ({names[top]}) to {group[worst]['mean']:+.3f} ({names[worst]})"
        gains = f"significant gains in {n_up} and losses in {n_dn} of {n_tot} comparisons"
        V[f"TXT_ABS_{label}_SHORT"] = (f"{regime}, mean macro-F1 changes relative to {refname} ranged from {rng}, with {gains}.")
    if full:
        n_any = sum(1 for e in full.values() if e["up"])
        V["TXT_FULL_SUMMARY"] = (f"{n_any} of {len(full)} full-label strategies improved macro-F1 significantly for at least one architecture"
                                 if n_any else "no full-label strategy improved macro-F1 significantly for any architecture")
    if not edf.empty and "isic2019" in set(edf.dataset) and full:
        e = edf[edf.dataset == "isic2019"]
        base = e[e.strategy == "baseline"].groupby("model").macro_f1.mean()
        parts = []
        for s in sorted(full, key=lambda s: -full[s]["mean"]):
            d = (e[e.strategy == s].groupby("model").macro_f1.mean() - base).dropna()
            if len(d):
                V[f"EXT_D_{skey(s)}"] = f"{d.mean():+.3f}"
                parts.append(f"{names[s]} {d.mean():+.3f} (internal {full[s]['mean']:+.3f})")
        top = max(full, key=lambda s: full[s]["mean"])
        if f"EXT_D_{skey(top)}" in V:
            V["TXT_TOP_FULL_EXT_D"] = V[f"EXT_D_{skey(top)}"]
        if parts:
            V["TXT_EXT_TRANSFER"] = ("Relative to the baseline, the mean change in external ISIC 2019 macro-F1 was: "
                                     + "; ".join(parts) + ".")


# ------------------------------------------------------------------ figures (300 dpi)
def save(fig, out, name):
    fig.savefig(os.path.join(out, f"fig_{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figures(runs, df, edf, pcf, cdf, models, budget_models, strategies, out, cache_dir, res_dir, V):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    # ROC (baseline, macro OvR, pooled) + melanoma ROC
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    grid = np.linspace(0, 1, 501)
    for m in models:
        p = pooled(runs, m, "baseline")
        if p is None:
            continue
        tprs = []
        for c in np.unique(p["y"]):
            fpr, tpr, _ = roc_curve(p["y"] == c, p["probs"][:, c])
            tprs.append(np.interp(grid, fpr, tpr))
        mt = np.mean(tprs, 0); mt[0] = 0
        ax[0].plot(grid, mt, lw=1.2, label=f"{DISPLAY_NAMES[m]} ({sk_auc(grid, mt):.3f})")
        fpr, tpr, _ = roc_curve(p["y"] == CLASSES.index("mel"), p["probs"][:, CLASSES.index("mel")])
        ax[1].plot(fpr, tpr, lw=1.2, label=f"{DISPLAY_NAMES[m]} ({sk_auc(fpr, tpr):.3f})")
    for x, t in zip(ax, ("Macro-average ROC, 7 classes", "Melanoma vs rest")):
        x.plot([0, 1], [0, 1], "k--", lw=0.6); x.set_title(t); x.set_xlabel("False positive rate"); x.set_ylabel("True positive rate")
        x.legend(fontsize=6, loc="lower right", title="AUC (pooled)", title_fontsize=6)
    ax[1].axvline(0.2, color="grey", ls=":", lw=0.8)
    save(fig, out, "roc")

    # effect heat map: full-label strategies x architectures
    if cdf is not None and not cdf.empty:
        for fam, pairs, ms, name in (("F1", FULL_FAMILY, models, "effects_full"), ("F2", BUDGET_FAMILY, budget_models, "effects_budget")):
            sub = cdf[cdf.family == fam]
            if sub.empty:
                continue
            rows_ = [(s, r) for s, r in pairs if ((sub.strategy == s) & (sub.reference == r)).any()]
            M = np.full((len(rows_), len(ms)), np.nan)
            S = np.zeros_like(M, dtype=bool)
            for i, (s, r) in enumerate(rows_):
                for j, m in enumerate(ms):
                    x = sub[(sub.strategy == s) & (sub.reference == r) & (sub.model == m)]
                    if len(x):
                        M[i, j], S[i, j] = x.delta.iloc[0], sig(x.iloc[0])
            lim = max(0.01, np.nanmax(np.abs(M)))
            fig, ax = plt.subplots(figsize=(1.1 * len(ms) + 2.6, 0.42 * len(rows_) + 1.2))
            im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:+.3f}{'*' if S[i, j] else ''}", ha="center", va="center", fontsize=6.5)
            ax.set_xticks(range(len(ms)), [DISPLAY_NAMES[m] for m in ms], rotation=30, ha="right")
            ax.set_yticks(range(len(rows_)), [f"{sname(s)} vs {sname(r).lower()}" for s, r in rows_])
            fig.colorbar(im, fraction=0.03, label="Δ macro-F1")
            ax.set_title("Change in macro-F1 (* Holm-adjusted p < 0.05 and above the seed-noise floor)")
            save(fig, out, name)

    # active learning curves: one row of panels per budget, one panel per label-budget backbone
    al_runs = [s for s in strategies if is_budget_run(s) and condition_of(s) in AL_STRATEGIES]
    al_budgets = sorted({budget_of(s) for s in al_runs})
    if al_runs and budget_models:
        fig, ax = plt.subplots(len(al_budgets), len(budget_models),
                               figsize=(3.0 * len(budget_models), 2.8 * len(al_budgets)), squeeze=False)
        for i, b in enumerate(al_budgets):
            for j, m in enumerate(budget_models):
                for s in [s for s in al_runs if budget_of(s) == b]:
                    curves = [r["info"]["extras"]["curve"] for (k, mm, ss), r in runs.items() if mm == m and ss == s]
                    if not curves:
                        continue
                    L = min(len(c) for c in curves)
                    x = 100 * np.mean([[p["frac_labelled"] for p in c[:L]] for c in curves], 0)
                    yv = np.array([[p["test_macro_f1"] for p in c[:L]] for c in curves])
                    cond = condition_of(s)
                    ax[i, j].plot(x, yv.mean(0), "-o" if cond != "random" else "--o", ms=2.5, lw=1, label=SNAME[cond])
                base = df[(df.model == m) & (df.strategy == "baseline")].macro_f1.mean()
                if not np.isnan(base):
                    ax[i, j].axhline(base, color="grey", ls=":", lw=0.8, label="Baseline, 100% labels")
                ax[i, j].set_title(f"{DISPLAY_NAMES[m]}, {pct(b)} budget")
                ax[i, j].set_xlabel("% of training fold labelled"); ax[i, j].set_ylabel("Test macro-F1")
        ax[0, -1].legend(fontsize=6)
        fig.tight_layout()
        save(fig, out, "active_learning")

    # self-training iterations: one row per budget
    st_runs = [s for s in strategies if is_budget_run(s) and condition_of(s) == "selftrain"]
    if st_runs:
        fig, ax = plt.subplots(len(st_runs), 2, figsize=(7, 2.6 * len(st_runs)), squeeze=False)
        for i, s in enumerate(st_runs):
            st = [r["info"]["extras"]["rounds"] for kk, r in runs.items() if kk[2] == s]
            L = max(len(x) for x in st)
            its = list(range(1, L))
            g = lambda key: [np.mean([x[n][key] for x in st if len(x) > n and x[n].get(key) is not None] or [np.nan]) for n in its]
            ax[i, 0].bar(its, g("n_pseudo"), color="C0"); ax[i, 0].set_xlabel("Iteration"); ax[i, 0].set_ylabel("Pseudo-labelled images")
            t = ax[i, 0].twinx(); t.plot(its, 100 * np.array(g("pseudo_acc")), "o-", color="C3"); t.set_ylabel("Pseudo-label accuracy (%)")
            f1 = [np.mean([x[n]["test_macro_f1"] for x in st if len(x) > n and "test_macro_f1" in x[n]] or [np.nan]) for n in range(L)]
            ax[i, 1].plot(range(L), f1, "o-"); ax[i, 1].set_ylabel("Test macro-F1")
            ax[i, 1].set_xlabel(f"Iteration (0 = supervised, {pct(budget_of(s))} labels)")
        fig.tight_layout()
        save(fig, out, "self_training")

    # per-class F1 heat map
    if not pcf.empty:
        tab = pcf.groupby("strategy")[CLASSES].mean().reindex([s for s in strategies if s in set(pcf.strategy)])
        fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(tab) + 1.0))
        im = ax.imshow(tab.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                ax.text(j, i, f"{tab.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if tab.values[i, j] < 0.6 else "black")
        ax.set_xticks(range(C), CLASSES); ax.set_yticks(range(len(tab)), [sname(s) for s in tab.index])
        fig.colorbar(im, fraction=0.03, label="F1"); ax.set_title("Per-class F1 (pooled out-of-fold, mean over architectures)")
        save(fig, out, "per_class_f1")

    # internal vs external
    if not edf.empty and "isic2019" in set(edf.dataset):
        e = edf[edf.dataset == "isic2019"].groupby("strategy").macro_f1.mean()
        i_ = df.groupby("strategy").macro_f1.mean()
        ss = [s for s in strategies if s in e.index and s in i_.index]
        fig, ax = plt.subplots(figsize=(max(6.5, 0.3 * len(ss)), 2.8))
        x = np.arange(len(ss))
        ax.bar(x - 0.2, [i_[s] for s in ss], 0.4, label="HAM10000 (internal, cross-validated)")
        ax.bar(x + 0.2, [e[s] for s in ss], 0.4, label="ISIC 2019 non-HAM (external)")
        ax.set_xticks(x, [sname(s) for s in ss], rotation=40, ha="right"); ax.set_ylabel("Macro-F1 (mean over architectures)")
        ax.legend(fontsize=7)
        save(fig, out, "external")

    # synthetic examples of every generator that was run (first fold)
    ex = {}
    for gen in GENERATORS:
        for c in MINORITY:
            p = os.path.join(cache_dir, f"{gen}_fold0", f"{c}_examples.npy")
            if os.path.exists(p):
                ex[(gen, c)] = np.load(p)
    if ex:
        gens = [g for g in GENERATORS if any(k[0] == g for k in ex)]
        per = 6 // len(gens)                                   # 6 columns shared by the generators: 6, 3 or 2 each
        cls = [c for c in MINORITY if any((g, c) in ex for g in gens)]
        fig, ax = plt.subplots(len(cls), 6, figsize=(6.0, 1.05 * len(cls)), squeeze=False)
        for i, c in enumerate(cls):
            for j in range(6):
                gen, jj = gens[j // per], j % per
                a_ = ax[i, j]; a_.axis("off")
                if (gen, c) in ex and len(ex[(gen, c)]) > jj:
                    a_.imshow(ex[(gen, c)][jj])
                if i == 0 and len(gens) > 1 and jj == (per - 1) // 2:
                    a_.set_title(GENERATORS[gen], fontsize=8)
            ax[i, 0].text(-0.15, 0.5, c, transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=8)
        save(fig, out, "synthetic_examples")

    # supplementary: learning curves, confusion, reliability
    k0 = min((k for k, _, s in runs if s == "baseline"), default=None)
    if k0 is not None:
        fig, ax = plt.subplots(2, len(models), figsize=(2.3 * len(models), 4.2), squeeze=False)
        for j, m in enumerate(models):
            r = runs.get((k0, m, "baseline"))
            if r is None:
                continue
            h = r["info"]["history"]
            ax[0, j].plot(h["epoch"], h["train_loss"], label="training"); ax[0, j].plot(h["epoch"], h["val_loss"], label="validation")
            ax[1, j].plot(h["epoch"], h["train_acc"], label="training acc."); ax[1, j].plot(h["epoch"], h["val_acc"], label="validation acc.")
            ax[1, j].plot(h["epoch"], h["val_macro_f1"], "--", label="validation macro-F1")
            ax[1, j].axvline(h["best_epoch"], color="grey", ls=":", lw=0.8); ax[0, j].set_title(DISPLAY_NAMES[m])
            ax[1, j].set_xlabel("Epoch")
        ax[0, 0].set_ylabel("Loss"); ax[1, 0].set_ylabel("Accuracy / macro-F1"); ax[0, 0].legend(fontsize=6); ax[1, 0].legend(fontsize=6)
        save(fig, out, "learning_curves")
    if "TXT_BEST_MODEL" in V:
        best = next(m for m in models if DISPLAY_NAMES[m] == V["TXT_BEST_MODEL"])
        p = pooled(runs, best, "baseline")
        cm = confusion(p["y"], p["probs"]).astype(float)
        cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(C):
            for j in range(C):
                ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=5.5,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(C), CLASSES); ax.set_yticks(range(C), CLASSES); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{DISPLAY_NAMES[best]}, baseline (pooled folds)"); fig.colorbar(im, fraction=0.046)
        save(fig, out, "confusion")
        V["CM_MODEL"] = DISPLAY_NAMES[best]
        conf, pred = p["probs"].max(1), p["probs"].argmax(1)
        edges = np.linspace(0, 1, 11)
        mids, accs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mm = (conf > lo) & (conf <= hi)
            if mm.any():
                mids.append(conf[mm].mean()); accs.append((pred[mm] == p["y"][mm]).mean())
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
        ax.plot([0, 1], [0, 1], "k--", lw=0.6); ax.plot(mids, accs, "o-")
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.set_title(f"Reliability, {DISPLAY_NAMES[best]} baseline")
        save(fig, out, "reliability")


if __name__ == "__main__":
    main()
