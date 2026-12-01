"""Builds Supplementary_Material.docx from the results only: every table is read from a file that
analyze.py wrote to <results>/analysis/ or from the per-process configuration records of <results>.

    python supplement.py --results results/main          # after analyze.py

Table -> source: S1 per_run_metrics.csv · S2 per_class_f1.csv · S3 comparisons_internal.csv ·
S4 external_metrics.csv · S5 sensitivity.csv · S6 every <results>/config_*.json (one block per process) ·
S7 comparisons_external.csv · S8 external_prior_shift.csv · S9 external_sets.csv · S10 seed_noise.csv ·
S11 hyperparameter_selection.csv · S12 external_priors.csv. A table whose source is missing is left out and named on the console.

A label-budget run is named <condition>_b<percent> in every source file; the tables show it as the name of
the condition with the budget ("AL: BALD (10%)"), and Tables S3 and S7 have a column with the budget.
"""
import argparse
import os

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Pt, Cm

from config import CLASSES, MODELS
from models import DISPLAY_NAMES
from runinfo import read_process_configs, config_differences, process_config_table
from stats import order_runs, run_label


def _fix_settings(doc):
    from docx.oxml.ns import qn as _qn
    z = doc.settings.element.find(_qn("w:zoom"))
    if z is not None and z.get(_qn("w:percent")) is None:
        z.set(_qn("w:percent"), "100")


SNAME = {"baseline": "Baseline", "cwl": "Class-weighted loss", "focal": "Focal loss", "oversample": "Oversampling",
         "dcgan": "DCGAN aug.", "diffusion": "DDPM aug.", "diffusion_sd": "Stable Diffusion + LoRA aug.",
         "logit_adjusted_loss": "Logit-adjusted loss",
         "ldam_drw": "LDAM-DRW", "crt": "Classifier re-training", "posthoc_la": "Post-hoc logit adj.",
         "balanced_softmax": "Balanced softmax", "sup": "Supervised", "selftrain": "Self-training",
         "st_cwl": "Self-training + CWL", "fixmatch": "FixMatch", "fixmatch_da": "FixMatch + distr. alignment",
         "random": "Random sampling", "al_lc": "AL: least conf.",
         "al_entropy": "AL: entropy", "al_bald": "AL: BALD", "al_coreset": "AL: core-set", "al_cwl": "AL: least conf. + CWL"}
DNAME = {"ham10000": "HAM10000", "isic2019": "ISIC 2019", "ph2": "PH2", "derm7pt": "Derm7pt"}
STAT = {"macro_f1": "macro-F1", "mel_auc": "melanoma AUC"}
PRIORS = {"raw": "as predicted", "em": "EM-adapted", "oracle": "oracle"}
UNIT = {"lesion": "lesion", "image": "image", "lesion+image": "lesion, else image"}


def _table(doc, header, rows, size=7):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    cells = [r.cells for r in t.rows]                       # one pass: row.cells is slow when called per cell
    for j, h in enumerate(header):
        r = cells[0][j].paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            r = cells[i + 1][j].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    doc.add_paragraph()


def _ms(g, col, pct=False):
    if col not in g.columns or g[col].isna().all():
        return "–"
    m, s = g[col].mean(), (g[col].std(ddof=1) if len(g) > 1 else 0.0)
    return f"{100 * m:.1f} ± {100 * s:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


def _read(out, name, missing):
    p = os.path.join(out, name)
    if os.path.exists(p) and os.path.getsize(p) > 2:
        try:
            return pd.read_csv(p)
        except pd.errors.EmptyDataError:
            pass
    missing.append(name)
    return None


_num = lambda v, f="{:.3f}": "–" if pd.isna(v) else f.format(v)
_ci = lambda r: f"{r.delta:+.3f} [–]" if pd.isna(r.lo) else f"{r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
_model = lambda m: DISPLAY_NAMES.get(m, m)
_yes = lambda v: "yes" if bool(v) else "no"
_name = lambda run: run_label(run, SNAME)                  # condition, with the budget for a label-budget run
_budget = lambda r: "–" if pd.isna(getattr(r, "label_budget", float("nan"))) else f"{100 * r.label_budget:.0f}%"


def write_supplement(out, res_dir):
    """out: <results>/analysis (the tables of analyze.py); res_dir: <results> (the process records)."""
    missing = []
    df, pcf = _read(out, "per_run_metrics.csv", missing), _read(out, "per_class_f1.csv", missing)
    cdf, ecdf = _read(out, "comparisons_internal.csv", missing), _read(out, "comparisons_external.csv", missing)
    edf, shift = _read(out, "external_metrics.csv", missing), _read(out, "external_prior_shift.csv", missing)
    sets, floors = _read(out, "external_sets.csv", missing), _read(out, "seed_noise.csv", missing)
    sens, hsel = _read(out, "sensitivity.csv", missing), _read(out, "hyperparameter_selection.csv", missing)
    priors = _read(out, "external_priors.csv", missing)
    if df is None:
        raise SystemExit(f"{os.path.join(out, 'per_run_metrics.csv')} not found: run analyze.py first")

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.8))
    doc.add_heading("Supplementary Material", 0)
    doc.add_paragraph("Leakage-controlled benchmark of data-centric strategies for imbalanced skin lesion classification. "
                      "Every table is generated by supplement.py from the files that analyze.py writes from the saved "
                      "predictions; mean ± SD over the five lesion-grouped folds unless stated otherwise.")
    models = [m for m in MODELS if m in set(df.model)]
    strategies = order_runs(df.strategy)[0]

    doc.add_heading("Table S1. Internal (HAM10000) performance of every condition and architecture", 2)
    rows = []
    for m in models:
        for s in strategies:
            g = df[(df.model == m) & (df.strategy == s)]
            if len(g):
                rows.append([_model(m), _name(s), _ms(g, "accuracy", True), _ms(g, "balanced_accuracy", True),
                             _ms(g, "macro_f1"), _ms(g, "mcc"), _ms(g, "auc"), _ms(g, "mel_auc"),
                             _ms(g, "mel_sens_at_spec80", True), _ms(g, "ece"), f"{g.train_minutes.mean():.1f}"])
    _table(doc, ["Model", "Condition", "Acc. (%)", "Bal. acc. (%)", "Macro-F1", "MCC", "Macro AUC", "Mel. AUC",
                 "Mel. sens. @ 80% spec. (%)", "ECE", "Train min/fold"], rows)

    if pcf is not None:
        doc.add_heading("Table S2. Per-class F1 (pooled out-of-fold predictions) for every architecture", 2)
        _table(doc, ["Model", "Condition"] + CLASSES,
               [[_model(r.model), _name(r.strategy)] + [f"{getattr(r, c):.3f}" for c in CLASSES]
                for r in pcf.itertuples()])

    if cdf is not None:
        doc.add_heading("Table S3. Internal paired comparisons on the pooled out-of-fold predictions (Δ = condition − "
                        "reference; paired bootstrap clustered by lesion; Holm-adjusted within each family; 'meaningful' = "
                        "Holm-adjusted bootstrap p < 0.05 and |Δ| above the seed-noise floor; a label-budget condition "
                        "is compared with the reference of the same budget, and F2 is one family over all budgets)", 2)
        _table(doc, ["Family", "Model", "Condition", "Reference", "ΔMacro-F1 [95% CI]", "p (bootstrap, Holm)",
                     "Bootstrap unit", "Seed-noise floor", "Meaningful", "ΔAccuracy [95% CI]", "p (McNemar, Holm)",
                     "Label budget"],
               [[r.family, _model(r.model), _name(r.strategy), _name(r.reference), _ci(r), f"{r.p_boot_holm:.3g}",
                 UNIT.get(r.bootstrap_unit, r.bootstrap_unit), _num(r.floor), _yes(r.meaningful),
                 f"{r.d_acc:+.3f} [{r.acc_lo:+.3f}, {r.acc_hi:+.3f}]", f"{r.p_mcnemar_holm:.3g}", _budget(r)]
                for r in cdf.itertuples()])

    if edf is not None and not edf.empty:
        doc.add_heading("Table S4. External test performance of the fold models for every architecture and condition "
                        "(macro-F1 over the classes the set holds)", 2)
        names = [d for d in ("isic2019", "derm7pt", "ph2") if d in set(edf.dataset)]
        cols = {"isic2019": [("macro_f1", False), ("balanced_accuracy", True), ("mel_auc", False)],
                "derm7pt": [("macro_f1", False), ("balanced_accuracy", True), ("mel_auc", False)],
                "ph2": [("mel_auc", False), ("mel_sens_at_spec80", True)]}
        label = {"macro_f1": "macro-F1", "balanced_accuracy": "bal. acc. (%)", "mel_auc": "mel. AUC",
                 "mel_sens_at_spec80": "mel. sens. @ 80% spec. (%)"}
        rows = []
        for m in models:
            for s in strategies:
                e = edf[(edf.model == m) & (edf.strategy == s)]
                if not e.empty:
                    rows.append([_model(m), _name(s)] + [_ms(e[e.dataset == d], c, pct) for d in names for c, pct in cols[d]])
        _table(doc, ["Model", "Condition"] + [f"{DNAME[d]} {label[c]}" for d in names for c, _ in cols[d]], rows)

    if sens is not None:
        doc.add_heading("Table S5. Sensitivity analysis (macro-F1, mean ± SD over folds)", 2)
        g = sens.groupby(["param", "value", "model", "strategy"]).macro_f1.agg(["mean", "std"]).reset_index()
        _table(doc, ["Parameter", "Value", "Model", "Condition", "Macro-F1"],
               [[r.param, r.value, _model(r.model), _name(r.strategy),
                 f"{r['mean']:.3f} ± {0 if pd.isna(r['std']) else r['std']:.3f}"] for _, r in g.iterrows()])

    # Table S6: every process record of the results folder, one block per process. Nothing is taken from a
    # single file: a setting that differs between processes is visible in the blocks and named below.
    recs = read_process_configs(res_dir)
    if recs:
        doc.add_heading("Table S6. Complete configuration of every process of the reported runs", 2)
        diff = config_differences(recs)
        doc.add_paragraph(f"{len(recs)} process{'es' if len(recs) != 1 else ''} wrote a configuration record; each block below is one record "
                          f"(what the process ran, its code version and every setting). "
                          + ("Protocol settings that differ between processes: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in diff.items()) + "."
                             if diff else "No protocol setting differs between the processes."))
        table = pd.DataFrame(process_config_table(recs))
        for i, r in enumerate(recs, 1):
            block = table[table.record == r["_file"]]
            doc.add_paragraph(f"Process {i} of {len(recs)}: {r['_file']}").runs[0].bold = True
            _table(doc, ["Setting", "Value"], [[b.setting, b.value] for b in block.itertuples()])
    else:
        missing.append("config_*.json")

    if ecdf is not None:
        doc.add_heading("Table S7. External paired comparisons (mean probabilities of the five fold models; Δ = "
                        "condition − reference; paired bootstrap clustered by lesion where the set gives a lesion "
                        "identifier, by image otherwise; Holm-adjusted within each family; 'meaningful' as in Table S3 "
                        "with the seed-noise floor of the same analysis). E1 and E2 are the pre-registered families; "
                        "the others are those of Amendment 1 (E3 Derm7pt; EB1 to EB3 the label-budget comparisons on "
                        "the three sets; Amendment 2: each family over all label budgets and each comparison against the reference "
                        "of the same budget; per site; EM-adapted priors)", 2)
        _table(doc, ["Family", "Set", "Site", "Priors", "Statistic", "Model", "Condition", "Reference", "n", "Δ [95% CI]",
                     "p (bootstrap, Holm)", "Bootstrap unit", "Seed-noise floor", "Meaningful", "p (McNemar, Holm)",
                     "Label budget"],
               [[r.family, DNAME.get(r.dataset, r.dataset), r.site, PRIORS.get(r.adjustment, r.adjustment),
                 STAT.get(r.metric, r.metric), _model(r.model), _name(r.strategy),
                 _name(r.reference), r.n, _ci(r), f"{r.p_boot_holm:.3g}",
                 UNIT.get(r.bootstrap_unit, r.bootstrap_unit), _num(r.floor), _yes(r.meaningful),
                 f"{r.p_mcnemar_holm:.3g}", _budget(r)] for r in ecdf.itertuples()])

    if shift is not None:
        doc.add_heading("Table S8. Prior shift on the external multi-class sets: macro-F1 of the five-fold ensemble with "
                        "the probabilities as predicted, after EM prior adaptation on the unlabelled external images "
                        "(Saerens et al., 2002) and after correction with the true external class frequencies (oracle), "
                        "for the whole set and per site", 2)
        em = lambda r, col: "–" if col not in shift.columns or pd.isna(getattr(r, col)) else getattr(r, col)
        _table(doc, ["Set", "Site", "Model", "Condition", "n", "Classes", "Macro-F1 as predicted", "Macro-F1 EM-adapted",
                     "Macro-F1 oracle priors", "EM iterations", "EM stopping rule met"],
               [[DNAME.get(r.dataset, r.dataset), r.site, _model(r.model), _name(r.strategy), r.n,
                 len(str(r.classes).split()), _num(r.macro_f1_raw), _num(r.macro_f1_em), _num(r.macro_f1_oracle),
                 em(r, "em_iterations") if em(r, "em_iterations") == "–" else int(em(r, "em_iterations")),
                 em(r, "em_converged") if em(r, "em_converged") == "–" else _yes(em(r, "em_converged"))]
                for r in shift.itertuples()])

    if sets is not None:
        doc.add_heading("Table S9. External test sets: images per site and class, bootstrap clusters and images with a "
                        "lesion identifier", 2)
        _table(doc, ["Set", "Site", "Images", "Bootstrap clusters", "Images with lesion_id"] + CLASSES,
               [[DNAME.get(r.dataset, r.dataset), r.site, r.images, r.clusters, r.images_with_lesion_id]
                + [getattr(r, c) for c in CLASSES] for r in sets.itertuples()])

    if floors is not None:
        seeds = [c for c in floors.columns if c.startswith("seed")]
        doc.add_heading("Table S10. Seed-noise floors: the statistic of the baseline for each extra training seed and "
                        "the floor (2 × SD) per architecture and analysis", 2)
        _table(doc, ["Model", "Analysis", "Statistic"] + [c.replace("seed", "Seed ") for c in seeds] + ["Floor"],
               [[_model(r.model), r.scope, STAT.get(r.metric, r.metric)] + [_num(getattr(r, c)) for c in seeds]
                + [_num(r.floor)] for r in floors.itertuples()])

    if hsel is not None:
        doc.add_heading("Table S11. Hyper-parameter selection on the validation set of fold 0", 2)
        _table(doc, ["Model", "Hyper-parameter", "Value", "Validation macro-F1", "Best epoch"],
               [[_model(r.model), r.hyperparameter, f"{r.value:g}", f"{r.val_macro_f1:.3f}", r.best_epoch]
                for r in hsel.itertuples()])

    if priors is not None:
        doc.add_heading("Table S12. Class priors of the prior-shift analysis: the true class frequencies of each external "
                        "set and site, and per architecture and condition the source prior (mean out-of-fold "
                        "probability on HAM10000) and the prior estimated by EM on the unlabelled external images", 2)
        rows = []
        for (d, site), g in priors.groupby(["dataset", "site"], sort=False):
            first = g.groupby("class", sort=False).true_prior.first()
            rows.append([DNAME.get(d, d), site, "–", "–", "true"] + [f"{first[c]:.3f}" for c in CLASSES])
            for (m, s), h in g.groupby(["model", "strategy"], sort=False):
                h = h.set_index("class")
                for col, label in (("source_prior", "source"), ("em_prior", "EM estimate")):
                    rows.append([DNAME.get(d, d), site, _model(m), _name(s), label]
                                + [f"{h[col][c]:.3f}" for c in CLASSES])
        _table(doc, ["Set", "Site", "Model", "Condition", "Prior"] + CLASSES, rows)

    for name, cap in (("learning_curves", "Figure S1. Training and validation curves under baseline training (first fold)."),
                      ("confusion", "Figure S2. Normalized confusion matrix of the best architecture under baseline training."),
                      ("reliability", "Figure S3. Reliability diagram of the best architecture under baseline training."),
                      ("effects_budget", "Figure S4. Change in macro-F1 for the label-budget comparisons.")):
        p = os.path.join(out, f"fig_{name}.png")
        if os.path.exists(p):
            doc.add_picture(p, width=Cm(20 if name == "learning_curves" else 12))
            doc.add_paragraph(cap)
    _fix_settings(doc)
    path = os.path.join(out, "Supplementary_Material.docx")
    doc.save(path)
    if missing:
        print("supplement: no source for " + ", ".join(missing) + " (those tables are left out)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/main")
    a = ap.parse_args()
    print("written:", write_supplement(os.path.join(a.results, "analysis"), a.results))
