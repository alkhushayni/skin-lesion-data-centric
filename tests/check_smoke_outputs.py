"""Checks the analysis files of the smoke test (called by tests/smoke.sh; the numbers are meaningless).

    python tests/check_smoke_outputs.py <results>/analysis
"""
import glob
import json
import os
import sys

import pandas as pd
from docx import Document

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (AL_STRATEGIES, DEFAULT_BUDGET_STRATEGIES, DEFAULT_LABEL_BUDGETS, EXTRA_BUDGET_STRATEGIES,   # noqa: E402
                    parse_run_name, run_name)

out = sys.argv[1]
res = os.path.dirname(os.path.normpath(out))
read = lambda name: pd.read_csv(os.path.join(out, name))
problems = []


def check(ok, what):
    if not ok:
        problems.append(what)


i, e = read("comparisons_internal.csv"), read("comparisons_external.csv")
check(set(i.family) == {"F1", "F2"}, f"internal families {sorted(set(i.family))}")
check(len(i[i.family == "F1"]) == 8 and len(i[i.family == "F2"]) == 15,
      "8 full-label and 15 label-budget comparisons (5 at each of the 3 budgets)")
check("diffusion_sd" in set(i.strategy) and not {"diffusion", "dcgan", "balanced_softmax"} & set(i.strategy),
      "diffusion_sd is tested (here a stand-in, tests/standin_diffusion_sd.py); conditions outside the protocol are not")
check(set(i.bootstrap_unit) == {"lesion"}, "internal bootstrap is clustered by lesion")
full = {"E1", "E1-em", "E1-BCN", "E1-BCN-em", "E1-MSK", "E1-MSK-em", "E2", "E3", "E3-em"}
budget = {f.replace("E", "EB", 1) for f in full}                 # the label-budget comparisons on the same sets
check(set(e[e.regime == "full"].family) == full and set(e[e.regime == "budget"].family) == budget,
      f"external families {sorted(set(e.family))}")
check((e[e.regime == "full"].groupby("family").size() == 8).all(), "8 comparisons in every external full-label family")
check((e[e.regime == "budget"].groupby("family").size() == 15).all(), "15 comparisons in every external label-budget family")
check(set(e[e.regime == "full"].family_size) == {32} and set(e[e.regime == "budget"].family_size) == {45}
      and set(i[i.family == "F2"].family_size) == {45}, "family sizes")
# label budgets: every label-budget family holds the three budgets, 5 comparisons at each, and every comparison
# is made against the reference (sup or random) of the same budget
for name, t in (("F2", i[i.family == "F2"]), *e[e.regime == "budget"].groupby("family")):
    check(t.groupby("label_budget").size().to_dict() == {b: 5 for b in DEFAULT_LABEL_BUDGETS}, f"{name}: 5 comparisons per budget")
    for r in t.itertuples():
        (cond, b), (ref, ref_b) = parse_run_name(r.strategy), parse_run_name(r.reference)
        check(b == ref_b == r.label_budget and ref == ("random" if cond in AL_STRATEGIES else "sup"),
              f"{name}: {r.strategy} is compared with {r.reference}")
check(i[i.family == "F1"].label_budget.isna().all() and e[e.regime == "full"].label_budget.isna().all(),
      "a full-label comparison has no budget")
check(set(e[e.regime == "full"].reference) == {"baseline"} and "diffusion_sd" in set(e.strategy), "full-label references")
unit = e.groupby("family").bootstrap_unit.first().to_dict()
check(unit.get("E1") == "lesion+image" and unit.get("E2") == "image" and unit.get("E3") == "image"
      and unit.get("EB1") == "lesion+image" and unit.get("EB2") == "image" and unit.get("EB3") == "image",
      f"bootstrap units {unit}")
for t in (i, e):
    for col in ("delta", "lo", "hi", "p_boot", "p_boot_holm", "p_mcnemar", "p_mcnemar_holm", "floor", "meaningful",
                "bootstrap_unit", "family_size"):
        check(col in t.columns and t[col].notna().all(), f"column {col}")
check(set(e[e.pre_registered].family) == {"E1", "E2"}, "pre-registered external families")

shift, priors = read("external_prior_shift.csv"), read("external_priors.csv")
check(set(zip(shift.dataset, shift.site)) == {("isic2019", "all"), ("isic2019", "BCN"), ("isic2019", "MSK"),
                                              ("derm7pt", "all")}, "prior-shift table: sets and sites")
check(shift[["macro_f1_raw", "macro_f1_em", "macro_f1_oracle"]].notna().all().all(), "macro-F1 under raw, em, oracle")
# 12 full-label conditions, the 7 label-budget conditions of the protocol at 3 budgets, the 4 others at 50 %
check(shift.strategy.nunique() == 12 + 7 * 3 + 4, f"prior-shift table holds every run ({shift.strategy.nunique()})")
check(abs(priors.groupby(["dataset", "site", "model", "strategy"]).em_prior.sum() - 1).max() < 1e-6, "EM priors sum to 1")

sets = read("external_sets.csv").set_index(["dataset", "site"])
check(sets.images[("isic2019", "all")] == 126 and sets.images[("isic2019", "BCN")] == 63
      and sets.images[("isic2019", "MSK")] == 63, "ISIC 2019 images per site")
check(sets.images_with_lesion_id[("isic2019", "all")] == 95, "ISIC 2019 images with a lesion_id")
check(sets.images[("derm7pt", "all")] == 45 and sets.akiec[("derm7pt", "all")] == 0, "Derm7pt images")
floors = read("seed_noise.csv")
check(set(floors.scope) == {"internal", "isic2019", "isic2019/all/em", "isic2019/BCN/raw", "isic2019/BCN/em",
                            "isic2019/MSK/raw", "isic2019/MSK/em", "ph2", "derm7pt", "derm7pt/all/em"},
      f"seed-noise scopes {sorted(set(floors.scope))}")
check(floors.floor.notna().all(), "a floor for every analysis")
check(e.floor.notna().all() and i.floor.notna().all(), "every comparison has its floor")

records = sorted(os.path.basename(p) for p in glob.glob(os.path.join(res, "config_*.json")))
pc = read("process_configs.csv")
check(sorted(set(pc.record)) == records and len(records) >= 1, "process_configs.csv lists every record")
doc = Document(os.path.join(out, "Supplementary_Material.docx"))
heads = [p.text for p in doc.paragraphs]
for n in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12):
    check(any(h.startswith(f"Table S{n}.") for h in heads), f"Table S{n} in the supplement")
blocks = [h.split(": ", 1)[1] for h in heads if h.startswith("Process ")]      # in the order the processes started
check(sorted(blocks) == records and len(set(blocks)) == len(blocks), "Table S6: one block per process")
values = json.load(open(os.path.join(out, "values.json"), encoding="utf-8"))
gaps = json.load(open(os.path.join(out, "analysis_gaps.json")))
check(gaps == [], f"no family with missing comparisons or floors: {gaps}")
for key in ("ECMP_ISIC2019_CWL_CNN", "ECMP_ISIC2019_BCN_EM_CWL_CNN", "ECMP_DERM7PT_CWL_CNN", "ECMP_PH2_CWL_CNN",
            "PS_ISIC2019_ALL_ORACLE_BASE_CNN", "CMP_CWLvsBASE_CNN", "FLOOR_CNN", "FLOOR_ISIC2019_MSK_EM_CNN",
            "N_EXT_ISIC2019_BCN", "N_PROCESSES", "CMP_DSDvsBASE_CNN", "ECMP_ISIC2019_DSD_CNN",
            "ECMP_BUDGET_ISIC2019_ST_B10vsSUP_B10_CNN", "ECMP_BUDGET_PH2_ALB_B50vsRND_B50_CNN",
            "ECMP_BUDGET_DERM7PT_FDA_B25vsSUP_B25_CNN", "ECMP_BUDGET_ISIC2019_BCN_EM_ALS_B10vsRND_B10_CNN",
            "N_CMP_BUDGET_ISIC2019", "CMP_ALE_B25vsRND_B25_CNN", "CMP_FDA_B50vsSUP_B50_CNN", "SUP_B10_CNN_MF1",
            "FXM_B50_CNN_MF1", "AL_ROUNDS_B50", "AL_FINAL_N_B10", "N_B10_LABELLED", "N_B50_AL_INITIAL"):
    check(key in values, f"values.json: {key}")
check(values.get("LABEL_BUDGETS") == "10%, 25%, 50%" and values.get("N_CMP_BUDGET") == "15", "label budgets in values.json")

# ---- result files of the label-budget runs: <condition>_b<percent>, the record inside names the same run
folds = sorted(glob.glob(os.path.join(res, "fold*", "cnn")))
check(len(folds) == 5, "five folds")
want = {run_name(s, b) for s in DEFAULT_BUDGET_STRATEGIES for b in DEFAULT_LABEL_BUDGETS} \
    | {run_name(s, 0.5) for s in EXTRA_BUDGET_STRATEGIES}
for d in folds:
    have = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(d, "*.json"))}
    budget_runs = {n for n in have if parse_run_name(n)[1] is not None}
    check(budget_runs == want, f"{d}: label-budget runs {sorted(budget_runs ^ want)}")
    check(all(parse_run_name(n)[0] is not None for n in have), f"{d}: a result file without a known run name")
    check(all(os.path.exists(os.path.join(d, n + ".npz")) for n in have), f"{d}: an .npz for every record")
    check(not glob.glob(os.path.join(d, "_*_state.pt")), f"{d}: temporary checkpoints are removed")
    labelled = {}
    for n in budget_runs:
        info = json.load(open(os.path.join(d, n + ".json")))
        cond, b = parse_run_name(n)
        check(info["strategy"] == n and info["condition"] == cond and info["label_budget"] == b, f"{d}/{n}: record")
        if cond in AL_STRATEGIES:
            labelled.setdefault(b, {})[cond] = (info["extras"]["initial_labelled"], info["extras"]["n_labelled"])
    for b, counts in labelled.items():                       # random and every criterion: same start, same end
        check(len(set(counts.values())) == 1, f"{d}: labelled counts at budget {b}: {counts}")
splits = json.load(open(os.path.join(res, "splits", "fold0.json")))
train, held_out = set(splits["train"]), set(splits["val"]) | set(splits["test"])
for b in ("b10", "b25", "b50"):
    for part, rest in (("labelled", "unlabelled"), ("al_initial", "al_pool")):
        chosen, other = set(splits[f"{b}_{part}"]), set(splits[f"{b}_{rest}"])
        check(chosen | other == train and not chosen & other and not (chosen | other) & held_out,
              f"splits: {b}_{part} and {b}_{rest} are the training fold")
check(set(splits["b10_labelled"]) < set(splits["b25_labelled"]) < set(splits["b50_labelled"]), "nested labelled subsets")
# Derm7pt was passed with --derm7pt-dir to the main run: its configuration record names the folder
main_records = [json.load(open(os.path.join(res, r))) for r in records]
check(all(r["config"]["derm7pt_dir"] and r["derm7pt_dir"] == r["config"]["derm7pt_dir"] for r in main_records),
      "the Derm7pt folder is in the configuration record")
check(sorted(json.dumps(r["label_budget"]) for r in main_records) == ["[0.1, 0.25, 0.5]", "[0.5]"],
      "the label budgets of the two processes are in their records")

if problems:
    sys.exit("SMOKE TEST FAILED: " + "; ".join(problems))
print(f"analysis files checked: {len(i)} internal and {len(e)} external comparisons, {len(shift)} prior-shift rows, "
      f"{len(records)} process record(s) in Table S6")
