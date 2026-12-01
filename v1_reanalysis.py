"""CPU-only re-analysis of the EXISTING v1 results (the predictions the published manuscript reports).

    python v1_reanalysis.py --results <v1 output>/results/main \
        --isic-gt ISIC_2019_Training_GroundTruth.csv --isic-meta ISIC_2019_Training_Metadata.csv \
        --ham-meta HAM10000_metadata.csv [--out results_v1_reanalysis] [--bootstrap 2000]

Nothing is trained and no prediction is changed: the v1 files are only read. This file is an adapter
between the v1 result files and the statistics of stats.py (paired cluster bootstrap, exact McNemar, Holm,
EM prior adaptation, per-site views); the v1 code itself is not edited.

v1 layout (run_experiments.py of the commit before PR #1):
    <results>/fold<k>/<model>/<condition>.npz   probs, y, image_id, lesion_id (test fold of HAM10000),
                                                ext_isic2019, ext_ph2 (probabilities only, no ids)
    <results>/fold<k>/<model>/<condition>.json  metrics computed when the run was made
    <results>/external_isic2019.csv, external_ph2.csv   image_id, dx: the row order of ext_<name>
    <results>/folds.csv, splits/fold<k>.json    fold of every HAM10000 image, image ids of every split
The external rows are rebuilt a second time from the public ISIC 2019 ground truth and the HAM10000
metadata with the rule of v1 (external.load_isic2019) and compared with external_isic2019.csv.

Steps (main): inventory -> row reconstruction checks -> GATE (the published v1 numbers must be reproduced
from the files; if not, the script stops with exit code 2 and writes only the inventory, the checks and
the gate table) -> re-analysis. The v1 external comparisons (the script `ext.py` of the v1 Kaggle notebook)
are: mean class probabilities of the 5 fold models, macro-F1 over the 7 classes, families `ext_full` and
`ext_budget`, Holm over the comparisons of a family, "significant" = Holm-adjusted bootstrap p < 0.05 and a
95 % interval that excludes 0. Those definitions are kept here; README.md of the output folder lists the
files.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import zipfile
import zlib

import numpy as np
import pandas as pd

import stats
from config import CLASSES

C = len(CLASSES)
LABEL = {c: i for i, c in enumerate(CLASSES)}
ISIC_MAP = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl", "DF": "df", "VASC": "vasc"}

# ------------------------------------------------------------------ v1 definitions (analyze.py / ext.py of v1)
V1_MODELS = ["cnn", "resnet50", "inceptionv3", "mobilenetv2", "efficientnet_b0", "vit_b16"]
V1_BUDGET_STRATEGIES = ["sup50", "selftrain", "st_cwl", "fixmatch", "random", "al_lc", "al_entropy", "al_bald",
                        "al_coreset", "al_cwl"]
V1_FULL_FAMILY = [(s, "baseline") for s in ["cwl", "focal", "oversample", "dcgan", "diffusion"]]
V1_BUDGET_FAMILY = [("selftrain", "sup50"), ("st_cwl", "sup50"), ("fixmatch", "sup50"), ("al_lc", "random"),
                    ("al_entropy", "random"), ("al_bald", "random"), ("al_coreset", "random"), ("al_cwl", "al_lc"),
                    ("st_cwl", "selftrain")]
ALPHA = 0.05

# The published values the files must reproduce before anything is analysed.
GATE_EXTERNAL = [  # family, model, condition, reference, delta macro-F1, n01, n10
    ("ext_full", "cnn", "cwl", "baseline", -0.0070192, 5072, 2019),
    ("ext_full", "resnet50", "diffusion", "baseline", +0.0489246, 804, 1422),
    ("ext_budget", "efficientnet_b0", "st_cwl", "selftrain", -0.0217198, 616, 344),
]
GATE_TABLE3 = {"cnn": 0.448, "resnet50": 0.691, "mobilenetv2": 0.676, "efficientnet_b0": 0.694, "vit_b16": 0.653}


# ------------------------------------------------------------------ reading the v1 files
class _ArrayUnpickler(pickle.Unpickler):
    """The id arrays of a v1 .npz are numpy object arrays, i.e. pickles. Only what such an array needs is
    allowed; anything else in the file raises instead of being run."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused to load {module}.{name} from a prediction file")
        return super().find_class(module, name)


def _read_member(fp):
    fmt = np.lib.format
    version = fmt.read_magic(fp)
    if version == (1, 0):
        shape, _, dtype = fmt.read_array_header_1_0(fp)
    elif version == (2, 0):
        shape, _, dtype = fmt.read_array_header_2_0(fp)
    else:
        raise ValueError(f"unsupported .npy version {version}")
    if dtype.hasobject:
        arr = _ArrayUnpickler(fp).load()
        if not isinstance(arr, np.ndarray) or arr.shape != shape:
            raise ValueError("object array does not match its header")
        return arr
    fp.seek(0)
    return fmt.read_array(fp, allow_pickle=False)


def load_npz(path):
    """{name: array} of a .npz, read-only. Object arrays (image_id, lesion_id) go through _ArrayUnpickler."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            with zf.open(member) as fp:
                out[member[:-4] if member.endswith(".npy") else member] = _read_member(fp)
    return out


def load_runs(res_dir):
    """{(fold, model, condition): dict(info, probs, y, image_id, lesion_id, ext={name: probs})}."""
    runs = {}
    for js in sorted(glob.glob(os.path.join(res_dir, "fold*", "*", "*.json"))):
        info = json.load(open(js))
        z = load_npz(js[:-5] + ".npz")
        runs[(info["fold"], info["model"], info["strategy"])] = dict(
            info=info, probs=z["probs"], y=np.asarray(z["y"]).astype(int),
            image_id=np.asarray(z["image_id"]).astype(str), lesion_id=np.asarray(z["lesion_id"]).astype(str),
            ext={k[4:]: z[k] for k in z if k.startswith("ext_")})
    return runs


def inventory(runs, tree="main"):
    """One row per run: what its .npz holds."""
    rows = []
    for (k, m, s), r in sorted(runs.items()):
        rows.append(dict(
            tree=tree, fold=k, model=m, condition=s, regime="budget" if s in V1_BUDGET_STRATEGIES else "full",
            n_test=len(r["y"]), test_probs_shape="x".join(map(str, r["probs"].shape)),
            test_image_ids=len(r["image_id"]), test_lesion_ids=len(set(r["lesion_id"])),
            ext_isic2019_rows=len(r["ext"]["isic2019"]) if "isic2019" in r["ext"] else 0,
            ext_ph2_rows=len(r["ext"]["ph2"]) if "ph2" in r["ext"] else 0,
            external_ids_in_npz=False,
            probs_sum_to_one=bool(np.allclose(r["probs"].sum(1), 1, atol=1e-4)
                                  and all(np.allclose(p.sum(1), 1, atol=1e-4) for p in r["ext"].values()))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ which image is a row
def isic2019_rows(gt_csv, ham_ids):
    """image_id and dx of the external ISIC 2019 images in the row order of v1 (external.load_isic2019 of
    v1): one of the 7 HAM10000 classes (drops SCC and UNK), not a HAM10000 image, sorted by image_id. v1
    also dropped an image without a file on disk; that cannot be checked without the images."""
    gt = pd.read_csv(gt_csv)
    cols = list(ISIC_MAP)
    gt = gt[gt[cols].sum(axis=1) == 1].copy()
    gt["dx"] = gt[cols].idxmax(axis=1).map(ISIC_MAP)
    gt["image_id"] = gt["image"].astype(str)
    base = gt.image_id.str.replace("_downsampled", "", regex=False)
    gt = gt[~base.isin(set(ham_ids))]
    return gt.sort_values("image_id").reset_index(drop=True)[["image_id", "dx"]]


def isic2019_truth(order_csv, meta_csv=None):
    """Labels, bootstrap clusters and sites of the ISIC 2019 rows. order_csv = external_isic2019.csv of the
    results (the order of ext_isic2019). lesion_id from ISIC_2019_Training_Metadata.csv; the cluster of an
    image without one is the image itself (as external.load_isic2019 of the analysis-v2 code). Site: BCN or
    MSK by external.isic2019_site (lesion_id prefix, else the image name)."""
    from external import isic2019_site          # imported here: external.py pulls in torch
    e = pd.read_csv(order_csv)
    e["image_id"] = e.image_id.astype(str)
    e["lesion_id"] = np.nan
    if meta_csv:
        md = pd.read_csv(meta_csv).dropna(subset=["lesion_id"]).drop_duplicates("image")
        e["lesion_id"] = e.image_id.map(md.set_index("image").lesion_id.astype(str))
    has = e.lesion_id.notna().values
    cluster = e.lesion_id.where(e.lesion_id.notna(), e.image_id).astype(str).values
    site = isic2019_site(e.image_id, e.lesion_id)
    return dict(y=e.dx.map(LABEL).values.astype(int), image_id=e.image_id.values, lesion_id=cluster, has_lesion=has,
                site=site.site.astype(str).values, site_rule=site.site_rule.astype(str).values)


def ph2_truth(order_csv):
    e = pd.read_csv(order_csv)
    ids = e.image_id.astype(str).values
    return dict(y=e.dx.map(LABEL).values.astype(int), image_id=ids, lesion_id=ids.copy(),
                has_lesion=np.zeros(len(ids), bool), site=None)


def image_level(truth):
    """The same rows with every image as its own bootstrap cluster."""
    return dict(truth, lesion_id=np.asarray(truth["image_id"]).copy(), has_lesion=np.zeros(len(truth["y"]), bool))


def check_rows(runs, res_dir, truths, ham_meta=None, isic_gt=None, cache_ids=None):
    """Checks that tie every prediction row to one image. Returns a frame (check, ok, detail)."""
    rows = []
    add = lambda check, ok, detail: rows.append(dict(check=check, ok=bool(ok), detail=str(detail)))
    folds = pd.read_csv(os.path.join(res_dir, "folds.csv"))
    folds["image_id"] = folds.image_id.astype(str)
    by_image = folds.set_index("image_id")
    bad_ids = bad_les = bad_y = bad_split = 0
    for (k, m, s), r in runs.items():
        want = folds[folds.fold == k]                              # v1: meta sorted by image_id, test = fold k
        bad_ids += list(r["image_id"]) != list(want.image_id)
        bad_les += list(r["lesion_id"]) != list(by_image.lesion_id.reindex(r["image_id"]).astype(str))
        bad_y += list(r["y"]) != list(by_image.dx.reindex(r["image_id"]).map(LABEL))
        split = os.path.join(res_dir, "splits", f"fold{k}.json")
        bad_split += (not os.path.exists(split)) or json.load(open(split))["test"] != list(r["image_id"])
    n = len(runs)
    add("internal: image_id of every .npz = images of its fold in folds.csv, in order", bad_ids == 0, f"{n - bad_ids} of {n} runs")
    add("internal: lesion_id of every .npz = folds.csv", bad_les == 0, f"{n - bad_les} of {n} runs")
    add("internal: y of every .npz = dx of folds.csv", bad_y == 0, f"{n - bad_y} of {n} runs")
    add("internal: image_id of every .npz = 'test' of splits/fold<k>.json, in order", bad_split == 0, f"{n - bad_split} of {n} runs")
    per_model, n_folds = {}, folds.fold.nunique()
    for (k, m, s), r in runs.items():
        per_model.setdefault((m, s), []).append(r["image_id"])
    whole = {ms: np.concatenate(p) for ms, p in per_model.items() if len(p) == n_folds}
    full = [ms for ms, ids in whole.items() if len(ids) == len(folds) and len(set(ids)) == len(folds)]
    add(f"internal: the {n_folds} folds of a condition cover every HAM10000 image once", len(full) == len(whole),
        f"{len(full)} of {len(whole)} model x condition with every fold ({len(per_model) - len(whole)} without); {len(folds)} images")
    if ham_meta:
        ham = pd.read_csv(ham_meta).sort_values("image_id").reset_index(drop=True)
        same = (list(ham.image_id) == list(folds.image_id) and list(ham.lesion_id) == list(folds.lesion_id)
                and list(ham.dx) == list(folds.dx))
        add("internal: folds.csv = HAM10000_metadata.csv sorted by image_id (image, lesion, dx)", same,
            f"{len(ham)} images, {ham.lesion_id.nunique()} lesions")
        lesion_folds = folds.groupby("lesion_id").fold.nunique().max()
        add("internal: no lesion in two folds", lesion_folds == 1, f"max folds per lesion {lesion_folds}")
    for name, t in truths.items():
        sizes = {len(r["ext"][name]) for r in runs.values() if name in r["ext"]}
        have = sum(name in r["ext"] for r in runs.values())
        add(f"{name}: every .npz has ext_{name} with one row per image of external_{name}.csv",
            sizes == {len(t["y"])} and have == n, f"{have} of {n} runs, rows {sorted(sizes)}, csv {len(t['y'])}")
        add(f"{name}: external_{name}.csv is sorted by image_id without duplicates",
            list(t["image_id"]) == sorted(set(t["image_id"])), f"{len(t['image_id'])} images")
        # the metrics stored with each run were computed on Kaggle from the images themselves: the same
        # number from the saved probabilities and the rebuilt labels shows the rows are those images
        key = "macro_f1" if name == "isic2019" else "mel_auc"
        diffs = [abs(stats.statistic(t["y"], r["ext"][name], key) - r["info"]["external_metrics"][name][key])
                 for r in runs.values() if name in r["ext"] and name in r["info"].get("external_metrics", {})]
        add(f"{name}: {key} of every run from the saved probabilities and rebuilt labels = the value stored in its .json",
            bool(diffs) and max(diffs) < 1e-9, f"{len(diffs)} runs, max abs difference {max(diffs) if diffs else float('nan'):.2e}")
    if isic_gt and ham_meta and "isic2019" in truths:
        rebuilt = isic2019_rows(isic_gt, pd.read_csv(ham_meta).image_id.astype(str))
        t = truths["isic2019"]
        same = list(rebuilt.image_id) == list(t["image_id"]) and list(rebuilt.dx.map(LABEL)) == list(t["y"])
        add("isic2019: external_isic2019.csv = rows rebuilt from ISIC_2019_Training_GroundTruth.csv and "
            "HAM10000_metadata.csv with the v1 rule (image and dx, in order)", same,
            f"rebuilt {len(rebuilt)}, csv {len(t['y'])}, only rebuilt {len(set(rebuilt.image_id) - set(t['image_id']))}, "
            f"only csv {len(set(t['image_id']) - set(rebuilt.image_id))}")
    for name, path in (cache_ids or {}).items():
        if path and os.path.exists(path) and name in truths:
            ids = [str(x) for x in json.load(open(path))]
            add(f"{name}: image order of the v1 image cache (images_224_ids.json) = external_{name}.csv",
                ids == list(truths[name]["image_id"]), f"{len(ids)} ids")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ pooling and ensembles (as v1)
def pooled(runs, m, s):
    """Pooled out-of-fold predictions of one model and condition (None if no fold)."""
    parts = [runs[k] for k in sorted(runs) if k[1] == m and k[2] == s]
    if not parts:
        return None
    return {f: np.concatenate([p[f] for p in parts]) for f in ("probs", "y", "image_id", "lesion_id")}


def ensemble(runs, m, s, name, truth, n_folds):
    """Mean class probabilities of the fold models on an external set (None unless every fold is there)."""
    parts = [runs[k]["ext"][name] for k in sorted(runs) if k[1] == m and k[2] == s and name in runs[k]["ext"]]
    if len(parts) != n_folds or any(len(p) != len(truth["y"]) for p in parts):
        return None
    return dict(truth, probs=np.mean(parts, 0))


def source_prior(runs, m, s):
    """Source prior of a condition for the prior-shift analyses (stats.py): the mean class probability of its
    pooled out-of-fold predictions on HAM10000."""
    p = pooled(runs, m, s)
    return None if p is None else p["probs"].astype(float).mean(0)


def models_of(runs):
    models = [m for m in V1_MODELS if m in {k[1] for k in runs}]
    budget = [m for m in models if {k[2] for k in runs if k[1] == m} & set(V1_BUDGET_STRATEGIES)]
    return models, budget


def family_comparisons(runs):
    """[(family, model, condition, reference)] of the two v1 external families, for the pairs whose two
    conditions have every fold."""
    n_folds = len({k[0] for k in runs})
    models, budget = models_of(runs)
    done = lambda m, s: sum(1 for k in runs if k[1] == m and k[2] == s) == n_folds
    return [(fam, m, s, ref) for fam, pairs, ms in (("ext_full", V1_FULL_FAMILY, models), ("ext_budget", V1_BUDGET_FAMILY, budget))
            for m in ms for s, ref in pairs if done(m, s) and done(m, ref)]


def v1_seed(*parts):
    """Bootstrap seed. ('ext', model, condition, reference) is the seed of the v1 notebook."""
    return zlib.crc32("|".join(parts).encode())


def point(a, b, metric="macro_f1", classes=None):
    """Delta of the statistic and the McNemar counts of two predictions on the same rows (no bootstrap)."""
    y = a["y"]
    ca, cb = a["probs"].argmax(1) == y, b["probs"].argmax(1) == y
    return dict(delta=stats.statistic(y, a["probs"], metric, None, classes) - stats.statistic(y, b["probs"], metric, None, classes),
                n01=int((~ca & cb).sum()), n10=int((ca & ~cb).sum()))


# ------------------------------------------------------------------ the gate
def gate(runs, isic):
    """The published v1 numbers against the same numbers from the files. Frame (item, published, recomputed,
    match); the re-analysis runs only if every row matches."""
    n_folds = len({k[0] for k in runs})
    rows = []
    for fam, m, s, ref, d, n01, n10 in GATE_EXTERNAL:
        a, b = ensemble(runs, m, s, "isic2019", isic, n_folds), ensemble(runs, m, ref, "isic2019", isic, n_folds)
        got = point(a, b) if a is not None and b is not None else dict(delta=np.nan, n01=-1, n10=-1)
        label = f"{fam} {m} {s} vs {ref}"
        rows.append(dict(item=f"{label}: delta macro-F1", published=d, recomputed=got["delta"],
                         match=bool(np.isfinite(got["delta"]) and round(got["delta"], 7) == round(d, 7))))
        rows.append(dict(item=f"{label}: n01", published=n01, recomputed=got["n01"], match=got["n01"] == n01))
        rows.append(dict(item=f"{label}: n10", published=n10, recomputed=got["n10"], match=got["n10"] == n10))
    for m, want in GATE_TABLE3.items():
        per_fold = [stats.statistic(runs[k]["y"], runs[k]["probs"], "macro_f1") for k in sorted(runs)
                    if k[1] == m and k[2] == "baseline"]
        got = float(np.mean(per_fold)) if len(per_fold) == n_folds else np.nan
        rows.append(dict(item=f"Table 3 {m} baseline: internal macro-F1 (mean of {n_folds} folds)", published=want,
                         recomputed=got, match=bool(np.isfinite(got) and round(got, 3) == want)))
    return pd.DataFrame(rows)


def check_internal(runs, comparisons_csv):
    """Every internal comparison of the v1 analysis (analysis/comparisons.csv: pooled out-of-fold predictions)
    against the same delta macro-F1 and McNemar counts from the files. Not part of the gate; written next to it."""
    old = pd.read_csv(comparisons_csv)
    rows = []
    for r in old.itertuples():
        a, b = pooled(runs, r.model, r.strategy), pooled(runs, r.model, r.reference)
        same_rows = a is not None and b is not None and list(a["image_id"]) == list(b["image_id"])
        got = point(a, b) if same_rows else dict(delta=np.nan, n01=-1, n10=-1)
        rows.append(dict(family=r.family, model=r.model, strategy=r.strategy, reference=r.reference, n=r.n,
                         v1_d_macro_f1=r.d_macro_f1, recomputed_d_macro_f1=got["delta"], v1_n01=r.n01,
                         recomputed_n01=got["n01"], v1_n10=r.n10, recomputed_n10=got["n10"],
                         match=bool(same_rows and abs(got["delta"] - r.d_macro_f1) < 1e-12 and got["n01"] == r.n01
                                    and got["n10"] == r.n10 and len(a["y"]) == r.n)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ comparisons
KEYS = ["dataset", "site", "adjustment", "bootstrap", "family"]


def decide_v1(df):
    """Holm within each family of each analysis, over the comparisons that exist (as v1), and the v1 rule
    for `significant`: Holm-adjusted bootstrap p < 0.05 and a 95 % interval that excludes 0."""
    df = df.copy()
    df["p_boot_holm"], df["p_mcnemar_holm"] = np.nan, np.nan
    for _, idx in df.groupby(KEYS, sort=False).groups.items():
        df.loc[idx, "p_boot_holm"] = stats.holm(df.loc[idx, "p_boot"])
        df.loc[idx, "p_mcnemar_holm"] = stats.holm(df.loc[idx, "p_mcnemar"])
        df.loc[idx, "family_size"] = len(idx)
    df["family_size"] = df.family_size.astype(int)
    df["significant"] = (df.p_boot_holm < ALPHA) & ((df.lo > 0) | (df.hi < 0))
    df["direction"] = np.where(~df.significant, "ns", np.where(df.delta > 0, "gain", "loss"))
    df["mcnemar_significant"] = df.p_mcnemar_holm < ALPHA
    return df


def _paired(task):
    return stats.paired_test(*task)


def compare(dataset, comparisons, get_views, B, wanted, bootstrap, seed_prefix="ext", jobs=1):
    """Paired tests (stats.paired_test) of every comparison under every (site, adjustment) of `wanted`.
    get_views(model, condition) -> stats.external_views(...). The seed of the whole set as predicted is the
    v1 seed; the other analyses add the site and the adjustment to it. Every test has its own seed, so the
    result does not depend on `jobs` (the number of processes)."""
    metric = stats.EXTERNAL_METRIC[dataset]
    rows, tasks = [], []
    for fam, m, s, ref in comparisons:
        va, vb = get_views(m, s), get_views(m, ref)
        for site, how in wanted:
            if va is None or vb is None or (site, how) not in va or (site, how) not in vb:
                continue
            a, b = va[(site, how)], vb[(site, how)]
            seed = v1_seed(seed_prefix, m, s, ref) if (site, how) == ("all", "raw") else v1_seed(seed_prefix, site, how, m, s, ref)
            rows.append(dict(dataset=dataset, site=site, adjustment=how, bootstrap=bootstrap, family=fam, model=m,
                             strategy=s, reference=ref, metric=metric))
            keep = ("probs", "y", "image_id", "lesion_id", "has_lesion")
            tasks.append(({k: a[k] for k in keep}, {k: b[k] for k in keep}, B, seed, metric, a["classes"]))
    if jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_paired, tasks))
    else:
        results = [_paired(t) for t in tasks]
    return pd.DataFrame([dict(r, **res) for r, res in zip(rows, results)])


def summarise(df):
    """Counts per analysis and family, and over both families."""
    rows = []
    for keys, g in df.groupby(KEYS[:4], sort=False):
        for fam, h in list(g.groupby("family", sort=False)) + [("both", g)]:
            rows.append(dict(zip(KEYS[:4], keys), family=fam, comparisons=len(h), significant=int(h.significant.sum()),
                             significant_gain=int((h.direction == "gain").sum()),
                             significant_loss=int((h.direction == "loss").sum()),
                             mcnemar_holm_significant=int(h.mcnemar_significant.sum())))
    return pd.DataFrame(rows)


def by_comparison(df, analyses):
    """One row per comparison, one group of columns per analysis: delta, interval, Holm p, direction."""
    ids = ["family", "model", "strategy", "reference"]
    out = None
    for label, (site, how, boot) in analyses.items():
        g = df[(df.site == site) & (df.adjustment == how) & (df.bootstrap == boot)]
        g = g[ids + ["delta", "lo", "hi", "p_boot_holm", "direction"]].rename(
            columns={c: f"{label}_{c}" for c in ("delta", "lo", "hi", "p_boot_holm", "direction")})
        out = g if out is None else out.merge(g, on=ids, how="left")
    return out


def check_published(table, df):
    """The table printed by the v1 notebook (4 decimals) against the comparisons recomputed here with the
    same seed, once with lesion clusters and once with image clusters."""
    ids = ["family", "model", "strategy", "reference"]
    pub = pd.read_csv(table)
    out = pub[ids + ["n", "d_macro_f1", "f1_lo", "f1_hi", "d_acc", "p_mcnemar_holm", "p_boot", "p_boot_holm", "significant"]].rename(
        columns={c: f"published_{c}" for c in pub.columns if c not in ids})
    raw = df[(df.site == "all") & (df.adjustment == "raw")]
    eq = lambda a, b: np.isclose(np.round(a.astype(float), 4), b.astype(float), atol=5e-5)
    for boot in ("lesion", "image"):
        g = raw[raw.bootstrap == boot][ids + ["n", "delta", "lo", "hi", "d_acc", "p_mcnemar_holm", "p_boot", "p_boot_holm", "significant"]]
        out = out.merge(g.rename(columns={c: f"{boot}_{c}" for c in g.columns if c not in ids}), on=ids, how="left")
        out[f"{boot}_point_match"] = (eq(out[f"{boot}_delta"], out.published_d_macro_f1) & eq(out[f"{boot}_d_acc"], out.published_d_acc)
                                      & (out[f"{boot}_n"] == out.published_n) & eq(out[f"{boot}_p_mcnemar_holm"], out.published_p_mcnemar_holm))
        out[f"{boot}_bootstrap_match"] = (eq(out[f"{boot}_lo"], out.published_f1_lo) & eq(out[f"{boot}_hi"], out.published_f1_hi)
                                          & eq(out[f"{boot}_p_boot"], out.published_p_boot)
                                          & eq(out[f"{boot}_p_boot_holm"], out.published_p_boot_holm)
                                          & (out[f"{boot}_significant"].astype(bool) == out.published_significant.astype(bool)))
    return out


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="results/main of the v1 run (fold*/, folds.csv, external_*.csv)")
    ap.add_argument("--isic-gt", required=True, help="ISIC_2019_Training_GroundTruth.csv")
    ap.add_argument("--isic-meta", required=True, help="ISIC_2019_Training_Metadata.csv (lesion_id)")
    ap.add_argument("--ham-meta", required=True, help="HAM10000_metadata.csv")
    ap.add_argument("--sens", default=None, help="results/sens of the v1 run (inventory only)")
    ap.add_argument("--cache", default=None, help="cache/ of the v1 run (images_224_ids.json of the external sets; optional check)")
    ap.add_argument("--out", default="results_v1_reanalysis")
    ap.add_argument("--published-table", default=None,
                    help="table printed by the v1 notebook (default: <out>/published_table_v1_notebook.csv if it exists)")
    ap.add_argument("--bootstrap", type=int, default=stats.N_BOOT)
    ap.add_argument("--jobs", type=int, default=1, help="processes for the bootstrap tests (the numbers do not depend on it)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    save = lambda df, name: df.to_csv(os.path.join(a.out, name), index=False)

    # ---------------- 1. inventory
    runs = load_runs(a.results)
    if not runs:
        raise SystemExit(f"no runs under {a.results}")
    inv = [inventory(runs)]
    for d in sorted(glob.glob(os.path.join(a.sens, "*=*"))) if a.sens else []:
        inv.append(inventory(load_runs(d), tree="sens/" + os.path.basename(d)))
    inv = pd.concat(inv, ignore_index=True)
    save(inv, "inventory.csv")
    n_folds = len({k[0] for k in runs})
    models, budget_models = models_of(runs)
    print(f"inventory: {len(runs)} runs in main, folds {sorted({k[0] for k in runs})}, models {models}, "
          f"label-budget models {budget_models}; {len(inv) - len(runs)} sensitivity runs")

    # ---------------- 2. which image is a row
    isic = isic2019_truth(os.path.join(a.results, "external_isic2019.csv"), a.isic_meta)
    ph2 = ph2_truth(os.path.join(a.results, "external_ph2.csv"))
    cache = {n: os.path.join(a.cache, n, "images_224_ids.json") for n in ("isic2019", "ph2")} if a.cache else {}
    checks = check_rows(runs, a.results, {"isic2019": isic, "ph2": ph2}, a.ham_meta, a.isic_gt, cache)
    save(checks, "row_reconstruction_checks.csv")
    print(checks.to_string(index=False))
    if not checks.ok.all():
        print("STOP: a row reconstruction check failed; nothing was analysed")
        return 2

    # ---------------- 3. gate
    g = gate(runs, isic)
    save(g, "gate.csv")
    print(g.to_string(index=False))
    v1_internal = os.path.join(a.results, "analysis", "comparisons.csv")
    if os.path.exists(v1_internal):
        ci = check_internal(runs, v1_internal)
        save(ci, "gate_internal_comparisons.csv")
        print(f"internal comparisons of the v1 analysis reproduced: {int(ci.match.sum())} of {len(ci)}")
    if not g.match.all():
        print("STOP: the gate failed, the published v1 values are not reproduced; nothing was analysed")
        return 2
    print("gate passed")

    # ---------------- 4a-c. ISIC 2019: lesion-clustered bootstrap, prior shift, sites
    comparisons = family_comparisons(runs)
    views, views_img = {}, {}
    def get_views(m, s):
        if (m, s) not in views:
            e = ensemble(runs, m, s, "isic2019", isic, n_folds)
            views[(m, s)] = None if e is None else stats.external_views("isic2019", e, e["probs"], source_prior(runs, m, s))
        return views[(m, s)]
    def get_views_image(m, s):
        if (m, s) not in views_img:
            e = ensemble(runs, m, s, "isic2019", image_level(isic), n_folds)
            views_img[(m, s)] = None if e is None else stats.external_views("isic2019", e, e["probs"], None)
        return views_img[(m, s)]
    lesion = [("all", "raw"), ("all", "em"), ("all", "oracle"), ("BCN", "raw"), ("BCN", "em"), ("MSK", "raw"), ("MSK", "em")]
    cmp_isic = decide_v1(pd.concat([
        compare("isic2019", comparisons, get_views_image, a.bootstrap, [("all", "raw")], "image", jobs=a.jobs),
        compare("isic2019", comparisons, get_views, a.bootstrap, lesion, "lesion", jobs=a.jobs)], ignore_index=True))
    save(cmp_isic, "isic2019_comparisons.csv")
    save(summarise(cmp_isic), "isic2019_summary.csv")
    wide = by_comparison(cmp_isic, {"image_raw": ("all", "raw", "image"), "lesion_raw": ("all", "raw", "lesion"),
                                    "lesion_em": ("all", "em", "lesion"), "lesion_oracle": ("all", "oracle", "lesion"),
                                    "bcn_raw": ("BCN", "raw", "lesion"), "bcn_em": ("BCN", "em", "lesion"),
                                    "msk_raw": ("MSK", "raw", "lesion"), "msk_em": ("MSK", "em", "lesion")})
    save(wide, "isic2019_by_comparison.csv")

    strategies = sorted({k[2] for k in runs}, key=lambda s: (s in V1_BUDGET_STRATEGIES, s))
    shift, priors = stats.prior_shift_tables(lambda name, m, s: get_views(m, s) if name == "isic2019" else None,
                                             models, strategies)
    save(shift, "isic2019_prior_shift.csv")
    save(priors, "isic2019_priors.csv")

    srows = []
    for site in ["all", "BCN", "MSK", "unknown"]:
        i = np.ones(len(isic["y"]), bool) if site == "all" else isic["site"] == site
        has = isic["has_lesion"][i]
        srows.append(dict(site=site, images=int(i.sum()), images_with_lesion_id=int(has.sum()),
                          images_without_lesion_id=int((~has).sum()), lesions=len(set(isic["lesion_id"][i][has])),
                          bootstrap_clusters=len(set(isic["lesion_id"][i])),
                          max_images_per_lesion=int(pd.Series(isic["lesion_id"][i][has]).value_counts().max()) if has.any() else 0,
                          site_by_lesion_id_prefix=int((isic["site_rule"][i] == "lesion_id prefix").sum()),
                          site_by_image_name=int((isic["site_rule"][i] == "image name").sum()),
                          **{f"n_{c}": int((isic["y"][i] == k).sum()) for k, c in enumerate(CLASSES)}))
    save(pd.DataFrame(srows), "isic2019_sites.csv")

    table = a.published_table or os.path.join(a.out, "published_table_v1_notebook.csv")
    if os.path.exists(table):
        pc = check_published(table, cmp_isic)
        save(pc, "published_table_check.csv")
        print(f"published table: point values match {int(pc.lesion_point_match.sum())}/{len(pc)}; bootstrap columns match "
              f"with lesion clusters {int(pc.lesion_bootstrap_match.sum())}/{len(pc)}, with image clusters "
              f"{int(pc.image_bootstrap_match.sum())}/{len(pc)}")

    # ---------------- 4d. PH2: melanoma AUC, method of stats.py, Holm as v1
    ph2_views = {}
    def get_ph2(m, s):
        if (m, s) not in ph2_views:
            e = ensemble(runs, m, s, "ph2", ph2, n_folds)
            ph2_views[(m, s)] = None if e is None else stats.external_views("ph2", e, e["probs"])
        return ph2_views[(m, s)]
    cmp_ph2 = decide_v1(compare("ph2", comparisons, get_ph2, a.bootstrap, [("all", "raw")], "image", seed_prefix="ph2", jobs=a.jobs))
    save(cmp_ph2, "ph2_comparisons.csv")
    save(summarise(cmp_ph2), "ph2_summary.csv")

    print(summarise(cmp_isic).to_string(index=False))
    print(summarise(cmp_ph2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
