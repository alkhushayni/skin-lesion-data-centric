"""External test sets (never used for training, model selection or tuning).

ISIC 2019 (training set with ground truth): only images that are NOT in HAM10000 are used (BCN20000 and
MSK portions). Labels mapped to the HAM10000 classes: MEL->mel, NV->nv, BCC->bcc, AK->akiec, BKL->bkl,
DF->df, VASC->vasc. SCC (absent from HAM10000) and UNK are excluded.
    <isic2019_dir>/ISIC_2019_Training_GroundTruth.csv
    <isic2019_dir>/ISIC_2019_Training_Metadata.csv         (lesion_id; any sub-folder)
    <isic2019_dir>/ISIC_2019_Training_Input/*.jpg          (any sub-folder layout works)
  Every image gets a `lesion_id` where the metadata names one (bootstrap cluster) and a `site`
  (BCN or MSK), see isic2019_site().

PH2: 200 dermoscopic images; melanoma vs (common + atypical) nevus, evaluated as melanoma vs nevus.
    <ph2_dir>/PH2_dataset.txt  (official file)  or  <ph2_dir>/ph2_labels.csv with columns image_id,diagnosis
    <ph2_dir>/**/IMDxxx.bmp

Derm7pt (Kawahara et al. 2019; ANALYSIS_PLAN.md Amendment 1): the dermoscopic image of every case whose
diagnosis maps to one HAM10000 class without ambiguity (DERM7PT_MAP); the other cases are dropped.
    <derm7pt_dir>/**/meta/meta.csv                          (columns diagnosis, derm[, case_num])
    <derm7pt_dir>/**/images/<folder>/<file>.jpg             (the paths of the `derm` column)
  The folder is cfg.derm7pt_dir (run_experiments.py --derm7pt-dir), else the environment variable
  DERM7PT_DIR.

load_external() also writes <out-dir>/external_<name>_meta.csv with every column of the set (lesion_id,
site, source diagnosis): the analysis reads the site and the bootstrap unit from that file.
"""
import os
import re
from glob import glob

import numpy as np
import pandas as pd

from config import CLASSES
from data import build_cache

ISIC_MAP = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl", "DF": "df", "VASC": "vasc"}
# ISIC_0024306 ... ISIC_0034320 are the 10,015 HAM10000 images. In the ISIC 2019 training set the images
# with a lower number (ISIC 2017/2018 archive, many named *_downsampled) are the MSK portion, the images
# with a higher number the BCN20000 portion.
HAM_IMAGE_RANGE = (24306, 34320)

# Derm7pt diagnosis -> HAM10000 class. None = dropped (no HAM10000 class, or the class is not certain).
DERM7PT_MAP = {
    "basal cell carcinoma": ("bcc", "same entity"),
    "blue nevus": ("nv", "melanocytic nevus; HAM10000 'nv' holds all variants of melanocytic nevi"),
    "clark nevus": ("nv", "melanocytic nevus"),
    "combined nevus": ("nv", "melanocytic nevus"),
    "congenital nevus": ("nv", "melanocytic nevus"),
    "dermal nevus": ("nv", "melanocytic nevus"),
    "recurrent nevus": ("nv", "melanocytic nevus that recurred after removal"),
    "reed or spitz nevus": ("nv", "melanocytic nevus (Spitz/Reed variant)"),
    "melanoma": ("mel", "same entity"),
    "melanoma (in situ)": ("mel", "HAM10000 'mel' includes melanoma in situ"),
    "melanoma (less than 0.76 mm)": ("mel", "invasive melanoma"),
    "melanoma (0.76 to 1.5 mm)": ("mel", "invasive melanoma"),
    "melanoma (more than 1.5 mm)": ("mel", "invasive melanoma"),
    "dermatofibroma": ("df", "same entity"),
    "vascular lesion": ("vasc", "HAM10000 'vasc' = vascular lesions"),
    "seborrheic keratosis": ("bkl", "HAM10000 'bkl' includes seborrheic keratosis"),
    "melanoma metastasis": (None, "dropped: a metastasis is not a primary melanoma, HAM10000 'mel' does not name it"),
    "lentigo": (None, "dropped: solar lentigo would be 'bkl', lentigo simplex would not; the label does not say which"),
    "melanosis": (None, "dropped: no HAM10000 class"),
    "miscellaneous": (None, "dropped: no HAM10000 class"),
}
OUT_COLS = ["image_id", "dx", "label", "path", "cluster_id"]


def _find_images(root, exts):
    out = {}
    for e in exts:
        for p in glob(os.path.join(root, "**", f"*.{e}"), recursive=True):
            out.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return out


def _table(df):
    return "  " + df.to_string().replace("\n", "\n  ")


# ---------------------------------------------------------------- ISIC 2019
def isic2019_site(image_id, lesion_id):
    """Site of ISIC 2019 images. Returns a frame with site, site_rule, site_by_lesion and site_by_name.

    Rule 1 (used wherever the metadata gives a lesion_id): the prefix of lesion_id, BCN_* -> BCN,
    MSK* (MSK4_* ...) -> MSK, HAM_* -> HAM (a HAM10000 lesion; not expected among non-HAM images).
    Rule 2 (images without lesion_id): the image name. '*_downsampled' or a number below ISIC_0024306
    (the first HAM10000 image) -> MSK; a number above ISIC_0034320 (the last HAM10000 image) -> BCN.
    Whatever neither rule places is 'unknown' and is left out of the per-site analyses."""
    image_id = pd.Series(image_id).astype(str).reset_index(drop=True)
    lesion_id = pd.Series(lesion_id).reset_index(drop=True)
    prefix = lesion_id.astype(str).str.extract(r"^([A-Za-z]+)")[0].str.upper().where(lesion_id.notna())
    by_lesion = pd.Series(np.nan, index=image_id.index, dtype=object)
    for p in ("BCN", "MSK", "HAM"):
        by_lesion[prefix.fillna("").str.startswith(p)] = p
    num = pd.to_numeric(image_id.str.extract(r"ISIC_(\d+)")[0], errors="coerce")
    by_name = pd.Series(np.nan, index=image_id.index, dtype=object)
    by_name[num > HAM_IMAGE_RANGE[1]] = "BCN"
    by_name[(num < HAM_IMAGE_RANGE[0]) | image_id.str.contains("_downsampled", regex=False)] = "MSK"
    site = by_lesion.where(by_lesion.notna(), by_name)
    rule = pd.Series(np.where(by_lesion.notna(), "lesion_id prefix", np.where(by_name.notna(), "image name", "none")))
    return pd.DataFrame(dict(site=site.fillna("unknown"), site_rule=rule, site_by_lesion=by_lesion,
                             site_by_name=by_name))


def load_isic2019(root, ham_ids, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    gt = pd.read_csv(os.path.join(root, "ISIC_2019_Training_GroundTruth.csv"))
    cols = list(ISIC_MAP)
    gt = gt[gt[cols].sum(axis=1) == 1].copy()                      # drops SCC and UNK
    gt["dx"] = gt[cols].idxmax(1).map(ISIC_MAP)
    gt["image_id"] = gt["image"].astype(str)
    base = gt.image_id.str.replace("_downsampled", "", regex=False)
    gt = gt[~base.isin(set(ham_ids))]                          # remove HAM10000 images
    paths = _find_images(root, ["jpg", "jpeg", "png"])
    gt = gt[gt.image_id.isin(paths)].copy()
    gt["path"] = gt.image_id.map(paths)
    gt["label"] = gt.dx.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    gt = gt.sort_values("image_id").reset_index(drop=True)

    # lesion_id from ISIC_2019_Training_Metadata.csv; bootstrap cluster = the lesion, else the image itself
    gt["lesion_id"] = np.nan
    meta_csv = sorted(glob(os.path.join(root, "**", "ISIC_2019_Training_Metadata.csv"), recursive=True))
    if meta_csv:
        md = pd.read_csv(meta_csv[0])
        if {"image", "lesion_id"} <= set(md.columns):
            md = md.dropna(subset=["lesion_id"]).drop_duplicates("image")
            gt["lesion_id"] = gt.image_id.map(md.set_index("image").lesion_id.astype(str))
        else:
            say(f"ISIC 2019 metadata: {meta_csv[0]} has no columns image and lesion_id; no lesion is used")
    else:
        say(f"ISIC 2019 metadata: ISIC_2019_Training_Metadata.csv not found under {root}; no lesion_id, "
            f"the bootstrap is by image and the site comes from the image names only")
    has = gt.lesion_id.notna()
    gt["cluster_id"] = gt.lesion_id.where(has, gt.image_id)
    say(f"ISIC 2019 lesion_id: {int(has.sum())} of {len(gt)} non-HAM images ({100 * has.mean() if len(gt) else 0:.1f} %) "
        f"have one; {gt.lesion_id.nunique()} lesions, up to "
        f"{int(gt[has].groupby('lesion_id').size().max()) if has.any() else 0} images per lesion; "
        f"{gt.cluster_id.nunique()} bootstrap clusters")

    s = isic2019_site(gt.image_id, gt.lesion_id)
    gt["site"], gt["site_rule"] = s.site.values, s.site_rule.values
    say("ISIC 2019 site: rule 1 = prefix of lesion_id (BCN_* -> BCN, MSK* -> MSK); rule 2, for images without "
        f"lesion_id = image name ('*_downsampled' or number < ISIC_{HAM_IMAGE_RANGE[0]:07d} -> MSK, "
        f"number > ISIC_{HAM_IMAGE_RANGE[1]:07d} -> BCN)")
    say("  images placed by each rule: " + ", ".join(f"{k}: {v}" for k, v in gt.site_rule.value_counts().items()))
    prefixes = gt.lesion_id.dropna().astype(str).str.extract(r"^([A-Za-z0-9]+?)_")[0].fillna("(no prefix)").value_counts()
    say("  lesion_id prefixes: " + (", ".join(f"{k}: {v}" for k, v in prefixes.items()) or "none"))
    both = s.site_by_lesion.notna() & s.site_by_name.notna()
    if both.any():
        agree = (s.site_by_lesion[both] == s.site_by_name[both]).mean()
        say(f"  the two rules agree on {100 * agree:.1f} % of the {int(both.sum())} images where both apply "
            f"(rows: lesion_id prefix, columns: image name)")
        say(_table(pd.crosstab(s.site_by_lesion[both], s.site_by_name[both])))
    n_ham = int((gt.site == "HAM").sum())
    if n_ham:
        say(f"  WARNING: {n_ham} non-HAM images carry a HAM10000 lesion_id (another image of a training lesion). "
            f"They stay in the set (ANALYSIS_PLAN.md defines it by image) and are in no per-site analysis.")
    say("  images per site and class:")
    say(_table(pd.crosstab(gt.site, gt.dx).reindex(columns=CLASSES, fill_value=0).assign(total=lambda t: t.sum(axis=1))))
    return gt[OUT_COLS + ["lesion_id", "site", "site_rule"]]


# ---------------------------------------------------------------- PH2
def load_ph2(root):
    paths = _find_images(root, ["bmp", "jpg", "png"])
    paths = {k: v for k, v in paths.items() if re.fullmatch(r"IMD\d+", k)}
    csv = os.path.join(root, "ph2_labels.csv")
    txt = glob(os.path.join(root, "**", "PH2_dataset.txt"), recursive=True)
    xls = glob(os.path.join(root, "**", "PH2_dataset.xls*"), recursive=True)
    if not os.path.exists(csv) and not txt and xls:
        raw = pd.read_excel(xls[0], header=None)
        hr = next(i for i in range(len(raw)) if raw.iloc[i].astype(str).str.contains("Image Name").any())
        df = raw.iloc[hr + 1:].copy()
        df.columns = [str(c).strip() for c in raw.iloc[hr]]
        name_col = next(c for c in df.columns if "Image Name" in c)
        diag_col = next(c for c in df.columns if "Clinical Diagnosis" in c)
        df = df[df[name_col].astype(str).str.match(r"IMD\d+")]
        df = pd.DataFrame(dict(image_id=df[name_col].astype(str).str.strip(),
                               mel=pd.to_numeric(df[diag_col], errors="coerce") == 2))
    elif os.path.exists(csv):
        df = pd.read_csv(csv)
        df["mel"] = df.diagnosis.astype(str).str.lower().str.contains("mel") | (df.diagnosis.astype(str) == "2")
    else:
        rows, header = [], None
        for line in open(txt[0] if txt else os.path.join(root, "PH2_dataset.txt"), encoding="latin-1"):
            parts = [p.strip() for p in line.split("||")]
            if len(parts) < 4:
                continue
            if header is None and any("Clinical" in p for p in parts):
                header = parts
                continue
            if header and re.fullmatch(r"IMD\d+", parts[1] or ""):
                rows.append(dict(image_id=parts[1], clinical=parts[header.index(next(p for p in header if "Clinical" in p))]))
        df = pd.DataFrame(rows)
        df["mel"] = df.clinical.astype(str).str.strip() == "2"
    df = df[df.image_id.isin(paths)].copy()
    df["path"] = df.image_id.map(paths)
    df["label"] = np.where(df.mel, CLASSES.index("mel"), CLASSES.index("nv"))
    df["dx"] = np.where(df.mel, "mel", "nv")
    df["cluster_id"] = df.image_id                           # one image per lesion
    return df.sort_values("image_id").reset_index(drop=True)[OUT_COLS]


# ---------------------------------------------------------------- Derm7pt
def derm7pt_mapping_table(diagnoses=None):
    """The mapping as a table (source diagnosis, HAM10000 class or 'dropped', reason[, number of cases])."""
    t = pd.DataFrame([dict(derm7pt_diagnosis=k, ham10000_class=v[0] or "dropped", reason=v[1])
                      for k, v in DERM7PT_MAP.items()])
    if diagnoses is not None:
        norm = pd.Series(diagnoses).astype(str).str.strip().str.lower()
        t["cases"] = t.derm7pt_diagnosis.map(norm.value_counts()).fillna(0).astype(int)
        other = norm[~norm.isin(DERM7PT_MAP)].value_counts()
        if len(other):
            t = pd.concat([t, pd.DataFrame(dict(derm7pt_diagnosis=other.index, ham10000_class="dropped",
                                                reason="dropped: not in the mapping table", cases=other.values))],
                          ignore_index=True)
    return t


def load_derm7pt(root, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    found = sorted(glob(os.path.join(root, "**", "meta", "meta.csv"), recursive=True)) or \
        sorted(glob(os.path.join(root, "**", "meta.csv"), recursive=True))
    if not found:
        raise FileNotFoundError(f"Derm7pt: no meta/meta.csv under {root} (expected the release_v0 layout: "
                                f"meta/meta.csv and images/<folder>/<file>.jpg)")
    md = pd.read_csv(found[0])
    if not {"diagnosis", "derm"} <= set(md.columns):
        raise ValueError(f"Derm7pt: {found[0]} needs the columns diagnosis and derm; it has {list(md.columns)}")
    case = md["case_num"] if "case_num" in md.columns else pd.Series(np.arange(1, len(md) + 1), index=md.index)
    md["image_id"] = ["derm7pt_" + (f"{int(c):04d}" if str(c).strip().isdigit() else str(c).strip()) for c in case]
    md["source_dx"] = md.diagnosis.astype(str).str.strip().str.lower()
    table = derm7pt_mapping_table(md.source_dx)
    say("Derm7pt diagnosis -> HAM10000 class (cases in meta.csv):")
    say(_table(table.set_index("derm7pt_diagnosis")))
    md["dx"] = md.source_dx.map({k: v[0] for k, v in DERM7PT_MAP.items()})
    n_all = len(md)
    md = md[md.dx.notna()].copy()
    # dermoscopic image of the case: images/<derm>, compared without case where the exact path is absent
    img_root = os.path.join(os.path.dirname(os.path.dirname(found[0])), "images")
    if not os.path.isdir(img_root):
        img_root = os.path.dirname(found[0])
    index = {os.path.relpath(p, img_root).replace("\\", "/").lower(): p
             for p in glob(os.path.join(img_root, "**", "*.*"), recursive=True)}
    md["path"] = [index.get(str(d).replace("\\", "/").lower()) for d in md.derm]
    missing = int(md.path.isna().sum())
    md = md[md.path.notna()].copy()
    md["label"] = md.dx.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    md["cluster_id"] = md.image_id                           # one dermoscopic image per case
    md = md.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    say(f"Derm7pt: {n_all} cases, {n_all - len(md) - missing} dropped by the mapping, {missing} without an image "
        f"file, {len(md)} used; classes without a case: {[c for c in CLASSES if c not in set(md.dx)]}")
    return md[OUT_COLS + ["source_dx"]]


def derm7pt_dir(cfg):
    """The Derm7pt folder: the configuration (--derm7pt-dir), else the environment variable DERM7PT_DIR."""
    return cfg.derm7pt_dir or os.environ.get("DERM7PT_DIR", "")


def load_external(cfg, ham_ids):
    """Returns {name: (meta, images)} for the configured external sets."""
    out = {}
    if cfg.isic2019_dir:
        m = load_isic2019(cfg.isic2019_dir, ham_ids)
        out["isic2019"] = (m, build_cache(m, os.path.join(cfg.cache_dir, "isic2019"), cfg.image_size))
        print(f"external ISIC 2019 (non-HAM): {len(m)} images; {m.dx.value_counts().to_dict()}")
    if cfg.ph2_dir:
        m = load_ph2(cfg.ph2_dir)
        out["ph2"] = (m, build_cache(m, os.path.join(cfg.cache_dir, "ph2"), cfg.image_size))
        print(f"external PH2: {len(m)} images; {m.dx.value_counts().to_dict()}")
    if derm7pt_dir(cfg):
        m = load_derm7pt(derm7pt_dir(cfg))
        out["derm7pt"] = (m, build_cache(m, os.path.join(cfg.cache_dir, "derm7pt"), cfg.image_size))
        print(f"external Derm7pt: {len(m)} images; {m.dx.value_counts().to_dict()}")
    else:
        print("external Derm7pt: not configured (pass --derm7pt-dir, or set DERM7PT_DIR, to the folder that holds "
              "release_v0)")
    if os.path.isdir(cfg.out_dir):                           # the full record of each set, for the analysis
        for name, (m, _) in out.items():
            m.drop(columns=["path", "label"]).to_csv(os.path.join(cfg.out_dir, f"external_{name}_meta.csv"), index=False)
    return out
