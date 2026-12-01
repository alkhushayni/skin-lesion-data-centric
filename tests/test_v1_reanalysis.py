"""v1_reanalysis.py: the adapter between the v1 result files and stats.py, on a small synthetic v1 results tree."""
import json
import os
import pickle
import zlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

import stats
import v1_reanalysis as v1
from config import CLASSES

C = len(CLASSES)
MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")
RUNS = {"cnn": ["baseline", "cwl"], "resnet50": ["baseline", "cwl", "sup50", "selftrain", "st_cwl", "focal"]}
INCOMPLETE = ("resnet50", "focal")           # has no fold 4
FAMILIES = [("ext_full", "cnn", "cwl", "baseline"), ("ext_full", "resnet50", "cwl", "baseline"),
            ("ext_budget", "resnet50", "selftrain", "sup50"), ("ext_budget", "resnet50", "st_cwl", "sup50"),
            ("ext_budget", "resnet50", "st_cwl", "selftrain")]


def _probs(rng, y, strength):
    p = rng.dirichlet(np.ones(C), size=len(y)) + strength * np.eye(C)[y]
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def _macro_f1(y, probs):
    return f1_score(y, probs.argmax(1), average="macro", labels=list(range(C)), zero_division=0)


@pytest.fixture
def tree(tmp_path):
    """A v1 results tree written as run_experiments.py of v1 wrote it, and the public CSVs it came from."""
    rng = np.random.default_rng(0)
    # HAM10000: 70 lesions x 2 images, fold = lesion number mod 5
    ham = pd.DataFrame([dict(lesion_id=f"HAM_{l:07d}", image_id=f"ISIC_{24306 + 2 * l + j:07d}", dx=CLASSES[l % C])
                        for l in range(70) for j in range(2)])
    ham_csv = tmp_path / "HAM10000_metadata.csv"
    ham.sample(frac=1, random_state=1).to_csv(ham_csv, index=False)            # the public file is not sorted
    meta = ham.sort_values("image_id").reset_index(drop=True)
    meta["fold"] = meta.lesion_id.str[-7:].astype(int) % 5
    res = tmp_path / "results" / "main"
    (res / "splits").mkdir(parents=True)
    meta[["image_id", "lesion_id", "dx", "fold"]].to_csv(res / "folds.csv", index=False)

    # ISIC 2019: BCN images with lesions (two images each), MSK images (some without lesion_id), and the rows
    # v1 dropped: two HAM10000 images (one as *_downsampled), SCC and UNK
    rows, lesions = [], {}
    for i in range(48):
        img = f"ISIC_{50000 + i:07d}"
        rows.append((img, ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC"][i % 7]))
        lesions[img] = f"BCN_{i // 2:07d}"
    for i in range(18):
        img = f"ISIC_{100 + i:07d}" + ("_downsampled" if i % 2 else "")
        rows.append((img, ["MEL", "NV", "BKL"][i % 3]))
        lesions[img] = f"MSK4_{i // 2:07d}" if i < 6 else np.nan
    rows += [(meta.image_id[0], "NV"), (meta.image_id[1] + "_downsampled", "NV"), ("ISIC_0060000", "SCC"), ("ISIC_0060001", "UNK")]
    lesions.update({r[0]: np.nan for r in rows[-4:]})
    cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
    gt = pd.DataFrame([dict(image=img, **{c: float(c == dx) for c in cols}) for img, dx in rows]).sample(frac=1, random_state=2)
    gt_csv, md_csv = tmp_path / "ISIC_2019_Training_GroundTruth.csv", tmp_path / "ISIC_2019_Training_Metadata.csv"
    gt.to_csv(gt_csv, index=False)
    pd.DataFrame(dict(image=list(lesions), lesion_id=list(lesions.values()))).to_csv(md_csv, index=False)
    ext = pd.DataFrame([dict(image_id=img, dx=v1.ISIC_MAP[dx]) for img, dx in rows[:66]]).sort_values("image_id").reset_index(drop=True)
    ext.to_csv(res / "external_isic2019.csv", index=False)
    ph2 = pd.DataFrame(dict(image_id=[f"IMD{i:03d}" for i in range(20)], dx=["mel" if i % 4 == 0 else "nv" for i in range(20)]))
    ph2.to_csv(res / "external_ph2.csv", index=False)
    ey, py = ext.dx.map(v1.LABEL).values, ph2.dx.map(v1.LABEL).values

    saved = {}
    for m, conditions in RUNS.items():
        for si, s in enumerate(conditions):
            for k in range(5):
                if (m, s) == INCOMPLETE and k == 4:
                    continue
                test = np.where(meta.fold.values == k)[0]
                json.dump(dict(test=list(meta.image_id.iloc[test])), open(res / "splits" / f"fold{k}.json", "w"))
                y = meta.dx.map(v1.LABEL).values[test]
                arrays = dict(probs=_probs(rng, y, 1 + si), y=y, image_id=meta.image_id.values[test],
                              lesion_id=meta.lesion_id.values[test], ext_isic2019=_probs(rng, ey, 0.5 + si),
                              ext_ph2=_probs(rng, py, 1.0))
                d = res / f"fold{k}" / m
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{s}.npz", **arrays)                      # ids are object arrays, as in v1
                info = dict(fold=k, model=m, strategy=s, external_metrics=dict(
                    isic2019=dict(macro_f1=_macro_f1(ey, arrays["ext_isic2019"])),
                    ph2=dict(mel_auc=roc_auc_score(py == MEL, arrays["ext_ph2"][:, MEL]))))
                json.dump(info, open(d / f"{s}.json", "w"))
                saved[(k, m, s)] = arrays
    return dict(res=str(res), ham=str(ham_csv), gt=str(gt_csv), md=str(md_csv), saved=saved, meta=meta, ext=ext, ey=ey)


def test_load_npz_reads_the_v1_arrays_and_refuses_other_pickles(tree, tmp_path):
    z = v1.load_npz(os.path.join(tree["res"], "fold0", "cnn", "baseline.npz"))
    want = tree["saved"][(0, "cnn", "baseline")]
    assert set(z) == set(want)
    assert z["image_id"].dtype == object and list(z["image_id"]) == list(want["image_id"])
    assert list(z["lesion_id"]) == list(want["lesion_id"])
    for k in ("probs", "y", "ext_isic2019", "ext_ph2"):
        assert z[k].dtype == want[k].dtype and np.array_equal(z[k], want[k])

    class Evil:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "made_by_pickle"),)
    bad = np.empty(1, dtype=object)
    bad[0] = Evil()
    np.savez_compressed(tmp_path / "bad.npz", image_id=bad)
    with pytest.raises(pickle.UnpicklingError):
        v1.load_npz(tmp_path / "bad.npz")
    assert not (tmp_path / "made_by_pickle").exists()


def test_runs_and_inventory(tree):
    runs = v1.load_runs(tree["res"])
    assert set(runs) == set(tree["saved"]) and len(runs) == 39
    r = runs[(3, "resnet50", "st_cwl")]
    assert r["image_id"].dtype.kind == "U" and r["y"].dtype.kind == "i" and set(r["ext"]) == {"isic2019", "ph2"}
    inv = v1.inventory(runs)
    assert len(inv) == 39 and (inv.ext_isic2019_rows == 66).all() and (inv.ext_ph2_rows == 20).all()
    assert inv.probs_sum_to_one.all() and not inv.external_ids_in_npz.any()
    assert set(inv[inv.regime == "budget"].condition) == {"sup50", "selftrain", "st_cwl"}
    assert v1.models_of(runs) == (["cnn", "resnet50"], ["resnet50"])


def test_isic2019_rows_follow_the_v1_rule(tree):
    rows = v1.isic2019_rows(tree["gt"], tree["meta"].image_id)
    assert list(rows.image_id) == list(tree["ext"].image_id) and list(rows.dx) == list(tree["ext"].dx)
    assert len(rows) == 66                                    # 70 rows - 2 HAM10000 images - SCC - UNK
    assert not rows.image_id.isin(["ISIC_0060000", "ISIC_0060001", tree["meta"].image_id[0]]).any()


def test_isic2019_truth_clusters_and_sites(tree):
    t = v1.isic2019_truth(os.path.join(tree["res"], "external_isic2019.csv"), tree["md"])
    assert list(t["y"]) == list(tree["ey"])
    assert t["has_lesion"].sum() == 54 and (~t["has_lesion"]).sum() == 12
    assert (t["lesion_id"][~t["has_lesion"]] == t["image_id"][~t["has_lesion"]]).all()   # no lesion: the image itself
    assert len(set(t["lesion_id"])) == 24 + 3 + 12
    assert (t["site"] == "BCN").sum() == 48 and (t["site"] == "MSK").sum() == 18
    img = v1.image_level(t)
    assert (img["lesion_id"] == t["image_id"]).all() and not img["has_lesion"].any()
    none = v1.isic2019_truth(os.path.join(tree["res"], "external_isic2019.csv"))          # no metadata: by image
    assert not none["has_lesion"].any() and len(set(none["lesion_id"])) == 66


def test_row_checks_pass_and_catch_a_wrong_row_order(tree):
    runs = v1.load_runs(tree["res"])
    csv = os.path.join(tree["res"], "external_isic2019.csv")
    truths = dict(isic2019=v1.isic2019_truth(csv, tree["md"]), ph2=v1.ph2_truth(os.path.join(tree["res"], "external_ph2.csv")))
    checks = v1.check_rows(runs, tree["res"], truths, tree["ham"], tree["gt"])
    assert checks.ok.all(), checks[~checks.ok]
    cover = checks[checks.check.str.contains("cover every")].iloc[0]                      # one condition lacks a fold
    assert cover.detail.startswith("7 of 7 model x condition with every fold (1 without)")
    # two rows of different classes swapped: the stored metrics and the rebuilt rows no longer agree
    e = pd.read_csv(csv)
    e.iloc[[0, 1]] = e.iloc[[1, 0]].values
    assert e.dx[0] != e.dx[1]
    e.to_csv(csv, index=False)
    truths["isic2019"] = v1.isic2019_truth(csv, tree["md"])
    bad = v1.check_rows(runs, tree["res"], truths, tree["ham"], tree["gt"])
    failed = set(bad[~bad.ok].check)
    assert any("value stored in its .json" in c and c.startswith("isic2019") for c in failed)
    assert any("rows rebuilt from" in c for c in failed) and any("sorted by image_id" in c for c in failed)


def test_ensemble_pooling_and_families(tree):
    runs = v1.load_runs(tree["res"])
    t = v1.isic2019_truth(os.path.join(tree["res"], "external_isic2019.csv"), tree["md"])
    e = v1.ensemble(runs, "cnn", "cwl", "isic2019", t, 5)
    want = np.mean([tree["saved"][(k, "cnn", "cwl")]["ext_isic2019"] for k in range(5)], 0)
    assert np.array_equal(e["probs"], want) and e["lesion_id"] is t["lesion_id"]
    assert v1.ensemble(runs, *INCOMPLETE, "isic2019", t, 5) is None                       # a fold is missing
    p = v1.pooled(runs, "cnn", "baseline")
    assert len(p["y"]) == len(tree["meta"]) and sorted(p["image_id"]) == sorted(tree["meta"].image_id)
    assert np.allclose(v1.source_prior(runs, "cnn", "baseline"), p["probs"].astype(float).mean(0))
    assert v1.family_comparisons(runs) == FAMILIES
    assert v1.v1_seed("ext", "cnn", "cwl", "baseline") == zlib.crc32(b"ext|cnn|cwl|baseline")


def test_point_counts_by_hand():
    y = np.array([0, 0, 1, 1, 2])
    eye = np.eye(C)
    a = dict(y=y, probs=eye[[0, 1, 1, 0, 2]])       # right, wrong, right, wrong, right
    b = dict(y=y, probs=eye[[0, 0, 0, 1, 2]])       # right, right, wrong, right, right
    got = v1.point(a, b)
    assert (got["n01"], got["n10"]) == (2, 1)       # only b right: rows 1 and 3; only a right: row 2
    assert got["delta"] == pytest.approx(_macro_f1(y, a["probs"]) - _macro_f1(y, b["probs"]))


def test_decide_v1_is_holm_within_each_family_of_each_analysis():
    df = pd.DataFrame(dict(dataset="isic2019", site=["all"] * 4 + ["BCN"] * 2, adjustment="raw", bootstrap="lesion",
                           family=["ext_full", "ext_full", "ext_full", "ext_budget", "ext_full", "ext_full"],
                           delta=[0.1, -0.1, 0.1, 0.1, 0.1, 0.1], lo=[0.01, -0.2, -0.01, 0.01, 0.01, 0.01],
                           hi=[0.2, -0.01, 0.2, 0.2, 0.2, 0.2], p_boot=[0.001, 0.01, 0.02, 0.04, 0.03, 0.03],
                           p_mcnemar=[0.5, 0.001, 0.5, 0.5, 0.5, 0.5]))
    out = v1.decide_v1(df)
    assert np.allclose(out.p_boot_holm[:3], stats.holm([0.001, 0.01, 0.02])) and out.p_boot_holm[3] == 0.04
    assert np.allclose(out.p_boot_holm[4:], [0.06, 0.06]) and list(out.family_size) == [3, 3, 3, 1, 2, 2]
    # row 2: Holm p < 0.05 but the interval holds 0; rows 4 and 5: Holm p above 0.05
    assert list(out.direction) == ["gain", "loss", "ns", "gain", "ns", "ns"]
    assert list(out.mcnemar_significant) == [False, True, False, False, False, False]


def _args(tree, out):
    return ["--results", tree["res"], "--isic-gt", tree["gt"], "--isic-meta", tree["md"], "--ham-meta", tree["ham"],
            "--out", str(out), "--bootstrap", "40"]


def test_gate_stops_the_analysis_when_the_published_values_are_not_reproduced(tree, tmp_path, monkeypatch):
    out = tmp_path / "out"
    assert v1.main(_args(tree, out)) == 2                      # the real published values: not these files
    g = pd.read_csv(out / "gate.csv")
    assert not g.match.any() and len(g) == 3 * len(v1.GATE_EXTERNAL) + len(v1.GATE_TABLE3)
    assert sorted(os.listdir(out)) == ["gate.csv", "inventory.csv", "row_reconstruction_checks.csv"]

    # the gate set to the values of these files, computed here without the adapter
    ey, s = tree["ey"], tree["saved"]
    ens = lambda cond: np.mean([s[(k, "cnn", cond)]["ext_isic2019"] for k in range(5)], 0)
    a, b = ens("cwl").argmax(1) == ey, ens("baseline").argmax(1) == ey
    delta = _macro_f1(ey, ens("cwl")) - _macro_f1(ey, ens("baseline"))
    table3 = np.mean([_macro_f1(s[(k, "cnn", "baseline")]["y"], s[(k, "cnn", "baseline")]["probs"]) for k in range(5)])
    monkeypatch.setattr(v1, "GATE_EXTERNAL", [("ext_full", "cnn", "cwl", "baseline", round(delta, 7), int((~a & b).sum()), int((a & ~b).sum()))])
    monkeypatch.setattr(v1, "GATE_TABLE3", {"cnn": round(table3, 3)})
    assert v1.main(_args(tree, out)) == 0
    assert pd.read_csv(out / "gate.csv").match.all()

    cmp = pd.read_csv(out / "isic2019_comparisons.csv")
    analyses = cmp.groupby(["site", "adjustment", "bootstrap"]).size().to_dict()
    assert analyses == {("all", "raw", "image"): 5, ("all", "raw", "lesion"): 5, ("all", "em", "lesion"): 5,
                        ("all", "oracle", "lesion"): 5, ("BCN", "raw", "lesion"): 5, ("BCN", "em", "lesion"): 5,
                        ("MSK", "raw", "lesion"): 5, ("MSK", "em", "lesion"): 5}
    raw = cmp[(cmp.site == "all") & (cmp.adjustment == "raw")]
    img, les = raw[raw.bootstrap == "image"].reset_index(drop=True), raw[raw.bootstrap == "lesion"].reset_index(drop=True)
    assert (img.n_clusters == 66).all() and (les.n_clusters == 39).all() and (img.n == 66).all()
    assert set(img.bootstrap_unit) == {"image"} and set(les.bootstrap_unit) == {"lesion+image"}
    for col in ("delta", "n01", "n10", "p_mcnemar"):           # the clusters change the bootstrap only
        assert np.allclose(img[col], les[col])
    first = les[(les.model == "cnn") & (les.strategy == "cwl")].iloc[0]
    assert first.delta == pytest.approx(delta) and (first.n01, first.n10) == ((~a & b).sum(), (a & ~b).sum())
    for (_, fam), g2 in cmp.groupby([cmp.site + cmp.adjustment + cmp.bootstrap, "family"]):
        assert np.allclose(g2.p_boot_holm, stats.holm(g2.p_boot)) and (g2.family_size == len(g2)).all()
    assert (cmp.significant == ((cmp.p_boot_holm < 0.05) & ((cmp.lo > 0) | (cmp.hi < 0)))).all()

    shift = pd.read_csv(out / "isic2019_prior_shift.csv")
    assert set(shift.site) == {"all", "BCN", "MSK"} and shift.em_converged.all()
    assert set(shift[shift.site == "MSK"].classes) == {"bkl mel nv"}
    sites = pd.read_csv(out / "isic2019_sites.csv").set_index("site")
    assert sites.loc["all", "images_without_lesion_id"] == 12 and sites.loc["all", "bootstrap_clusters"] == 39
    assert sites.loc["BCN", "images"] == 48 and sites.loc["MSK", "images"] == 18 and sites.loc["unknown", "images"] == 0
    serial = cmp.copy()                                         # the same numbers with two processes
    assert v1.main(_args(tree, out) + ["--jobs", "2"]) == 0
    pd.testing.assert_frame_equal(pd.read_csv(out / "isic2019_comparisons.csv"), serial)
    ph2 = pd.read_csv(out / "ph2_comparisons.csv")
    assert len(ph2) == 5 and set(ph2.metric) == {"mel_auc"} and set(ph2.bootstrap_unit) == {"image"}
    summary = pd.read_csv(out / "isic2019_summary.csv")
    assert (summary[summary.family == "both"].comparisons == 5).all()
    wide = pd.read_csv(out / "isic2019_by_comparison.csv")
    assert len(wide) == 5 and {"image_raw_direction", "lesion_em_direction", "msk_em_delta"} <= set(wide.columns)


def test_check_internal_compares_with_the_v1_comparison_table(tree, tmp_path):
    runs = v1.load_runs(tree["res"])
    a, b = v1.pooled(runs, "cnn", "cwl"), v1.pooled(runs, "cnn", "baseline")
    ca, cb = a["probs"].argmax(1) == a["y"], b["probs"].argmax(1) == b["y"]
    row = dict(family="full", model="cnn", strategy="cwl", reference="baseline", n=len(a["y"]),
               d_macro_f1=_macro_f1(a["y"], a["probs"]) - _macro_f1(b["y"], b["probs"]),
               n01=int((~ca & cb).sum()), n10=int((ca & ~cb).sum()))
    wrong = dict(row, model="resnet50", n01=row["n01"] + 1)
    pd.DataFrame([row, wrong]).to_csv(tmp_path / "comparisons.csv", index=False)
    got = v1.check_internal(runs, tmp_path / "comparisons.csv")
    assert list(got.match) == [True, False] and got.recomputed_n01[0] == row["n01"]
