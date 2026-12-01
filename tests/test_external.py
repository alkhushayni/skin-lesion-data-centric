"""external.py: lesion_id and site of ISIC 2019, the Derm7pt mapping, and the record the analysis reads."""
import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import external
from config import CLASSES, Config
from external import (DERM7PT_MAP, derm7pt_mapping_table, isic2019_site, load_derm7pt, load_external,
                      load_isic2019)

ISIC_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]


def test_site_comes_from_the_lesion_prefix_and_from_the_image_name_where_there_is_no_lesion():
    ids = ["ISIC_0060001", "ISIC_0000007", "ISIC_0000009_downsampled", "ISIC_0070000", "ISIC_0012345",
           "ISIC_0030000", "ISIC_0070001", "ISIC_0000011"]
    lesions = ["BCN_0001234", "MSK4_0011169", None, None, None, None, "MSK4_0000001", "HAM_0000118"]
    s = isic2019_site(ids, lesions)
    assert list(s.site) == ["BCN", "MSK", "MSK", "BCN", "MSK", "unknown", "MSK", "HAM"]
    assert list(s.site_rule) == ["lesion_id prefix"] * 2 + ["image name"] * 3 + ["none"] + ["lesion_id prefix"] * 2
    # the lesion prefix wins where both rules apply (image 7 is named like a BCN image)
    assert s.site_by_lesion[6] == "MSK" and s.site_by_name[6] == "BCN"
    assert external.HAM_IMAGE_RANGE == (24306, 34320) and 34320 - 24306 + 1 == 10015   # the HAM10000 images


def make_isic(root, with_metadata=True):
    """8 non-HAM images of two sites, 1 SCC image, 1 HAM image."""
    os.makedirs(root / "ISIC_2019_Training_Input")
    spec = [("ISIC_0060001", "MEL", "BCN_0000001"), ("ISIC_0060002", "MEL", "BCN_0000001"),
            ("ISIC_0060003", "NV", "BCN_0000002"), ("ISIC_0060004", "BCC", None),
            ("ISIC_0000005", "NV", "MSK4_0000001"), ("ISIC_0000006", "BKL", "MSK4_0000002"),
            ("ISIC_0000007_downsampled", "MEL", None), ("ISIC_0000008_downsampled", "NV", None),
            ("ISIC_0060009", "SCC", "BCN_0000009"), ("ISIC_0024306", "NV", "HAM_0000001")]
    gt, md = [], []
    for image, col, lesion in spec:
        Image.new("RGB", (8, 8), (120, 80, 60)).save(root / "ISIC_2019_Training_Input" / f"{image}.jpg")
        gt.append(dict(image=image, **{c: float(c == col) for c in ISIC_COLS}))
        md.append(dict(image=image, age_approx=50, anatom_site_general="back", lesion_id=lesion, sex="male"))
    pd.DataFrame(gt).to_csv(root / "ISIC_2019_Training_GroundTruth.csv", index=False)
    if with_metadata:
        pd.DataFrame(md).to_csv(root / "ISIC_2019_Training_Metadata.csv", index=False)


def test_isic2019_gets_lesion_id_and_site_and_prints_coverage_and_counts(tmp_path, capsys):
    make_isic(tmp_path)
    m = load_isic2019(str(tmp_path), {"ISIC_0024306"})
    out = capsys.readouterr().out
    assert len(m) == 8 and "ISIC_0024306" not in set(m.image_id) and "ISIC_0060009" not in set(m.image_id)
    assert list(m.columns) == ["image_id", "dx", "label", "path", "cluster_id", "lesion_id", "site", "site_rule"]
    by_id = m.set_index("image_id")
    assert by_id.lesion_id["ISIC_0060001"] == "BCN_0000001" and pd.isna(by_id.lesion_id["ISIC_0060004"])
    assert by_id.cluster_id["ISIC_0060002"] == "BCN_0000001"             # the lesion is the bootstrap cluster
    assert by_id.cluster_id["ISIC_0060004"] == "ISIC_0060004"            # no lesion: the image itself
    assert m.site.value_counts().to_dict() == {"BCN": 4, "MSK": 4}
    assert by_id.site["ISIC_0000007_downsampled"] == "MSK" and by_id.site_rule["ISIC_0060004"] == "image name"
    assert "lesion_id: 5 of 8 non-HAM images (62.5 %)" in out and "4 lesions" in out and "7 bootstrap clusters" in out
    assert "rule 1 = prefix of lesion_id" in out and "rule 2" in out and "lesion_id prefix: 5" in out
    assert "the two rules agree on 100.0 % of the 5 images" in out and "images per site and class" in out
    assert "lesion_id prefixes: BCN: 3, MSK4: 2" in out
    assert (m.label == m.dx.map(CLASSES.index)).all()


def test_isic2019_without_the_metadata_file_falls_back_to_images_and_names(tmp_path, capsys):
    make_isic(tmp_path, with_metadata=False)
    m = load_isic2019(str(tmp_path), {"ISIC_0024306"})
    assert "ISIC_2019_Training_Metadata.csv not found" in capsys.readouterr().out
    assert m.lesion_id.isna().all() and (m.cluster_id == m.image_id).all()
    assert m.site.value_counts().to_dict() == {"BCN": 4, "MSK": 4} and set(m.site_rule) == {"image name"}


def test_a_non_ham_image_of_a_ham_lesion_is_reported(tmp_path, capsys):
    make_isic(tmp_path)
    md = pd.read_csv(tmp_path / "ISIC_2019_Training_Metadata.csv")
    md.loc[md.image == "ISIC_0060004", "lesion_id"] = "HAM_0000001"
    md.to_csv(tmp_path / "ISIC_2019_Training_Metadata.csv", index=False)
    m = load_isic2019(str(tmp_path), {"ISIC_0024306"})
    assert "WARNING: 1 non-HAM images carry a HAM10000 lesion_id" in capsys.readouterr().out
    assert m.set_index("image_id").site["ISIC_0060004"] == "HAM" and len(m) == 8


# ---------------------------------------------------------------- Derm7pt
KAWAHARA = ["basal cell carcinoma", "blue nevus", "clark nevus", "combined nevus", "congenital nevus", "dermal nevus",
            "recurrent nevus", "reed or spitz nevus", "melanoma", "melanoma (in situ)", "melanoma (less than 0.76 mm)",
            "melanoma (0.76 to 1.5 mm)", "melanoma (more than 1.5 mm)", "melanoma metastasis", "dermatofibroma",
            "lentigo", "melanosis", "miscellaneous", "vascular lesion", "seborrheic keratosis"]


def test_derm7pt_mapping_decides_every_diagnosis_and_keeps_only_the_unambiguous_ones():
    assert sorted(DERM7PT_MAP) == sorted(KAWAHARA)                       # the 20 diagnoses of the release
    assert {v[0] for v in DERM7PT_MAP.values() if v[0]} == {"bcc", "nv", "mel", "df", "vasc", "bkl"}   # no akiec
    assert {k for k, v in DERM7PT_MAP.items() if v[0] is None} == {"melanoma metastasis", "lentigo", "melanosis",
                                                                    "miscellaneous"}
    assert all(v[1].startswith("dropped") for v in DERM7PT_MAP.values() if v[0] is None)
    assert {k for k, v in DERM7PT_MAP.items() if v[0] == "nv"} == {k for k in KAWAHARA if k.endswith("nevus")}
    assert {k for k, v in DERM7PT_MAP.items() if v[0] == "mel"} == {k for k in KAWAHARA if k.startswith("melanoma")} \
        - {"melanoma metastasis"}
    t = derm7pt_mapping_table(["Clark nevus ", "clark nevus", "lentigo", "pyogenic granuloma"])
    cases = t.set_index("derm7pt_diagnosis").cases
    assert cases["clark nevus"] == 2 and cases["lentigo"] == 1 and cases["melanoma"] == 0
    assert t.set_index("derm7pt_diagnosis").ham10000_class["pyogenic granuloma"] == "dropped"   # unknown: never guessed


def make_derm7pt(root):
    os.makedirs(root / "release_v0" / "meta")
    rows = []
    for i, dx in enumerate(KAWAHARA + ["melanoma", "clark nevus"], 1):
        folder = root / "release_v0" / "images" / f"A{i % 2}l"
        os.makedirs(folder, exist_ok=True)
        Image.new("RGB", (8, 8), (90, 60, 50)).save(folder / f"Derm{i:02d}.jpg")
        Image.new("RGB", (8, 8)).save(folder / f"Clin{i:02d}.jpg")
        rows.append(dict(case_num=i, diagnosis=dx, seven_point_score=1, clinic=f"A{i % 2}l/Clin{i:02d}.jpg",
                         derm=f"A{i % 2}l/derm{i:02d}.JPG" if i == 3 else f"A{i % 2}l/Derm{i:02d}.jpg"))
    rows.append(dict(case_num=99, diagnosis="melanoma", seven_point_score=5, clinic="x.jpg", derm="A0l/absent.jpg"))
    pd.DataFrame(rows).to_csv(root / "release_v0" / "meta" / "meta.csv", index=False)


def test_derm7pt_loader_maps_drops_and_prints_the_table(tmp_path, capsys):
    make_derm7pt(tmp_path)
    m = load_derm7pt(str(tmp_path))
    out = capsys.readouterr().out
    assert len(m) == 18                                                  # 22 cases with a file, 4 dropped diagnoses
    assert m.dx.value_counts().to_dict() == {"nv": 8, "mel": 6, "bcc": 1, "df": 1, "vasc": 1, "bkl": 1}
    assert (m.cluster_id == m.image_id).all() and m.image_id.iloc[0] == "derm7pt_0001"
    assert all(os.path.basename(p).lower().startswith("derm") for p in m.path)   # the dermoscopic image, not the clinical one
    assert "derm7pt_0003" in set(m.image_id)                             # found although the case of the name differs
    assert "Derm7pt diagnosis -> HAM10000 class" in out and "melanoma metastasis" in out and "dropped" in out
    assert "23 cases, 4 dropped by the mapping, 1 without an image file, 18 used" in out
    assert "classes without a case: ['akiec']" in out
    with pytest.raises(FileNotFoundError, match="meta/meta.csv"):
        load_derm7pt(str(tmp_path / "release_v0" / "images"))


def test_load_external_adds_derm7pt_from_the_environment_and_writes_the_full_record(tmp_path, monkeypatch, capsys):
    make_isic(tmp_path / "isic")
    make_derm7pt(tmp_path / "d7")
    cfg = Config()
    cfg.isic2019_dir, cfg.ph2_dir, cfg.image_size = str(tmp_path / "isic"), "", 16
    cfg.cache_dir, cfg.out_dir = str(tmp_path / "cache"), str(tmp_path / "out")
    monkeypatch.delenv("DERM7PT_DIR", raising=False)
    ext = load_external(cfg, {"ISIC_0024306"})                           # no output folder yet: nothing is written
    assert set(ext) == {"isic2019"} and not os.path.exists(cfg.out_dir)
    assert "Derm7pt: not configured" in capsys.readouterr().out
    os.makedirs(cfg.out_dir)
    monkeypatch.setenv("DERM7PT_DIR", str(tmp_path / "d7"))
    ext = load_external(cfg, {"ISIC_0024306"})
    assert set(ext) == {"isic2019", "derm7pt"} and ext["derm7pt"][1].shape == (18, 16, 16, 3)
    rec = pd.read_csv(os.path.join(cfg.out_dir, "external_isic2019_meta.csv"))
    assert list(rec.image_id) == list(ext["isic2019"][0].image_id)       # the order of the saved probabilities
    assert {"lesion_id", "site", "site_rule", "cluster_id", "dx"} <= set(rec.columns) and "path" not in rec.columns
    assert rec.lesion_id.notna().sum() == 5 and set(rec.site) == {"BCN", "MSK"}
    d7 = pd.read_csv(os.path.join(cfg.out_dir, "external_derm7pt_meta.csv"))
    assert "source_dx" in d7.columns and len(d7) == 18
    for col in ("image_id", "dx", "label", "path", "cluster_id"):        # what run_experiments.py and strategies.py use
        assert col in ext["derm7pt"][0].columns and col in ext["isic2019"][0].columns
    assert np.asarray(ext["derm7pt"][0].label).dtype.kind == "i"


def test_derm7pt_folder_comes_from_the_configuration_and_else_from_the_environment(tmp_path, monkeypatch):
    make_derm7pt(tmp_path / "d7")
    cfg = Config()
    assert cfg.derm7pt_dir == ""                                         # default: the environment variable decides
    cfg.isic2019_dir, cfg.ph2_dir, cfg.image_size = "", "", 16
    cfg.cache_dir, cfg.out_dir = str(tmp_path / "cache"), str(tmp_path / "out")
    monkeypatch.delenv("DERM7PT_DIR", raising=False)
    assert external.derm7pt_dir(cfg) == "" and load_external(cfg, set()) == {}
    cfg.derm7pt_dir = str(tmp_path / "d7")                               # what --derm7pt-dir sets
    ext = load_external(cfg, set())
    assert set(ext) == {"derm7pt"} and len(ext["derm7pt"][0]) == 18
    monkeypatch.setenv("DERM7PT_DIR", str(tmp_path / "elsewhere"))       # the configuration wins
    assert external.derm7pt_dir(cfg) == cfg.derm7pt_dir and set(load_external(cfg, set())) == {"derm7pt"}
    cfg.derm7pt_dir = ""
    assert external.derm7pt_dir(cfg) == str(tmp_path / "elsewhere")


def test_runner_option_derm7pt_dir_falls_back_to_the_environment_variable(monkeypatch):
    import sys
    import run_experiments
    base = ["run_experiments.py", "--device", "cpu"]
    monkeypatch.setenv("DERM7PT_DIR", "env/Derm7pt")
    monkeypatch.setattr(sys, "argv", base + ["--derm7pt-dir", "cli/Derm7pt"])
    assert run_experiments.parse()[0].derm7pt_dir == "cli/Derm7pt"       # the option wins
    monkeypatch.setattr(sys, "argv", base)
    assert run_experiments.parse()[0].derm7pt_dir == "env/Derm7pt"       # no option: the environment variable, as before
    monkeypatch.delenv("DERM7PT_DIR")
    assert run_experiments.parse()[0].derm7pt_dir == ""                  # neither: Derm7pt is not evaluated
    monkeypatch.setattr(sys, "argv", base + ["--set", "derm7pt_dir=set/Derm7pt"])
    assert run_experiments.parse()[0].derm7pt_dir == "set/Derm7pt"
