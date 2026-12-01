"""supplement.py: every table comes from a results file; Table S6 from all process records."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from docx import Document

from config import CLASSES, Config
from runinfo import process_config_table, read_process_configs
from supplement import write_supplement


def record(res, name, cfg, **extra):
    rec = dict(git_commit="a" * 40, git_dirty=False, code_sha256="c" * 64, models=list(cfg.models),
               budget_models=list(cfg.budget_models), strategies=list(cfg.strategies), folds=list(cfg.folds),
               hostname="host", pid=1, started_utc=name[-21:-5], argv=["run_experiments.py"], config=cfg.to_dict())
    rec.update(extra)
    json.dump(rec, open(os.path.join(res, name), "w"))


@pytest.fixture
def results(tmp_path):
    res = str(tmp_path)
    out = os.path.join(res, "analysis")
    os.makedirs(out)
    a, b, c = Config(), Config(), Config()
    a.models, a.folds = ["efficientnet_b0"], [0, 1]
    b.models, b.folds, b.max_epochs = ["panderm"], [2, 3, 4], 30          # a protocol setting that differs
    c.models, c.folds, c.strategies = ["dinov2_vitb14"], [0], ["baseline"]
    record(res, "config_gpu0_101_20270105T080000Z.json", a, pid=101, hparams={"efficientnet_b0": {"lr": 3e-5}})
    record(res, "config_gpu1_202_20270105T080001Z.json", b, pid=202, hparams={"panderm": {"lr": 1e-5}},
           git_commit="b" * 40, git_dirty=True)
    record(res, "config_gpu0_303_20270106T090000Z.json", c, pid=303, gpu="Tesla T4")
    rng = np.random.default_rng(0)
    rows = [dict(fold=k, model=m, strategy=s, accuracy=rng.random(), balanced_accuracy=rng.random(), macro_f1=rng.random(),
                 mcc=rng.random(), auc=rng.random(), mel_auc=rng.random(), mel_sens_at_spec80=rng.random(),
                 ece=rng.random(), train_minutes=1.0)
            for k in range(2) for m in ("efficientnet_b0", "panderm") for s in ("baseline", "cwl")]
    pd.DataFrame(rows).to_csv(os.path.join(out, "per_run_metrics.csv"), index=False)
    return res, out


def text_of(path):
    doc = Document(path)
    cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
    return [p.text for p in doc.paragraphs], cells, doc


def test_table_s6_has_one_block_for_every_process_record(results):
    res, out = results
    paragraphs, cells, doc = text_of(write_supplement(out, res))
    recs = read_process_configs(res)
    assert len(recs) == 3
    heads = [p for p in paragraphs if p.startswith("Process ")]
    assert heads == [f"Process {i} of 3: {r['_file']}" for i, r in enumerate(recs, 1)]
    assert any("3 processes wrote a configuration record" in p and "max_epochs: 30, 40" in p for p in paragraphs)
    # each block is a table of its own that holds every setting of that process, not of the first one
    n_settings = len(Config().to_dict())
    blocks = [t for t in doc.tables if t.rows[0].cells[0].text == "Setting"]
    assert len(blocks) == 3
    for r, t in zip(recs, blocks):
        rows = {row.cells[0].text: row.cells[1].text for row in t.rows[1:]}
        assert sum(k.startswith("config.") for k in rows) == n_settings
        assert rows["config.max_epochs"] == str(r["config"]["max_epochs"]) and rows["pid"] == str(r["pid"])
        assert rows["models"] == ", ".join(r["models"]) and rows["folds"] == ", ".join(map(str, r["folds"]))
        assert rows["git_commit"].startswith(r["git_commit"])
    by_pid = {t.rows[[row.cells[0].text for row in t.rows].index("pid")].cells[1].text: t for t in blocks}
    val = lambda pid, key: next(row.cells[1].text for row in by_pid[pid].rows if row.cells[0].text == key)
    assert val("101", "config.max_epochs") == "40" and val("202", "config.max_epochs") == "30"
    assert val("202", "git_commit") == "b" * 40 + " (modified)" and val("303", "gpu") == "Tesla T4"
    assert json.loads(val("202", "hparams")) == {"panderm": {"lr": 1e-5}} and val("303", "strategies") == "baseline"


def test_process_config_table_lists_every_record_in_full():
    cfg = Config()
    recs = [dict(_file=f"config_{i}.json", git_commit="x", models=["cnn"], config=dict(cfg.to_dict(), seed=i))
            for i in range(4)]
    t = pd.DataFrame(process_config_table(recs))
    assert list(t.columns) == ["record", "setting", "value"] and t.record.nunique() == 4
    assert (t.groupby("record").size() == t.groupby("record").size().iloc[0]).all()
    assert list(t[t.setting == "config.seed"].value) == ["0", "1", "2", "3"]


def test_tables_are_read_from_the_analysis_files_and_absent_sources_are_named(results, capsys):
    res, out = results
    write_supplement(out, res)
    assert "no source for" in capsys.readouterr().out                    # only S1 and S6 have a source so far
    cmp_row = dict(family="E1-BCN-em", pre_registered=False, dataset="isic2019", site="BCN", adjustment="em",
                   metric="macro_f1", model="panderm", strategy="cwl", reference="baseline", n=321, n_clusters=300,
                   bootstrap_unit="lesion+image", lesion_id_coverage=0.9, delta=0.0421, lo=0.01, hi=0.07, p_boot=0.001,
                   p_boot_holm=0.032, family_size=32, floor=0.02, meaningful=True, d_acc=0.01, acc_lo=0.0, acc_hi=0.02,
                   n01=3, n10=9, p_mcnemar=0.1, p_mcnemar_holm=1.0)
    pd.DataFrame([cmp_row, dict(cmp_row, family="E2", dataset="ph2", site="all", adjustment="raw", metric="mel_auc",
                                bootstrap_unit="image", floor=np.nan, meaningful=False)]
                 ).to_csv(os.path.join(out, "comparisons_external.csv"), index=False)
    pd.DataFrame([dict(cmp_row, family="F1", dataset="ham10000", site="all", adjustment="raw", bootstrap_unit="lesion")]
                 ).to_csv(os.path.join(out, "comparisons_internal.csv"), index=False)
    pd.DataFrame([dict(dataset="derm7pt", site="all", model="panderm", strategy="cwl", n=800, classes="bcc bkl df mel nv vasc",
                       macro_f1_raw=0.411, macro_f1_em=0.455, macro_f1_oracle=0.472, em_iterations=30, em_converged=True)]
                 ).to_csv(os.path.join(out, "external_prior_shift.csv"), index=False)
    pd.DataFrame([dict(dataset="isic2019", site="MSK", images=2903, clusters=2500, images_with_lesion_id=800,
                       **{c: 10 for c in CLASSES})]).to_csv(os.path.join(out, "external_sets.csv"), index=False)
    pd.DataFrame([dict(model="panderm", scope="isic2019/BCN/em", metric="macro_f1", seed1=0.51, seed2=0.52, seed3=0.50,
                       floor=0.02)]).to_csv(os.path.join(out, "seed_noise.csv"), index=False)
    pd.DataFrame([dict(dataset="derm7pt", site="all", model="panderm", strategy="cwl", **{"class": c}, source_prior=0.125,
                       em_prior=0.0625 + 0.001 * j, true_prior=0.0 if c == "akiec" else 0.1666)
                  for j, c in enumerate(CLASSES)]).to_csv(os.path.join(out, "external_priors.csv"), index=False)
    paragraphs, cells, doc = text_of(write_supplement(out, res))
    for n in (1, 3, 6, 7, 8, 9, 10, 12):
        assert any(p.startswith(f"Table S{n}.") for p in paragraphs), n
    s8 = next(t for t in doc.tables if t.rows[0].cells[-1].text == "EM stopping rule met")
    assert [c.text for c in s8.rows[1].cells][-2:] == ["30", "yes"]    # iterations and whether EM met its rule
    s12 = next(t for t in doc.tables if [c.text for c in t.rows[0].cells][:5][-1] == "Prior")
    assert [row.cells[4].text for row in s12.rows[1:]] == ["true", "source", "EM estimate"]
    assert [c.text for c in s12.rows[1].cells][5:7] == ["0.000", "0.167"] and s12.rows[3].cells[6].text == "0.064"
    assert not any(p.startswith("Table S2.") or p.startswith("Table S5.") for p in paragraphs)
    for value in ("E1-BCN-em", "+0.042 [+0.010, +0.070]", "EM-adapted", "lesion, else image", "melanoma AUC",
                  "0.411", "0.455", "0.472", "2903", "isic2019/BCN/em", "Derm7pt"):
        assert value in cells, value
    header = next(t for t in text_of(os.path.join(out, "Supplementary_Material.docx"))[2].tables
                  if t.rows[0].cells[0].text == "Family" and t.rows[0].cells[1].text == "Set")
    assert [c.text for c in header.rows[0].cells][-5:] == ["Bootstrap unit", "Seed-noise floor", "Meaningful",
                                                          "p (McNemar, Holm)", "Label budget"]
    assert [row.cells[-3].text for row in header.rows[1:]] == ["yes", "no"]
    # full-label comparisons (and a comparison file written before the budgets existed) have no budget
    assert [row.cells[-1].text for row in header.rows[1:]] == ["–", "–"]
