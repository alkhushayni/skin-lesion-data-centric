"""scripts/package_results.py: what goes into results_release/ and what never does (weights, images)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import package_results as pr          # noqa: E402
import pipeline                       # noqa: E402

WEIGHTS = ("_baseline_state.pt", "model.pth", "pytorch_lora_weights.safetensors", "last.ckpt", "checkpoint.PT")
IMAGES = ("ISIC_0024306.jpg", "IMD002.bmp", "sample.png", "scan.jpeg", "images_224.npy", "baseline.npz", "x.tiff")


def put(path, text="{}"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def make_results(res):
    """A results folder as the stages leave it, with weights and images in every folder a run or a careless
    copy could put them."""
    main = os.path.join(res, "main")
    sha = pipeline.code_digest(pipeline.REPO)
    for out in (main, os.path.join(res, "seed_noise", "seed1"), os.path.join(res, "sens", "st_threshold=0.80")):
        put(os.path.join(out, "config_host_1_20261201T000000Z.json"), json.dumps(dict(code_sha256=sha)))
        put(os.path.join(out, "folds.csv"), "image_id\n")
        put(os.path.join(out, "external_isic2019_meta.csv"), "image_id\n")
        for model in ("efficientnet_b0", "panderm"):
            for run in ("baseline", "sup_b10"):
                put(os.path.join(out, "fold0", model, run + ".json"),
                    json.dumps(dict(config_file="config_host_1_20261201T000000Z.json")))
    for k in range(5):
        put(os.path.join(main, "splits", f"fold{k}.json"))
        put(os.path.join(main, f"diffusion_sd_report_fold{k}.json"))
    for f in ("comparisons_internal.csv", "comparisons_external.csv", "per_run_metrics.csv", "values.json",
              "fig_per_class_f1.png", "fig_roc.png", "Supplementary_Material.docx"):
        put(os.path.join(main, "analysis", f), "x")
    for f in ("lr_selection.json", "stage_plan.json", "gpu_memory.json", "code_fingerprints.json"):
        put(os.path.join(res, f))
    put(os.path.join(res, "lr_selection_runs", "panderm", "lr=1e-05.json"), json.dumps(dict(code_sha256=sha)))
    put(os.path.join(res, "logs", "full_gpu0.log"), "log")
    put(os.path.join(res, "stale", "20261201T000000Z", "main", "fold0", "panderm", "baseline.json"))
    # what must never be released, in every kind of folder
    for folder in (res, main, os.path.join(main, "analysis"), os.path.join(main, "splits"),
                   os.path.join(main, "fold0", "panderm"), os.path.join(main, "fold0", "efficientnet_b0"),
                   os.path.join(res, "seed_noise", "seed1", "fold0", "panderm"), os.path.join(res, "lr_selection_runs", "panderm")):
        for f in WEIGHTS + IMAGES:
            put(os.path.join(folder, f), "binary")
    put(os.path.join(main, "analysis", "fig_weights.pt"), "binary")           # a weight file named like a figure
    put(os.path.join(main, "fold0", "panderm", "fig_x.png"), "binary")        # an image named like a figure, elsewhere


def test_release_never_holds_weights_or_images(tmp_path):
    res, out = str(tmp_path / "results"), str(tmp_path / "results_release")
    make_results(res)
    with pytest.raises(SystemExit, match="not complete"):
        pr.package(res, out, say=lambda *_: None)                              # 555 runs are expected
    assert not os.path.exists(out)
    files = pr.package(res, out, allow_incomplete=True, say=lambda *_: None)
    released = sorted(os.path.relpath(os.path.join(dp, f), out).replace(os.sep, "/")
                      for dp, _, fs in os.walk(out) for f in fs)
    assert released == sorted([f.replace(os.sep, "/") for f in files] + ["MANIFEST.json"])
    for f in released:
        low = f.lower()
        assert not low.endswith((".pt", ".pth", ".safetensors", ".ckpt")), f
        assert not low.endswith((".jpg", ".jpeg", ".bmp", ".npy", ".npz", ".tiff", ".docx", ".log")), f
        if low.endswith(".png"):
            assert f in ("main/analysis/fig_per_class_f1.png", "main/analysis/fig_roc.png"), f
        assert "stale/" not in f and "logs/" not in f and "external_" not in f
    # what the release holds: splits, the tables, values.json, the figures, run records, config records
    for f in ["main/splits/fold0.json", "main/splits/fold4.json", "main/analysis/comparisons_internal.csv",
              "main/analysis/comparisons_external.csv", "main/analysis/values.json", "main/analysis/fig_roc.png",
              "main/fold0/panderm/baseline.json", "main/fold0/efficientnet_b0/sup_b10.json",
              "seed_noise/seed1/fold0/panderm/baseline.json", "sens/st_threshold=0.80/fold0/efficientnet_b0/sup_b10.json",
              "main/config_host_1_20261201T000000Z.json", "seed_noise/seed1/config_host_1_20261201T000000Z.json",
              "sens/st_threshold=0.80/config_host_1_20261201T000000Z.json", "lr_selection.json",
              "lr_selection_runs/panderm/lr=1e-05.json", "stage_plan.json", "main/diffusion_sd_report_fold0.json"]:
        assert f in released, f
    m = json.load(open(os.path.join(out, "MANIFEST.json")))
    assert m["complete"] is False and m["runs"]["full"] == dict(expected=180, finished=2)     # the two baselines above
    assert m["runs"]["budget"]["expected"] == 315 and m["runs"]["seeds"]["expected"] == 60
    assert m["counts"] == dict(splits=5, analysis_tables=4, figures=2, run_records=12, config_records=3)
    assert m["n_files"] == len(files) and "weights" in m["not_included"]
    # the source is untouched (the weights a run still needs stay in results/)
    assert os.path.exists(os.path.join(res, "main", "fold0", "efficientnet_b0", "_baseline_state.pt"))


def test_release_is_checked_after_the_copy_and_replaces_only_its_own_folder(tmp_path):
    res, out = str(tmp_path / "results"), str(tmp_path / "results_release")
    make_results(res)
    pr.package(res, out, allow_incomplete=True, say=lambda *_: None)
    put(os.path.join(out, "main", "analysis", "old_table.csv"), "from an earlier release")
    pr.package(res, out, allow_incomplete=True, say=lambda *_: None)           # an earlier release is replaced whole
    assert not os.path.exists(os.path.join(out, "main", "analysis", "old_table.csv"))
    for bad in ("main/fold0/panderm/_baseline_state.pt", "main/splits/ISIC_0024306.jpg", "notes.txt"):
        put(os.path.join(out, *bad.split("/")), "binary")
        with pytest.raises(SystemExit, match="must not be released"):
            pr.check_release(out, 50.0)
        os.remove(os.path.join(out, *bad.split("/")))
    pr.check_release(out, 50.0)
    with pytest.raises(SystemExit, match="larger than"):
        pr.check_release(out, 1e-9)
    other = str(tmp_path / "my_folder")
    put(os.path.join(other, "thesis.docx"), "mine")
    with pytest.raises(SystemExit, match="not written by this script"):
        pr.package(res, other, allow_incomplete=True, say=lambda *_: None)
    assert os.path.exists(os.path.join(other, "thesis.docx"))


def test_allowed_file_types():
    for f in ("a.pt", "a.pth", "a.safetensors", "a.ckpt", "A.PTH", "main/analysis/fig_a.pt", "a.jpg", "a.bmp", "a.npy",
              "a.npz", "main/fold0/m/fig_a.png", "main/analysis/a.png", "a.docx", "a.txt", "a"):
        assert not pr.allowed(f), f
    for f in ("main/analysis/fig_a.png", "main/analysis/values.json", "main/analysis/comparisons_internal.csv",
              "main/fold0/panderm/baseline.json", "main/config_h_1_t.json"):
        assert pr.allowed(f), f
    assert set(pipeline.WEIGHT_SUFFIXES) <= set(pr.WEIGHT_SUFFIXES)
    assert not any(pat.endswith(pr.WEIGHT_SUFFIXES + (".npy", ".npz", ".jpg")) for pat in pr.PATTERNS)
