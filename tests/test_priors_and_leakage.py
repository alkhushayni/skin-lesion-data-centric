"""Class statistics come from the training fold only, and the leakage check still runs."""
import subprocess
import sys

import numpy as np
import pytest

import data
import strategies as S
from config import CLASSES
from data import check_no_leakage, fold_splits, subset_key
from losses import class_priors, class_weights_from, posthoc_logit_adjust
from run_experiments import run_order

C = len(CLASSES)


def make_ctx(tiny, tmp_path, labels=None):
    images, meta, cfg, folds, splits = tiny
    if labels is not None:
        meta = meta.assign(label=labels)
    return S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, str(tmp_path))


def stub_training(monkeypatch):
    """Replace the training loop by a recorder: the statistics are built before it is called."""
    calls = []

    def fake_train_model(model, train_ds, val_ds, cfg, **kw):
        calls.append(dict(train_labels=train_ds.all_labels().copy(), **kw))
        return model, {}, 0.0
    monkeypatch.setattr(S, "train_model", fake_train_model)
    return calls


@pytest.mark.parametrize("kind", ["cwl", "oversample", "logit_adjusted_loss", "balanced_softmax", "ldam_drw"])
def test_statistics_use_the_training_fold_only(tiny, tmp_path, monkeypatch, kind):
    images, meta, cfg, folds, splits = tiny
    train = splits["train"]
    y_train = meta.label.values[train]
    calls = stub_training(monkeypatch)
    _, _, _, extras = S.fit_full(make_ctx(tiny, tmp_path), "t", kind)

    # the same condition after every validation and test label was replaced: nothing may change
    poisoned = meta.label.values.copy()
    outside = np.setdiff1d(np.arange(len(meta)), train)
    poisoned[outside] = CLASSES.index("vasc")
    _, _, _, extras_poisoned = S.fit_full(make_ctx(tiny, tmp_path, poisoned), "t", kind)

    assert len(outside) > 0 and (poisoned != meta.label.values).any()
    if kind == "cwl":
        expected = class_weights_from(y_train, C)
        assert list(extras["class_weights"].values()) == pytest.approx(expected)
        assert calls[0]["class_weights"] == pytest.approx(expected)
        assert extras_poisoned == extras
        assert list(extras["class_weights"].values()) != pytest.approx(class_weights_from(meta.label.values, C))
    elif kind == "oversample":
        counts = np.bincount(y_train, minlength=C)
        for call in calls:                                 # sampling weights: 1 / (count in the training fold)
            assert call["sampler"].weights.numpy() == pytest.approx(1.0 / counts[y_train])
            assert len(call["sampler"].weights) == len(train)
    else:
        assert extras["class_priors"] == pytest.approx(class_priors(y_train, C))
        assert extras["class_counts"] == pytest.approx(np.bincount(y_train, minlength=C))
        assert extras_poisoned["class_priors"] == extras["class_priors"]
        assert extras["class_priors"] != pytest.approx(class_priors(meta.label.values, C))
        assert extras["class_priors"] != pytest.approx(class_priors(poisoned, C))
    for call in calls:                                     # and the model is trained on the training fold only
        assert len(call["train_labels"]) == len(train)


def test_posthoc_la_prior_is_the_training_fold_prior(tiny, tmp_path):
    images, meta, cfg, folds, splits = tiny
    ctx = make_ctx(tiny, tmp_path)
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(C), size=len(splits["test"])).astype(np.float32)
    val_probs = rng.dirichlet(np.ones(C), size=len(splits["val"])).astype(np.float32)
    np.savez_compressed(tmp_path / "baseline.npz", probs=probs, val_probs=val_probs,
                        image_id=meta.image_id.values[splits["test"]])
    res = S.run_posthoc_la(ctx, "t")
    prior = class_priors(meta.label.values[splits["train"]], C)
    assert res["extras"]["class_priors"] == pytest.approx(prior)
    assert res["probs"] == pytest.approx(posthoc_logit_adjust(probs, prior, 1.0), abs=1e-6)
    assert res["val_probs"] == pytest.approx(posthoc_logit_adjust(val_probs, prior, 1.0), abs=1e-6)
    assert res["train_seconds"] == 0.0 and res["history"] == {}


def test_posthoc_la_refuses_a_baseline_of_other_test_images(tiny, tmp_path):
    images, meta, cfg, folds, splits = tiny
    probs = np.full((len(splits["test"]), C), 1 / C, np.float32)
    np.savez_compressed(tmp_path / "baseline.npz", probs=probs, val_probs=probs,
                        image_id=meta.image_id.values[splits["test"]][::-1])
    with pytest.raises(SystemExit):
        S.run_posthoc_la(make_ctx(tiny, tmp_path), "t")
    with pytest.raises(SystemExit):                        # no baseline at all
        S.run_posthoc_la(S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, str(tmp_path / "none")), "t")


# ---------------------------------------------------------------- leakage check
def test_splits_are_lesion_grouped_and_the_check_passes(tiny):
    images, meta, cfg, folds, splits = tiny
    check_no_leakage(meta, splits)
    lesions = {n: set(meta.lesion_id.iloc[splits[n]]) for n in ("train", "val", "test")}
    assert not lesions["train"] & lesions["val"] and not lesions["train"] & lesions["test"]
    assert not lesions["val"] & lesions["test"]
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(meta)


@pytest.mark.parametrize("pair", [("train", "test"), ("train", "val"), ("val", "test")])
def test_leakage_check_stops_on_a_shared_lesion(tiny, pair):
    images, meta, cfg, folds, splits = tiny
    a, b = pair
    leaky = dict(splits)
    leaky[a] = np.append(splits[a], splits[b][0])          # one image of b's lesion moves into a as well
    with pytest.raises(AssertionError, match="leakage"):
        check_no_leakage(meta, leaky)


def test_leakage_check_stops_on_a_budget_subset_outside_the_training_fold(tiny):
    images, meta, cfg, folds, splits = tiny
    leaky = dict(splits)
    key = subset_key(0.25, "al_pool")
    leaky[key] = np.append(splits[key], splits["test"][0])
    with pytest.raises(AssertionError, match="leakage"):
        check_no_leakage(meta, leaky)


def test_fold_splits_runs_the_leakage_check(tiny, monkeypatch):
    images, meta, cfg, folds, splits = tiny

    def image_level_holdout(idx, meta_, fraction, seed):   # a broken split that ignores lesions
        idx = np.asarray(idx)
        return idx[1::2], idx[0::2]                        # the two images of each lesion are separated
    monkeypatch.setattr(data, "grouped_holdout", image_level_holdout)
    with pytest.raises(AssertionError, match="leakage"):
        fold_splits(meta, folds, 0, cfg)


def test_leakage_check_survives_python_optimised_mode():
    code = ("import sys; sys.path.insert(0, '.'); import numpy as np, pandas as pd; from data import check_no_leakage\n"
            "meta = pd.DataFrame(dict(lesion_id=['a', 'a', 'b']))\n"
            "s = dict(train=np.array([0]), val=np.array([2]), test=np.array([1]))\n"
            "try:\n    check_no_leakage(meta, s)\nexcept AssertionError:\n    print('STOPPED')\n")
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-O", "-c", code], cwd=root, capture_output=True, text=True)
    assert "STOPPED" in out.stdout, out.stderr


def test_dependent_conditions_run_after_their_source():
    assert run_order(["crt", "posthoc_la", "baseline", "cwl"]) == ["baseline", "crt", "posthoc_la", "cwl"]
    assert run_order(["selftrain", "sup"]) == ["sup", "selftrain"]
    assert run_order(["baseline", "cwl", "crt"]) == ["baseline", "cwl", "crt"]
    assert run_order(["crt"]) == ["crt"]
