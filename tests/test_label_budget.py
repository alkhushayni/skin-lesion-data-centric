"""The label-budget arm (ANALYSIS_PLAN.md, Amendment 2): three budgets, labelled subsets of whole lesions from
the training fold only, active learning that ends with as many labels as random sampling, FixMatch with
distribution alignment, and the budget in the names of the result files."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

import analyze
import fixmatch
import stats
import strategies as S
from config import (AL_STRATEGIES, BUDGET_STRATEGIES, CLASSES, Config, DEFAULT_BUDGET_MODELS,
                    DEFAULT_BUDGET_STRATEGIES, DEFAULT_LABEL_BUDGETS, FULL_STRATEGIES, STRATEGIES, budget_tag,
                    parse_run_name, run_name)
from data import BUDGET_PARTS, check_no_leakage, fold_splits, make_folds, subset_key
from fixmatch import DistributionAlignment, PredictionAverage, align_distribution, train_fixmatch
from losses import class_priors
from run_experiments import planned_runs

C = len(CLASSES)
LESIONS = {"akiec": 60, "bcc": 90, "bkl": 150, "df": 40, "mel": 150, "nv": 600, "vasc": 40}
IMAGES_PER_LESION = (1, 1, 2, 1, 3)                       # repeated: most lesions have one image, as in HAM10000


@pytest.fixture(scope="module")
def big():
    """(images, meta, cfg, folds): 7 unbalanced classes, 1 to 3 images per lesion, about 1,800 images. The
    images are blank: the tests that run a condition replace training and prediction."""
    rows = []
    for ci, (dx, n) in enumerate(LESIONS.items()):
        for li in range(n):
            for _ in range(IMAGES_PER_LESION[li % len(IMAGES_PER_LESION)]):
                rows.append(dict(lesion_id=f"L{ci}_{li:04d}", image_id=f"I{len(rows):05d}", dx=dx,
                                 label=CLASSES.index(dx)))
    meta = pd.DataFrame(rows)
    images = np.zeros((len(meta), 8, 8, 3), np.uint8)
    cfg = Config()
    cfg.device, cfg.amp, cfg.num_workers, cfg.image_size = "cpu", False, 0, 8
    return images, meta, cfg, make_folds(meta, cfg.n_folds, cfg.seed)


# ---------------------------------------------------------------- the protocol values
def test_the_defaults_are_the_three_budgets_and_the_seven_conditions():
    cfg = Config()
    assert cfg.label_budget == [0.10, 0.25, 0.50] == DEFAULT_LABEL_BUDGETS
    assert DEFAULT_BUDGET_STRATEGIES == ["sup", "selftrain", "fixmatch_da", "random", "al_entropy", "al_bald",
                                         "al_coreset"]
    assert [s for s in cfg.strategies if s not in FULL_STRATEGIES] == DEFAULT_BUDGET_STRATEGIES
    # plain FixMatch (and the other conditions that left the protocol) can be chosen, and is not a default
    for s in ("fixmatch", "st_cwl", "al_lc", "al_cwl"):
        assert s in STRATEGIES and s in BUDGET_STRATEGIES and s not in cfg.strategies
    assert cfg.budget_models == DEFAULT_BUDGET_MODELS            # the backbones come from config.py, nowhere else
    # active learning: from half the budget, not below 5 % of the training fold, in 6 rounds
    assert [cfg.al_initial_fraction(b) for b in cfg.label_budget] == [0.05, 0.125, 0.25]
    assert cfg.al_initial_fraction(0.06) == 0.05 and cfg.al_rounds == 6


# ---------------------------------------------------------------- (c) whole lesions, training fold only
@pytest.mark.parametrize("k", range(5))
def test_labelled_subsets_hold_whole_lesions_of_the_training_fold_only(big, k):
    images, meta, cfg, folds = big
    s = fold_splits(meta, folds, k, cfg)
    assert set(s) == {"train", "val", "test"} | {subset_key(b, p) for b in cfg.label_budget for p in BUDGET_PARTS}
    lesion, y = meta.lesion_id.values, meta.label.values
    train, outside = set(s["train"].tolist()), np.concatenate([s["val"], s["test"]])
    in_train = pd.Series(lesion[s["train"]]).value_counts()     # images of each lesion in the training fold
    smaller = {}
    for b in cfg.label_budget:
        for part, rest, fraction in (("labelled", "unlabelled", b), ("al_initial", "al_pool", cfg.al_initial_fraction(b))):
            chosen, other = s[subset_key(b, part)], s[subset_key(b, rest)]
            # the subset and its rest are the training fold, nothing else
            assert set(chosen.tolist()) | set(other.tolist()) == train and not set(chosen.tolist()) & set(other.tolist())
            assert not set(chosen.tolist()) & set(outside.tolist()) and not set(other.tolist()) & set(outside.tolist())
            assert not set(lesion[chosen]) & set(lesion[outside]) and not set(lesion[other]) & set(lesion[outside])
            # whole lesions: no lesion is split between the subset and the rest
            assert not set(lesion[chosen]) & set(lesion[other])
            got = pd.Series(lesion[chosen]).value_counts()
            assert (got == in_train[got.index]).all()
            # drawn per class: the share of every class is the budget, up to one lesion (at most 3 images)
            for c in range(C):
                target = max(1, int(round(fraction * (y[s["train"]] == c).sum())))
                assert target <= (y[chosen] == c).sum() <= target + max(IMAGES_PER_LESION) - 1, (b, part, CLASSES[c])
            assert abs(len(chosen) / len(train) - fraction) < 0.02
            # the subset of a smaller budget is part of the subset of a larger one
            if part in smaller:
                assert set(smaller[part].tolist()) < set(chosen.tolist())
            smaller[part] = chosen
    check_no_leakage(meta, s)


def test_leakage_check_covers_every_budget_subset(big):
    images, meta, cfg, folds = big
    s = fold_splits(meta, folds, 0, cfg)
    for b in cfg.label_budget:
        for part in BUDGET_PARTS:
            for other in ("val", "test"):
                leaky = dict(s)
                leaky[subset_key(b, part)] = np.append(s[subset_key(b, part)], s[other][0])
                with pytest.raises(AssertionError, match="leakage"):
                    check_no_leakage(meta, leaky)


def test_processes_with_different_budgets_share_one_splits_file(big, tmp_path):
    """One process per budget in the same output folder: the saved splits keep the subsets of every budget."""
    import dataclasses
    from data import save_splits
    images, meta, cfg, folds = big
    path = str(tmp_path / "splits" / "fold0.json")
    for budgets in ([0.10, 0.25], [0.50]):
        save_splits(meta, fold_splits(meta, folds, 0, dataclasses.replace(cfg, label_budget=budgets)), path)
    saved = json.load(open(path))
    full = fold_splits(meta, folds, 0, cfg)
    assert set(saved) == set(full)                           # train / val / test and the subsets of all three budgets
    for name, idx in full.items():                           # and a budget's subsets do not depend on the other budgets
        assert saved[name] == list(meta.image_id.iloc[idx]), name


# ---------------------------------------------------------------- running a condition without training
class Recorder:
    """What a condition trained on, what it treated as unlabelled, and what it was asked to predict."""

    def __init__(self):
        self.labelled, self.pools, self.fixmatch = [], [], []

    def images(self):
        parts = self.labelled + self.pools + [u for _, u, _ in self.fixmatch] + [l for l, _, _ in self.fixmatch]
        return np.unique(np.concatenate(parts)) if parts else np.array([], int)


def make_ctx(big, tmp_path, monkeypatch, k=0):
    """A fold context whose training, prediction and feature extraction are replaced by recorders."""
    images, meta, cfg, folds = big
    splits = fold_splits(meta, folds, k, cfg)
    rec = Recorder()
    calls = {"n": 0}

    def fake_train_model(model, train_ds, val_ds, cfg, **kw):
        rec.labelled.append(np.array(train_ds.idx))
        return model, dict(best_val_macro_f1=0.5), 0.0

    def confident(n):                                       # every second row is a confident prediction
        calls["n"] += 1
        p = np.random.default_rng(calls["n"]).dirichlet(np.ones(C), size=n)
        p[::2] = 0.01
        p[::2, calls["n"] % C] = 1 - 0.01 * (C - 1)
        return p.astype(np.float32)

    def fake_train_fixmatch(model, labelled_ds, images_, unlabelled_idx, val_ds, cfg, tag="", target_prior=None):
        rec.fixmatch.append((np.array(labelled_ds.idx), np.array(unlabelled_idx), target_prior))
        return model, dict(best_val_macro_f1=0.5), 0.0

    monkeypatch.setattr(S, "train_model", fake_train_model)
    monkeypatch.setattr(S, "predict", lambda model, ds, cfg: confident(len(ds)))
    monkeypatch.setattr(S, "predict_mc_dropout", lambda model, ds, cfg, T: np.stack([confident(len(ds)) for _ in range(T)]))
    monkeypatch.setattr(S, "extract_features",
                        lambda model, ds, cfg: np.random.default_rng(len(ds)).normal(size=(len(ds), 4)).astype(np.float32))
    monkeypatch.setattr(fixmatch, "train_fixmatch", fake_train_fixmatch)
    ctx = S.FoldContext(images, meta, splits, cfg, k, "cnn", False, str(tmp_path))
    pool_set = ctx.pool_set

    def recording_pool_set(idx):
        rec.pools.append(np.array(idx))
        return pool_set(idx)
    ctx.pool_set = recording_pool_set
    return ctx, rec


# ---------------------------------------------------------------- (a) active learning = random in labelled counts
def test_al_targets_are_equal_steps_up_to_the_budget():
    # 50 images at the start, budget 10 % of 1000: 50 more labels in 6 rounds of 8 or 9
    assert S.al_targets(50, 1000, 0.10, 6) == [58, 67, 75, 83, 92, 100]
    assert S.al_targets(250, 1000, 0.50, 6)[-1] == 500 and S.al_targets(125, 1000, 0.25, 6)[-1] == 250
    assert S.al_targets(20, 150, 0.10, 6) == [20] * 6       # tiny data: the start already holds the budget


@pytest.mark.parametrize("budget", DEFAULT_LABEL_BUDGETS)
def test_active_learning_and_random_end_with_equal_labelled_counts(big, tmp_path, monkeypatch, budget):
    ctx, rec = make_ctx(big, tmp_path, monkeypatch)
    cfg, train = ctx.cfg, ctx.s["train"]
    initial = ctx.s[subset_key(budget, "al_initial")]
    target = int(round(budget * len(train)))
    per_round, final = {}, {}
    for cond in AL_STRATEGIES:                              # random, the three criteria, and the two outside the protocol
        del rec.labelled[:]
        e = S.run(ctx, cond, "t", budget=budget)["extras"]
        final[cond] = rec.labelled[-1]
        per_round[cond] = [p["n_labelled"] for p in e["curve"]]
        assert e["rounds"] == cfg.al_rounds == 6 and e["initial_labelled"] == len(initial)
        assert e["n_labelled"] == len(final[cond]) == len(set(final[cond].tolist())) == e["target_labelled"]
        assert set(initial.tolist()) <= set(final[cond].tolist()) <= set(train.tolist())
        assert e["label_budget"] == budget
    assert {len(v) for v in final.values()} == {target}                  # the budget, for random and every criterion
    assert all(v == per_round["random"] for v in per_round.values())     # and the same count after every round
    steps = np.diff(per_round["random"])
    assert len(steps) == 6 and steps.max() - steps.min() <= 1            # 6 equal rounds
    assert per_round["random"][0] == len(initial) and per_round["random"][-1] == target
    assert abs(len(initial) / len(train) - max(budget / 2, 0.05)) < 0.02
    assert len({tuple(sorted(v.tolist())) for v in final.values()}) > 1  # the criteria do choose different images


# ---------------------------------------------------------------- (b) no validation or test image in any pool
@pytest.mark.parametrize("budget", DEFAULT_LABEL_BUDGETS)
def test_no_validation_or_test_image_enters_a_labelled_or_unlabelled_pool(big, tmp_path, monkeypatch, budget):
    ctx, rec = make_ctx(big, tmp_path, monkeypatch, k=1)
    meta = ctx.meta
    train = set(ctx.s["train"].tolist())
    held_out = np.concatenate([ctx.s["val"], ctx.s["test"]])
    held_out_lesions = set(meta.lesion_id.values[held_out])
    for cond in BUDGET_STRATEGIES:                          # every label-budget condition the code can run
        before = (len(rec.labelled), len(rec.pools), len(rec.fixmatch))
        S.run(ctx, cond, "t", budget=budget)
        sets = rec.labelled[before[0]:] + rec.pools[before[1]:]
        for lab, unl, _ in rec.fixmatch[before[2]:]:
            sets += [lab, unl]
        assert sets, cond                                   # the condition did train or predict on something
        for idx in sets:
            assert set(idx.tolist()) <= train, cond
            assert not set(idx.tolist()) & set(held_out.tolist()), cond
            assert not set(meta.lesion_id.values[idx]) & held_out_lesions, cond
    assert len(rec.pools) > 0 and len(rec.fixmatch) == 2    # self-training and AL pools; fixmatch and fixmatch_da
    assert not set(rec.images().tolist()) & set(held_out.tolist())
    # the semi-supervised conditions use the labelled subset of the budget and its rest, nothing more
    L, U = ctx.s[subset_key(budget, "labelled")], ctx.s[subset_key(budget, "unlabelled")]
    for lab, unl, _ in rec.fixmatch:
        assert sorted(lab.tolist()) == sorted(L.tolist()) and sorted(unl.tolist()) == sorted(U.tolist())


def test_self_training_starts_from_the_supervised_model_of_the_same_budget(big, tmp_path, monkeypatch):
    ctx, rec = make_ctx(big, tmp_path, monkeypatch)
    for b in ctx.cfg.label_budget:
        S.run(ctx, "sup", "t", budget=b)
        assert os.path.exists(ctx.state_path(f"sup_{budget_tag(b)}"))    # one kept model per budget
        n = len(rec.labelled)
        e = S.run(ctx, "selftrain", "t", budget=b)["extras"]
        L, U = ctx.s[subset_key(b, "labelled")], ctx.s[subset_key(b, "unlabelled")]
        assert e["n_labelled"] == len(L) and len(rec.labelled) > n       # it pseudo-labelled and trained again
        for idx in rec.labelled[n:]:                                     # the labelled subset plus pseudo-labelled images
            assert set(L.tolist()) <= set(idx.tolist()) <= set(L.tolist()) | set(U.tolist())
    assert len({ctx.state_path(f"sup_{budget_tag(b)}") for b in ctx.cfg.label_budget}) == 3


# ---------------------------------------------------------------- FixMatch with distribution alignment
def test_distribution_alignment_by_hand():
    # the model predicts class 0 for 80 % of the unlabelled images, the labelled images are balanced:
    # an undecided prediction (0.5, 0.5) moves to (0.2, 0.8)
    q = align_distribution(torch.tensor([[0.5, 0.5]]), torch.tensor([0.8, 0.2]), torch.tensor([0.5, 0.5]))
    assert q.numpy() == pytest.approx(np.array([[0.2, 0.8]]), abs=1e-4)
    p = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    same = align_distribution(p, torch.tensor([0.3, 0.3, 0.4]), torch.tensor([0.3, 0.3, 0.4]))
    assert same.numpy() == pytest.approx(p.numpy(), abs=1e-5)             # model prior = target: nothing moves
    assert align_distribution(p, torch.tensor([0.6, 0.2, 0.2]), torch.tensor([0.1, 0.1, 0.8])).sum(1).numpy() \
        == pytest.approx([1, 1])


def test_distribution_alignment_by_hand_with_a_128_batch_average_and_the_labelled_marginal():
    """ReMixMatch (Berthelot et al., ICLR 2020, section 3.1.2; github.com/google-research/remixmatch):
    q~ = Normalize(q x p(y) / p~(y)), p~(y) = mean prediction on unlabelled images over the last 128 batches
    (starting uniform, the current batch excluded), p(y) = class marginal of the labelled set."""
    labels = np.array([0, 1, 1, 1])                           # the labelled set: one image of class 0, three of class 1
    target = class_priors(labels, 2)
    assert target == pytest.approx([0.25, 0.75])              # its class marginal, not uniform
    da = DistributionAlignment(target, window=Config().fixmatch_da_window, device="cpu")
    assert len(da.average.buffer) == 128 and da.target.numpy() == pytest.approx([0.25, 0.75])

    # batch 1: no earlier batch, p~(y) is still uniform (0.5, 0.5):
    #   (0.6, 0.4) x (0.25, 0.75) / (0.5, 0.5) = (0.30, 0.60)  ->  (1/3, 2/3)
    #   (1.0, 0.0) x (0.25, 0.75) / (0.5, 0.5) = (0.50, 0.00)  ->  (1, 0)
    first = torch.tensor([[0.6, 0.4], [1.0, 0.0]])
    assert da(first).numpy() == pytest.approx(np.array([[1 / 3, 2 / 3], [1.0, 0.0]]), abs=1e-5)
    # only afterwards does batch 1 (mean (0.8, 0.2)) enter the average: 127 uniform rows and one row (0.8, 0.2)
    assert da.average.value().numpy() == pytest.approx([(127 * 0.5 + 0.8) / 128, (127 * 0.5 + 0.2) / 128])

    # 63 more batches in which the model predicts class 0 for every unlabelled image: p~(y) is then
    #   (64 x (0.5, 0.5) + (0.8, 0.2) + 63 x (1, 0)) / 128 = (95.8, 32.2) / 128
    for _ in range(63):
        da(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    model = np.array([95.8, 32.2]) / 128
    assert da.average.value().numpy() == pytest.approx(model, abs=1e-6)
    # batch 65, aligned with that average (its own predictions are not in it):
    #   q = (0.6, 0.4): (0.6 x 0.25 / 0.7484, 0.4 x 0.75 / 0.2516) = (0.2004, 1.1925) -> (0.1439, 0.8561)
    #   q = (0.1, 0.9): (0.1 x 0.25 / 0.7484, 0.9 x 0.75 / 0.2516) = (0.0334, 2.6832) -> (0.0123, 0.9877)
    q = np.array([[0.6, 0.4], [0.1, 0.9]])
    by_hand = q * target / model
    by_hand /= by_hand.sum(1, keepdims=True)
    assert by_hand == pytest.approx(np.array([[0.1439, 0.8561], [0.0123, 0.9877]]), abs=1e-4)
    aligned = da(torch.tensor(q, dtype=torch.float32))
    assert aligned.numpy() == pytest.approx(by_hand, abs=1e-5) and aligned.sum(1).numpy() == pytest.approx([1, 1])
    # FixMatch then thresholds the aligned probabilities: the second image passes 0.95 as class 1; unaligned
    # (0.9) it would not, and the first image changes its class from 0 to 1 without passing the threshold
    conf, label = aligned.max(1)
    assert label.tolist() == [1, 1] and (conf >= Config().fixmatch_threshold).tolist() == [False, True]
    assert q.max(1).tolist() == [0.6, 0.9] and q.argmax(1).tolist() == [0, 1]

    # after 128 more batches nothing of the start is left: the average is that of the last 128 batches only
    for _ in range(128):
        da(torch.tensor([[0.2, 0.8]]))
    assert da.average.value().numpy() == pytest.approx([0.2, 0.8], abs=1e-6)
    # a uniform target would give another result: the target is the labelled marginal
    uniform = DistributionAlignment([0.5, 0.5], window=128, device="cpu")
    assert uniform(first).numpy() == pytest.approx(first.numpy(), abs=1e-5)       # uniform / uniform: unchanged
    assert not np.allclose(first.numpy(), DistributionAlignment(target, 128, "cpu")(first).numpy(), atol=0.05)


def test_training_loop_thresholds_the_aligned_probabilities(tiny, monkeypatch):
    """train_fixmatch passes every batch of weak-view predictions through one DistributionAlignment made from
    the target prior it was given and the window of the configuration; without a target prior, none."""
    images, meta, cfg, folds, splits = tiny
    cfg.fixmatch_epochs = 1
    ctx = S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, cfg.out_dir)
    L, U = splits[subset_key(0.5, "labelled")], splits[subset_key(0.5, "unlabelled")]
    made, seen = [], []

    class Spy(DistributionAlignment):
        def __init__(self, target_prior, window, device):
            super().__init__(target_prior, window, device)
            made.append((np.asarray(target_prior), window))

        def __call__(self, probs):
            seen.append((probs.clone(), self.average.value().clone()))
            return super().__call__(probs)
    monkeypatch.setattr(fixmatch, "DistributionAlignment", Spy)
    prior = class_priors(ctx.y[L], C)
    _, hist, _ = train_fixmatch(ctx.new_model(), ctx.train_set(L), images, U, ctx.val_ds, cfg, target_prior=prior)
    steps = int(np.ceil(len(L) / cfg.batch_size))             # one unlabelled batch per labelled batch
    assert len(made) == 1 and made[0][0] == pytest.approx(prior) and made[0][1] == cfg.fixmatch_da_window == 128
    assert len(seen) == steps and steps > 1
    for probs, _ in seen:                                     # the unaligned softmax of the weak views, mu x batch size
        assert probs.shape == (cfg.batch_size * cfg.fixmatch_mu, C) and probs.sum(1).numpy() == pytest.approx(np.ones(len(probs)), abs=1e-5)
    assert seen[0][1].numpy() == pytest.approx(np.full(C, 1 / C))            # the first batch: uniform average
    assert seen[1][1].numpy() == pytest.approx(((127 / C) + seen[0][0].mean(0).numpy()) / 128, abs=1e-6)
    del made[:], seen[:]
    train_fixmatch(ctx.new_model(), ctx.train_set(L), images, U, ctx.val_ds, cfg, target_prior=None)
    assert made == [] and seen == []                          # plain fixmatch: no alignment


def test_prediction_average_is_the_mean_of_the_last_batches():
    avg = PredictionAverage(3, window=4, device="cpu")
    assert avg.value().numpy() == pytest.approx([1 / 3] * 3)             # starts uniform
    batches = [torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]), torch.tensor([[0, 0, 1.0]]), torch.tensor([[1.0, 0, 0]]),
               torch.tensor([[0, 1.0, 0]]), torch.tensor([[0, 0, 1.0]]), torch.tensor([[0, 0, 1.0]])]
    for b in batches:
        avg.update(b)
    last4 = torch.stack([b.mean(0) for b in batches[-4:]]).mean(0)
    assert avg.value().numpy() == pytest.approx(last4.numpy()) and avg.value().sum().item() == pytest.approx(1)


def test_fixmatch_da_aligns_to_the_class_prior_of_the_labelled_subset(big, tmp_path, monkeypatch):
    ctx, rec = make_ctx(big, tmp_path, monkeypatch)
    budget = 0.25
    L = ctx.s[subset_key(budget, "labelled")]
    e = S.run(ctx, "fixmatch_da", "t", budget=budget)["extras"]
    plain = S.run(ctx, "fixmatch", "t", budget=budget)["extras"]
    (_, _, prior), (_, _, none) = rec.fixmatch
    assert none is None and plain["distribution_alignment"] is False and "target_prior" not in plain
    assert prior == pytest.approx(class_priors(ctx.y[L], C)) and e["target_prior"] == pytest.approx(prior)
    assert e["distribution_alignment"] is True and e["da_window"] == ctx.cfg.fixmatch_da_window == 128
    # the hidden labels of the other training images and of the validation and test images do not enter it
    images, meta, cfg, folds = big
    poisoned = meta.label.values.copy()
    others = np.setdiff1d(np.arange(len(meta)), L)
    poisoned[others] = (poisoned[others] + 1) % C            # every label outside the labelled subset is changed
    ctx2 = S.FoldContext(images, meta.assign(label=poisoned), ctx.s, cfg, 0, "cnn", False, str(tmp_path))
    S.run(ctx2, "fixmatch_da", "t", budget=budget)
    assert rec.fixmatch[-1][2] == pytest.approx(prior)
    assert prior != pytest.approx(class_priors(ctx.y[ctx.s["train"]], C))


def test_fixmatch_with_distribution_alignment_trains(tiny):
    """One real epoch on the tiny data set, with and without alignment (same data, same initial weights)."""
    images, meta, cfg, folds, splits = tiny
    cfg.fixmatch_epochs, cfg.fixmatch_da_window = 1, 4
    ctx = S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, cfg.out_dir)
    L, U = splits[subset_key(0.5, "labelled")], splits[subset_key(0.5, "unlabelled")]
    prior = class_priors(ctx.y[L], C)
    for target in (prior, None):
        model, hist, _ = train_fixmatch(ctx.new_model(), ctx.train_set(L), images, U, ctx.val_ds, cfg, target_prior=target)
        assert hist["epoch"] == [1.0] and np.isfinite(hist["loss_l"][0]) and np.isfinite(hist["loss_u"][0])
        assert 0 <= hist["mask_rate"][0] <= 1 and 0 <= hist["best_val_macro_f1"] <= 1
        assert all(torch.isfinite(p).all() for p in model.parameters())


# ---------------------------------------------------------------- (d) budget file names
def test_run_names_carry_the_budget_and_are_parsed_back():
    assert run_name("al_bald", 0.10) == "al_bald_b10" and run_name("sup", 0.5) == "sup_b50"
    assert run_name("fixmatch_da", 0.25) == "fixmatch_da_b25" and run_name("baseline") == "baseline"
    assert parse_run_name("al_bald_b10") == ("al_bald", 0.10) and parse_run_name("fixmatch_da_b25") == ("fixmatch_da", 0.25)
    assert parse_run_name("sup_b50") == ("sup", 0.50) and parse_run_name("random_b05") == ("random", 0.05)
    for s in BUDGET_STRATEGIES:                              # every condition at every budget, there and back
        for b in DEFAULT_LABEL_BUDGETS:
            assert parse_run_name(run_name(s, b)) == (s, b)
    for s in FULL_STRATEGIES:                                # a full-label condition has no budget
        assert parse_run_name(s) == (s, None) and run_name(s, 0.5) == s
    # not a run this code writes: an unknown name, a label-budget condition without its budget (as written
    # before the budgets existed), a full-label condition with one, a malformed budget
    for name in ("sup50", "sup", "selftrain", "al_bald", "baseline_b10", "al_bald_b1", "al_bald_b000", "al_bald_b",
                 "al_bald_bxx", "al_bald_b10_b25", "nothing"):
        assert parse_run_name(name) == (None, None), name
    with pytest.raises(ValueError):
        run_name("sup")                                      # a label-budget run needs its budget
    for bad in (0.125, 0, 1.5, -0.1):
        with pytest.raises(ValueError):
            budget_tag(bad)
    assert [budget_tag(b) for b in DEFAULT_LABEL_BUDGETS] == ["b10", "b25", "b50"] and budget_tag(1) == "b100"


def test_the_runner_plans_every_budget_condition_once_per_budget():
    plan = planned_runs(Config().strategies, Config().label_budget)
    names = [n for n, _, _ in plan]
    assert len(names) == len(set(names)) == 9 + 7 * 3
    assert names[:9] == Config().strategies[:9]              # the full-label conditions run once, without a budget
    assert all(b is None for _, _, b in plan[:9])
    for i, b in enumerate(DEFAULT_LABEL_BUDGETS):            # then budget by budget
        block = plan[9 + 7 * i: 9 + 7 * (i + 1)]
        assert [n for n, _, _ in block] == [run_name(s, b) for s in DEFAULT_BUDGET_STRATEGIES]
        assert {x for _, _, x in block} == {b}
    assert "al_bald_b10" in names and "fixmatch_da_b25" in names and "sup_b50" in names
    # within a budget a condition runs after the one it starts from, whatever the order on the command line
    assert [n for n, _, _ in planned_runs(["selftrain", "crt", "sup", "baseline"], [0.5, 0.1])] == \
        ["baseline", "crt", "sup_b50", "selftrain_b50", "sup_b10", "selftrain_b10"]


def write_run(root, fold, model, name, strategy=None):
    d = os.path.join(root, f"fold{fold}", model)
    os.makedirs(d, exist_ok=True)
    y = np.arange(14) % C
    np.savez_compressed(os.path.join(d, name + ".npz"), probs=np.eye(C, dtype=np.float32)[y], y=y,
                        image_id=np.array([f"i{fold}_{i}" for i in range(14)]),
                        lesion_id=np.array([f"l{fold}_{i}" for i in range(14)]))
    json.dump(dict(fold=fold, model=model, strategy=strategy or name, train_seconds=1.0, extras={}),
              open(os.path.join(d, name + ".json"), "w"))


def test_the_analysis_reads_the_budget_from_the_file_name(tmp_path):
    root = str(tmp_path)
    names = ["baseline", "sup_b10", "al_bald_b10", "random_b10", "sup_b50", "fixmatch_da_b25", "st_cwl_b50",
             "al_coreset_b75", "sup50", "selftrain"]
    for name in names:
        write_run(root, 0, "efficientnet_b0", name)
    runs = analyze.load_runs(root)
    assert {k[2] for k in runs} == set(names) and all(k[:2] == (0, "efficientnet_b0") for k in runs)
    known, unknown = stats.order_runs(k[2] for k in runs)
    # full-label conditions first, then the label-budget runs by budget; a budget outside the protocol is
    # placed too; a label-budget condition without its budget cannot be placed
    assert known == ["baseline", "sup_b10", "random_b10", "al_bald_b10", "fixmatch_da_b25", "sup_b50", "st_cwl_b50",
                     "al_coreset_b75"]
    assert unknown == ["selftrain", "sup50"]
    assert [stats.label_budget_of(n) for n in known[1:]] == [0.10, 0.10, 0.10, 0.25, 0.50, 0.50, 0.75]
    assert np.isnan(stats.label_budget_of("baseline")) and stats.is_budget_run("sup_b10") and not stats.is_budget_run("crt")
    assert analyze.skey("al_bald_b10") == "ALB_B10" and analyze.skey("sup_b50") == "SUP_B50" and analyze.skey("baseline") == "BASE"
    assert analyze.sname("al_bald_b10") == "AL: BALD (10%)" and analyze.sname("sup_b25") == "Supervised (25%)"
    assert analyze.sname("baseline") == "Baseline"
    keys = [analyze.skey(n) for n in stats.CONDITIONS]
    assert len(set(keys)) == len(keys)                       # every run of the protocol has its own key
    # a result file that was renamed (or copied to another budget) is refused
    write_run(str(tmp_path / "renamed"), 0, "efficientnet_b0", "al_bald_b25", strategy="al_bald_b10")
    with pytest.raises(SystemExit, match="al_bald_b25"):
        analyze.load_runs(str(tmp_path / "renamed"))


def test_each_budget_is_compared_only_with_its_equal_budget_reference():
    assert len(stats.BUDGET_PAIRS) == 5 and len(stats.BUDGET_FAMILY) == 15
    for s, ref in stats.BUDGET_FAMILY:
        (cond, b), (ref_cond, ref_b) = parse_run_name(s), parse_run_name(ref)
        assert b == ref_b and b in DEFAULT_LABEL_BUDGETS, (s, ref)
        assert ref_cond == ("random" if cond.startswith("al_") else "sup"), (s, ref)
    assert {parse_run_name(s)[1] for s, _ in stats.BUDGET_FAMILY} == set(DEFAULT_LABEL_BUDGETS)
    assert {parse_run_name(s)[0] for s, _ in stats.BUDGET_FAMILY} == set(DEFAULT_BUDGET_STRATEGIES) - {"sup", "random"}
    # the conditions outside the protocol are in no family
    tested = {parse_run_name(x)[0] for pair in stats.BUDGET_FAMILY for x in pair}
    assert not tested & {"fixmatch", "st_cwl", "al_lc", "al_cwl"}

    rng = np.random.default_rng(0)
    y = np.tile(np.arange(C), 40)
    ids = np.array([f"i{i}" for i in range(len(y))])
    lesions = np.array([f"HAM_{i // 2}" for i in range(len(y))])

    def probs(acc):
        p = rng.dirichlet(np.ones(C), size=len(y)) * 0.6
        p[np.arange(len(y)), np.where(rng.random(len(y)) < acc, y, (y + 1) % C)] += 0.4
        return p / p.sum(1, keepdims=True)
    pooled = {s: dict(probs=probs(0.5 + 0.01 * i), y=y, image_id=ids, lesion_id=lesions)
              for i, s in enumerate(stats.CONDITIONS)}
    asked = []

    def get_pooled(m, s):
        asked.append(s)
        return pooled[s]
    t = stats.decide(stats.compare_internal(get_pooled, lambda m, s: True, ["efficientnet_b0"], DEFAULT_BUDGET_MODELS, B=20),
                     {(m, "internal"): 0.01 for m in DEFAULT_BUDGET_MODELS})
    f2 = t[t.family == "F2"]
    assert len(f2) == 45 and set(f2.family_size) == {45} and set(f2.model) == set(DEFAULT_BUDGET_MODELS)
    assert f2.groupby("label_budget").size().to_dict() == {0.10: 15, 0.25: 15, 0.50: 15}
    for r in f2.itertuples():
        assert parse_run_name(r.strategy)[1] == parse_run_name(r.reference)[1] == r.label_budget
        assert (r.strategy, r.reference) in stats.BUDGET_FAMILY
    # Holm over the whole label-budget family (all budgets and backbones together), not per budget
    assert f2.p_boot_holm.values == pytest.approx(stats.holm(f2.p_boot.values, 45))
    three = pd.DataFrame(dict(family="F2", model="efficientnet_b0", floor_scope="internal", delta=0.1,
                              p_boot=[0.001, 0.002, 0.003], p_mcnemar=1.0, label_budget=[0.10, 0.25, 0.50]))
    assert stats.decide(three, {}).p_boot_holm.tolist() == pytest.approx([0.045, 0.088, 0.129])   # x45, x44, x43
    assert t[t.family == "F1"].label_budget.isna().all() and set(t[t.family == "F1"].family_size) == {32}
    assert not {"fixmatch_b50", "st_cwl_b10", "al_lc_b25", "al_cwl_b50"} & set(asked)      # described, never tested


# ---------------------------------------------------------------- the options of the runner
def test_runner_options_for_the_label_budgets(monkeypatch):
    import sys
    import run_experiments
    base = ["run_experiments.py", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", base)
    cfg, a = run_experiments.parse()
    assert cfg.label_budget == [0.10, 0.25, 0.50] and cfg.budget_models == DEFAULT_BUDGET_MODELS   # config.py decides
    monkeypatch.setattr(sys, "argv", base + ["--label-budget", "0.5"])
    assert run_experiments.parse()[0].label_budget == [0.5]
    monkeypatch.setattr(sys, "argv", base + ["--set", "label_budget=0.1,0.25", "st_threshold=0.8"])
    cfg, a = run_experiments.parse()
    assert cfg.label_budget == [0.1, 0.25] and cfg.st_threshold == 0.8 and a.explicit == ["label_budget", "st_threshold"]
    monkeypatch.setattr(sys, "argv", base + ["--label-budget", "0.125"])
    with pytest.raises(ValueError, match="whole percentage"):
        run_experiments.parse()
    monkeypatch.setattr(sys, "argv", base + ["--strategies", "fixmatch", "sup"])       # plain FixMatch can be chosen
    assert [n for n, _, _ in planned_runs(run_experiments.parse()[0].strategies, [0.5])] == ["fixmatch_b50", "sup_b50"]
    monkeypatch.setattr(sys, "argv", base + ["--strategies", "sup50"])                  # the old name is gone
    with pytest.raises(SystemExit):
        run_experiments.parse()
