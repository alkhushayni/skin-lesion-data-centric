"""Condition diffusion_sd on a tiny random pipeline (tests/tiny_sd.py; CPU, no download).

(a) the LoRA trainer receives and opens training-fold images only;
(b) sampling is resumable: stored images are not generated again;
(c) the synthetic images enter the training set only, never validation or test.
"""
import dataclasses
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

import diffusion_sd as D
import quality as Q
import strategies as S
from config import CLASSES, Config, DEFAULT_FULL_STRATEGIES, FULL_STRATEGIES, STRATEGIES
from data import fold_splits
from tiny_sd import RESOLUTION, make_tiny_pipeline

C = len(CLASSES)
TARGET = 20                                   # top-up target of the tests (training images per class)


@pytest.fixture(scope="session")
def tiny_sd_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("tiny_sd"))
    make_tiny_pipeline().save_pretrained(d)
    return d


@pytest.fixture
def sd(tiny_sd_dir):
    return D.SDConfig(base_model=tiny_sd_dir, resolution=RESOLUTION, train_steps=3, train_batch_size=2, lora_lr=1e-2,
                      lr_warmup_steps=1, sample_steps=2, sample_batch_size=4, checkpoint_every=2)


@pytest.fixture
def fold(tiny, tmp_path):
    """The tiny data set with its images written to files (the LoRA trainer reads files, not the cache)."""
    images, meta, cfg, folds, splits = tiny
    os.makedirs(tmp_path / "img")
    paths = []
    for i, image_id in enumerate(meta.image_id):
        paths.append(str(tmp_path / "img" / f"{image_id}.png"))
        Image.fromarray(images[i]).save(paths[-1])
    meta = meta.assign(path=paths)
    cfg.synth_target_per_class, cfg.cache_dir = TARGET, str(tmp_path / "cache")
    return images, meta, cfg, folds, splits


def no_download_quality(monkeypatch):
    """FID features from a small fixed network and LPIPS on a random AlexNet: nothing is downloaded."""
    class Features(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(48, 8)

        def forward(self, x):
            return self.lin(torch.nn.functional.adaptive_avg_pool2d(x.float() / 255, 4).flatten(1))
    monkeypatch.setattr(Q, "FID_FEATURE", Features().eval())
    real_lpips = Q.lpips_network
    monkeypatch.setattr(Q, "lpips_network", lambda device, pretrained_backbone=True: real_lpips(device, False))


def record_generate(monkeypatch):
    """Replace the sampler by a recorder: image j of class c is filled with the value 10 * c + j % 10."""
    calls = []

    def fake_generate(pipe, emb, cls, indices, sdcfg, seed, device, out_size):
        calls.append((cls, list(indices)))
        return np.stack([np.full((out_size, out_size, 3), 10 * cls + j % 10, np.uint8) for j in indices])
    monkeypatch.setattr(D, "generate", fake_generate)
    return calls


# ======================================================================= settings and registration
def test_settings_are_the_requested_ones_and_live_in_sdconfig():
    sd = D.SDConfig()
    assert sd.base_model == "stable-diffusion-v1-5/stable-diffusion-v1-5" and len(sd.revision) == 40
    assert (sd.resolution, sd.lora_rank, sd.train_steps, sd.fp16, sd.gradient_checkpointing) == (512, 16, 4000, True, True)
    assert (sd.sample_steps, sd.guidance_scale, sd.ssim_threshold) == (25, 3.0, 0.9)
    assert D.prompts(sd)[CLASSES.index("mel")] == "a dermoscopic image of melanoma"
    assert len(D.prompts(sd)) == C + 1 and D.prompts(sd)[C] == "" and set(D.CLASS_NAMES) == set(CLASSES)
    assert Config().synth_target_per_class == 1500                       # the same top-up target as before
    assert not set(sd.to_dict()) & set(Config().to_dict())                # no SD setting hides in config.py
    changed = D.sd_config_from(["train_steps=7", "guidance_scale=2.5", "fp16=false", "base_model=some/dir"])
    assert (changed.train_steps, changed.guidance_scale, changed.fp16, changed.base_model) == (7, 2.5, False, "some/dir")
    with pytest.raises(AttributeError):
        D.sd_config_from(["no_such_setting=1"])


def test_diffusion_sd_is_a_default_condition_and_the_old_diffusion_is_only_selectable():
    assert "diffusion_sd" in DEFAULT_FULL_STRATEGIES and "diffusion_sd" in Config().strategies
    assert "diffusion" not in DEFAULT_FULL_STRATEGIES and "diffusion" not in Config().strategies
    assert "diffusion" in FULL_STRATEGIES and "diffusion" in STRATEGIES   # still accepted by --strategies
    assert set(S.SYNTH_STRATEGIES) == {"dcgan", "diffusion", "diffusion_sd"}
    assert len(DEFAULT_FULL_STRATEGIES) == 9                              # the Holm families keep their size


def test_images_to_generate_tops_up_the_minority_classes_only(fold):
    images, meta, cfg, folds, splits = fold
    labels = meta.label.values[splits["train"]]
    needs = D.images_to_generate(labels, TARGET)
    counts = np.bincount(labels, minlength=C)
    assert needs == {c: max(0, TARGET - int(counts[c])) for c in range(C)}
    assert needs[CLASSES.index("nv")] == 0 and sum(needs.values()) > 0
    assert D.images_to_generate(meta.label.values, TARGET) != needs       # counted on the training fold, not on all images


# ======================================================================= (a) what the LoRA sees
def test_lora_trainer_receives_training_fold_paths_only(fold, sd, monkeypatch):
    images, meta, cfg, folds, splits = fold
    seen = []

    def fake_train_lora(paths, labels, sdcfg, lora_dir, seed, device, deadline=None, log="", heartbeat=None):
        seen.append((list(paths), np.asarray(labels).copy()))
        return dict(finished=False, steps=0, seconds=0.0, steps_per_sec=None)
    monkeypatch.setattr(D, "train_lora", fake_train_lora)
    with pytest.raises(D.GenerationIncomplete):
        D.diffusion_sd_augmentation_for_fold(images, meta, splits, cfg, 0, cfg.cache_dir, sd, compute_quality=False)
    (paths, labels), = seen
    train, val, test = (set(meta.path.values[splits[n]]) for n in ("train", "val", "test"))
    assert set(paths) == train and len(paths) == len(splits["train"])
    assert not set(paths) & val and not set(paths) & test and val and test
    by_path = meta.set_index("path")
    assert list(labels) == list(by_path.label[paths])                     # every image with its own label
    lesions = set(by_path.lesion_id[paths])
    assert not lesions & set(meta.lesion_id.values[splits["val"]]) and not lesions & set(meta.lesion_id.values[splits["test"]])
    record = json.load(open(os.path.join(cfg.cache_dir, "diffusion_sd_fold0", "lora", "train_images.json")))
    assert record == list(meta.image_id.values[np.sort(splits["train"])])


def test_lora_training_opens_training_fold_files_only_and_changes_the_unet(fold, sd, monkeypatch):
    images, meta, cfg, folds, splits = fold
    no_download_quality(monkeypatch)
    opened, real_load = [], D.load_image

    def recording_load(path, size):
        opened.append(path)
        return real_load(path, size)
    monkeypatch.setattr(D, "load_image", recording_load)
    x, y, report = D.diffusion_sd_augmentation_for_fold(images, meta, splits, cfg, 0, cfg.cache_dir, sd)
    assert len(opened) == sd.train_steps * sd.train_batch_size
    assert set(opened) <= set(meta.path.values[splits["train"]])
    assert not set(opened) & (set(meta.path.values[splits["val"]]) | set(meta.path.values[splits["test"]]))

    # the synthetic images: the number each minority class lacks, in the classifier's image size
    labels = meta.label.values[splits["train"]]
    needs = D.images_to_generate(labels, TARGET)
    assert x.dtype == np.uint8 and x.shape == (sum(needs.values()), cfg.image_size, cfg.image_size, 3)
    assert {c: int((y == c).sum()) for c in range(C)} == needs
    fold_dir = os.path.join(cfg.cache_dir, "diffusion_sd_fold0")
    assert os.path.exists(os.path.join(fold_dir, "lora", D.LORA_FILE))
    assert not os.path.exists(os.path.join(fold_dir, "lora", "checkpoint.pt"))
    assert not os.path.exists(os.path.join(fold_dir, "busy.lock"))

    # the trained LoRA is what the sampler uses: its U-Net differs from the base U-Net
    base = D.load_pipeline(sd, "cpu")
    tuned = D.sampling_pipeline(sd, os.path.join(fold_dir, "lora"), "cpu")
    g = torch.Generator().manual_seed(0)
    lat, emb = torch.randn(1, 4, 16, 16, generator=g), torch.randn(1, 24, 32, generator=g)
    with torch.no_grad():
        a = base.unet(lat, 10, encoder_hidden_states=emb, return_dict=False)[0]
        b = tuned.unet(lat, 10, encoder_hidden_states=emb, return_dict=False)[0]
    assert float((a - b).abs().max()) > 1e-5
    assert type(tuned.scheduler).__name__ == "DPMSolverMultistepScheduler"
    assert tuned.scheduler.config.algorithm_type == "dpmsolver++" and tuned.safety_checker is None

    # per-fold quality file next to the samples, one entry per topped-up class; the report carries it too
    quality = json.load(open(os.path.join(fold_dir, "quality.json")))
    assert set(quality) == {CLASSES[c] for c in range(C) if needs[c] > 0} == set(report)
    for name, q in quality.items():
        assert {"fid", "kid", "kid_std", "nn_ssim", "nn_ssim_max", "frac_nn_ssim_above_threshold", "nn_lpips",
                "nn_lpips_min", "ssim_threshold", "n_real", "n_generated"} <= set(q)
        assert q["n_real"] == int((labels == CLASSES.index(name)).sum()) and q["ssim_threshold"] == 0.9
        assert report[name]["fid"] == q["fid"] and report[name]["n_generated"] == needs[CLASSES.index(name)]
        assert report[name]["train_seconds"] > 0 and report[name]["sample_seconds"] > 0
    assert os.path.exists(os.path.join(fold_dir, "samples", "df", "00000.npy"))


@pytest.mark.parametrize("held", ["val", "test"])
def test_a_validation_or_test_image_among_the_training_images_stops_the_run(fold, sd, monkeypatch, held):
    images, meta, cfg, folds, splits = fold
    monkeypatch.setattr(D, "train_lora", lambda *a, **k: pytest.fail("the LoRA trainer must not be reached"))
    leaky = dict(splits, train=np.append(splits["train"], splits[held][0]))
    with pytest.raises(AssertionError, match="leakage"):
        D.diffusion_sd_augmentation_for_fold(images, meta, leaky, cfg, 0, cfg.cache_dir, sd)
    # the image is moved, but the other image of its lesion stays behind: still stopped
    moved = dict(splits, train=np.append(splits["train"], splits[held][0]), **{held: splits[held][1:]})
    assert meta.lesion_id.values[splits[held][0]] in set(meta.lesion_id.values[moved[held]])
    with pytest.raises(AssertionError, match="lesions"):
        D.diffusion_sd_augmentation_for_fold(images, meta, moved, cfg, 0, cfg.cache_dir, sd)
    assert not os.path.exists(os.path.join(cfg.cache_dir, "diffusion_sd_fold0"))


def test_a_cache_made_for_other_training_images_or_settings_is_refused(fold, sd, monkeypatch):
    images, meta, cfg, folds, splits = fold

    def fake_train_lora(paths, labels, sdcfg, lora_dir, *a, **k):
        open(os.path.join(lora_dir, D.LORA_FILE), "wb").close()
        return dict(finished=True, steps=sdcfg.train_steps, seconds=1.0, steps_per_sec=1.0)
    monkeypatch.setattr(D, "train_lora", fake_train_lora)
    monkeypatch.setattr(D, "sampling_pipeline", lambda *a, **k: None)
    monkeypatch.setattr(D, "prompt_embeddings", lambda *a, **k: None)
    calls = record_generate(monkeypatch)
    run = lambda s, sdcfg=sd, c=cfg: D.diffusion_sd_augmentation_for_fold(images, meta, s, c, 0, cfg.cache_dir, sdcfg,
                                                                          compute_quality=False)
    x, y, _ = run(splits)
    n_calls = len(calls)
    x2, y2, _ = run(splits)                                               # same fold again: read from the cache
    assert len(calls) == n_calls and np.array_equal(x, x2) and np.array_equal(y, y2)
    other = fold_splits(meta, folds, 1, cfg)                              # other training images, same folder
    assert set(other["train"]) & set(splits["test"])                      # ... which include test images of fold 0
    with pytest.raises(SystemExit, match="other training images"):
        run(other)
    with pytest.raises(SystemExit, match="other training images or LoRA settings"):
        run(splits, dataclasses.replace(sd, lora_rank=4))
    with pytest.raises(SystemExit, match="sampling settings"):
        run(splits, dataclasses.replace(sd, guidance_scale=5.0))
    run(splits, dataclasses.replace(sd, sample_batch_size=2, checkpoint_every=9))   # machine settings may differ
    assert len(calls) == n_calls

    # another top-up target reuses the stored images and generates only the additional ones
    bigger = dataclasses.replace(cfg, synth_target_per_class=TARGET + 3)
    x3, y3, _ = run(splits, c=bigger)
    labels = meta.label.values[splits["train"]]
    old, new = D.images_to_generate(labels, TARGET), D.images_to_generate(labels, TARGET + 3)
    assert sorted((c, j) for c, idx in calls[n_calls:] for j in idx) == \
        sorted((c, j) for c in range(C) for j in range(old[c], new[c]))
    for c in range(C):
        assert np.array_equal(x3[y3 == c][:old[c]], x[y == c])


# ======================================================================= (b) resumable sampling
def test_resumable_sampling_skips_existing_images(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CHUNK", 4)                                    # several files with few images
    calls = record_generate(monkeypatch)
    sd, d = D.SDConfig(sample_batch_size=3), str(tmp_path / "samples" / "df")
    stored = np.full((5, 8, 8, 3), 255, np.uint8)                         # images 0-4 exist (an earlier session)
    D.append_samples(d, 0, stored)
    assert D.count_samples(d) == 5 and sorted(os.listdir(d)) == ["00000.npy", "00001.npy"]
    made, done = D.sample_class(None, None, 3, 11, sd, 0, d, "cpu", 8)
    assert (made, done) == (6, True)
    assert calls == [(3, [5, 6, 7]), (3, [8, 9, 10])]                     # images 0-4 were not generated again
    out = D.read_samples(d, 11, 8)
    assert np.array_equal(out[:5], stored)                                # ... and were not overwritten
    assert [int(a[0, 0, 0]) for a in out[5:]] == [35, 36, 37, 38, 39, 30]
    assert sorted(os.listdir(d)) == ["00000.npy", "00001.npy", "00002.npy"]   # no temporary file is left
    assert D.sample_class(None, None, 3, 11, sd, 0, d, "cpu", 8) == (0, True) and len(calls) == 2
    assert D.sample_class(None, None, 3, 8, sd, 0, d, "cpu", 8) == (0, True)  # a smaller target needs nothing
    assert len(D.read_samples(d, 8, 8)) == 8 and len(calls) == 2
    assert D.count_samples(str(tmp_path / "samples" / "none")) == 0
    assert D.read_samples(str(tmp_path / "samples" / "none"), 0, 8).shape == (0, 8, 8, 3)


def test_sampling_stops_at_the_deadline_and_continues_later(tmp_path, monkeypatch):
    calls = record_generate(monkeypatch)
    sd, d = D.SDConfig(sample_batch_size=2), str(tmp_path / "samples" / "mel")
    now = [100.0]
    monkeypatch.setattr(D.time, "time", lambda: now[0])
    real_append = D.append_samples

    def append_then_advance(*a):
        real_append(*a)
        now[0] += 10                                                      # every batch takes 10 "seconds"
    monkeypatch.setattr(D, "append_samples", append_then_advance)
    assert D.sample_class(None, None, 4, 9, sd, 0, d, "cpu", 8, deadline=115.0) == (4, False)
    assert D.count_samples(d) == 4                                        # what was generated is stored
    assert D.sample_class(None, None, 4, 9, sd, 0, d, "cpu", 8, deadline=1e9) == (5, True)
    assert [idx for _, idx in calls] == [[0, 1], [2, 3], [4, 5], [6, 7], [8]]   # no image twice


def test_an_image_does_not_depend_on_the_interruptions(sd):
    pipe = make_tiny_pipeline().to("cpu")
    pipe.set_progress_bar_config(disable=True)
    emb = D.prompt_embeddings(pipe, sd, "cpu")
    assert emb.shape[0] == C + 1
    whole = D.generate(pipe, emb, 2, range(5), sd, 7, "cpu", 16)
    parts = np.concatenate([D.generate(pipe, emb, 2, [0, 1], sd, 7, "cpu", 16), D.generate(pipe, emb, 2, [2, 3, 4], sd, 7, "cpu", 16)])
    assert whole.shape == (5, 16, 16, 3) and whole.dtype == np.uint8
    assert np.abs(whole.astype(int) - parts.astype(int)).max() <= 1       # same images in other batches
    other_class = D.generate(pipe, emb, 3, range(5), sd, 7, "cpu", 16)
    other_seed = D.generate(pipe, emb, 2, range(5), sd, 8, "cpu", 16)
    assert not np.array_equal(whole, other_class) and not np.array_equal(whole, other_seed)
    assert len({whole[j].tobytes() for j in range(5)}) == 5               # five different images


def test_an_interrupted_fold_continues_without_training_or_generating_twice(fold, sd, monkeypatch):
    images, meta, cfg, folds, splits = fold
    trained, generated, real_train, real_generate = [], [], D.train_lora, D.generate
    stop_after = [2]

    def counting_train(*a, **k):
        trained.append(1)
        return real_train(*a, **k)

    def interrupted_generate(pipe, emb, cls, indices, *a):
        if stop_after[0] is not None and len(generated) >= stop_after[0]:
            raise KeyboardInterrupt                                       # the session is killed
        generated.append((cls, list(indices)))
        return real_generate(pipe, emb, cls, indices, *a)
    monkeypatch.setattr(D, "train_lora", counting_train)
    monkeypatch.setattr(D, "generate", interrupted_generate)
    run = lambda: D.diffusion_sd_augmentation_for_fold(images, meta, splits, cfg, 0, cfg.cache_dir, sd, compute_quality=False)
    with pytest.raises(KeyboardInterrupt):
        run()
    fold_dir = os.path.join(cfg.cache_dir, "diffusion_sd_fold0")
    assert len(generated) == 2 and not os.path.exists(os.path.join(fold_dir, "busy.lock"))
    stop_after[0] = None
    x, y, report = run()                                                  # the next session
    needs = D.images_to_generate(meta.label.values[splits["train"]], TARGET)
    assert trained == [1]                                                 # the LoRA was not trained again
    made = sorted((c, j) for c, idx in generated for j in idx)
    assert made == sorted((c, j) for c in range(C) for j in range(needs[c]))   # every image exactly once
    assert {c: int((y == c).sum()) for c in range(C)} == needs
    x_again, y_again, _ = run()                                           # a third session generates nothing
    assert len(generated) == len(set(map(str, generated))) and np.array_equal(x, x_again) and len(trained) == 1
    assert sum(len(idx) for _, idx in generated) == len(x)


def test_lora_training_continues_from_its_checkpoint_with_the_same_result(fold, sd, tmp_path):
    images, meta, cfg, folds, splits = fold
    paths, labels, _, _ = D.training_fold_images(meta, splits)
    sd = dataclasses.replace(sd, train_steps=4, checkpoint_every=2)
    from safetensors.torch import load_file
    a = D.train_lora(paths, labels, sd, str(tmp_path / "a"), 5, "cpu")
    assert a["finished"] and a["steps"] == 4

    beats = []

    def killed_after_three_steps():
        beats.append(1)
        if len(beats) == 3:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        D.train_lora(paths, labels, sd, str(tmp_path / "b"), 5, "cpu", heartbeat=killed_after_three_steps)
    assert os.path.exists(tmp_path / "b" / "checkpoint.pt") and not os.path.exists(tmp_path / "b" / D.LORA_FILE)
    b = D.train_lora(paths, labels, sd, str(tmp_path / "b"), 5, "cpu")    # continues at step 2
    assert b["finished"] and b["steps"] == 4 and not os.path.exists(tmp_path / "b" / "checkpoint.pt")
    wa, wb = load_file(str(tmp_path / "a" / D.LORA_FILE)), load_file(str(tmp_path / "b" / D.LORA_FILE))
    assert set(wa) == set(wb) and len(wa) > 0
    for k in wa:
        assert torch.allclose(wa[k], wb[k], atol=1e-6), k
    assert any(float(v.abs().max()) > 0 for k, v in wa.items() if "lora_B" in k or "lora.up" in k)   # it learned

    # a deadline in the past: nothing is trained, a checkpoint is left, the caller is told
    c = D.train_lora(paths, labels, sd, str(tmp_path / "c"), 5, "cpu", deadline=1.0)
    assert not c["finished"] and c["steps"] == 0 and os.path.exists(tmp_path / "c" / "checkpoint.pt")


def test_class_balanced_batches_and_per_step_determinism():
    labels = np.array([0] * 90 + [1] * 10)
    by_class = [np.flatnonzero(labels == c) for c in (0, 1)]
    draw = lambda balanced: np.concatenate([D.draw_batch(np.random.default_rng([3, s]), by_class, 100, 4, balanced)
                                            for s in range(500)])
    assert 0.42 < (labels[draw(True)] == 1).mean() < 0.58                # both classes equally often
    assert 0.05 < (labels[draw(False)] == 1).mean() < 0.15               # every image equally often
    assert np.array_equal(draw(True), draw(True))                         # a step always draws the same batch


def test_benchmark_reports_both_speeds_and_the_estimate(fold, sd, tmp_path):
    images, meta, cfg, folds, splits = fold
    paths, labels, _, _ = D.training_fold_images(meta, splits)
    r = D.benchmark(paths[:16], labels[:16], sd, "cpu", str(tmp_path / "bench"), train_steps=4, batches=1)
    assert r["train_steps_per_sec"] > 0 and r["sample_images_per_sec"] > 0
    assert r["train_peak_gb"] is None and r["sample_peak_gb"] is None     # no GPU here
    lora_h, sample_h = D.estimate_hours(7200, D.SDConfig(), train_steps_per_sec=0.5, sample_images_per_sec=0.25)
    assert lora_h == pytest.approx(4000 / 0.5 / 3600) and sample_h == pytest.approx(7200 / 0.25 / 3600)


# ======================================================================= (c) where the synthetic images go
def test_diffusion_sd_images_are_added_to_training_only(tiny, tmp_path, monkeypatch):
    images, meta, cfg, folds, splits = tiny
    rng = np.random.default_rng(0)
    sx = rng.integers(0, 255, size=(9, 32, 32, 3), dtype=np.uint8)
    sy = np.array([0, 0, 0, 1, 3, 3, 6, 6, 6])
    report = {"akiec": dict(train_seconds=2.0, sample_seconds=3.0), "df": dict(train_seconds=2.0, sample_seconds=1.0)}
    seen = {}

    def fake_train_model(model, train_ds, val_ds, cfg_, **kw):
        seen.update(train=train_ds, val=val_ds)
        return model, {}, 0.0
    monkeypatch.setattr(S, "train_model", fake_train_model)
    ctx = S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, str(tmp_path))
    _, _, _, extras = S.fit_full(ctx, "t", "diffusion_sd", (sx, sy, report))

    train = seen["train"]
    assert len(train) == len(splits["train"]) + 9
    assert np.array_equal(train.idx, splits["train"]) and np.array_equal(train.extra_images, sx)
    assert np.array_equal(train.all_labels(), np.concatenate([meta.label.values[splits["train"]], sy]))
    assert extras["synthetic_per_class"] == {"akiec": 3, "bcc": 1, "bkl": 0, "df": 2, "mel": 0, "nv": 0, "vasc": 3}
    assert extras["generator_seconds_fold"] == 8.0
    for ds, name in ((seen["val"], "val"), (ctx.val_ds, "val"), (ctx.test_ds, "test")):
        assert len(ds) == len(splits[name]) and np.array_equal(ds.idx, splits[name])   # real images of the split
        assert len(ds.extra_labels) == 0 and len(ds.extra_images) == 0                 # and no synthetic image
    for name, (m, ds) in ctx.external.items():
        assert len(ds.extra_labels) == 0
    # the baseline of the same fold trains on the training fold alone
    S.fit_full(ctx, "t", "baseline")
    assert len(seen["train"]) == len(splits["train"]) and len(seen["train"].extra_labels) == 0


def test_the_runner_evaluates_diffusion_sd_on_real_validation_and_test_images_only(fold, sd, monkeypatch):
    """S.run for diffusion_sd: predictions exist for exactly the validation and test images of the fold."""
    images, meta, cfg, folds, splits = fold
    x, y, report = D.diffusion_sd_augmentation_for_fold(images, meta, splits, cfg, 0, cfg.cache_dir, sd, compute_quality=False)
    ctx = S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, cfg.out_dir)
    res = S.run(ctx, "diffusion_sd", "t", (x, y, report))
    assert res["probs"].shape == (len(splits["test"]), C) and res["val_probs"].shape == (len(splits["val"]), C)
    assert sum(res["extras"]["synthetic_per_class"].values()) == len(x) > 0
