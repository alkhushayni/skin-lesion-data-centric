"""Classifier re-training (cRT) changes the output layer and nothing else."""
import copy

import pytest
import torch

import strategies as S
from config import CLASSES, DEFAULT_MODELS
from models import build_model, freeze_all_but_head, head


def test_crt_does_not_update_backbone_weights(tiny, tmp_path):
    images, meta, cfg, folds, splits = tiny
    ctx = S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, str(tmp_path))

    S.run_full(ctx, "baseline", "baseline")                 # trains one epoch and keeps the weights for cRT
    baseline = torch.load(ctx.state_path("baseline"), map_location="cpu")

    model, hist, _, retrained = S.fit_crt(ctx, "crt")
    after = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    assert retrained is False                               # cRT started from the saved baseline, not a new one
    assert len(hist["epoch"]) == cfg.crt_epochs             # no early stop inside the re-training epochs

    head_keys = {k for k in after if k.startswith("classifier.4.")}       # SimpleCNN: the final nn.Linear
    assert head_keys == {"classifier.4.weight", "classifier.4.bias"}
    backbone_keys = set(after) - head_keys
    assert any("running_mean" in k for k in backbone_keys)  # BatchNorm statistics are part of the comparison
    for k in backbone_keys:
        assert torch.equal(after[k], baseline[k]), f"cRT changed {k}"
    for k in head_keys:
        assert not torch.equal(after[k], baseline[k]), f"cRT did not train {k}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == head_keys


def test_crt_optimizer_holds_the_output_layer_only(tiny, tmp_path):
    images, meta, cfg, folds, splits = tiny
    from train import make_optimizer
    model = freeze_all_but_head(build_model("cnn", len(CLASSES), False))
    opt = make_optimizer(model, cfg.crt_lr, cfg)
    params = [p for g in opt.param_groups for p in g["params"]]
    assert len(params) == 2 and all(any(p is q for q in head(model).parameters()) for p in params)


def test_head_only_training_keeps_a_frozen_network_in_inference_mode(tiny, tmp_path):
    """The step that makes cRT safe: even with weight decay and BatchNorm, a frozen backbone is bit-identical."""
    images, meta, cfg, folds, splits = tiny
    from train import train_model
    ctx = S.FoldContext(images, meta, splits, cfg, 0, "cnn", False, str(tmp_path))
    model = freeze_all_but_head(ctx.new_model())
    before = copy.deepcopy(model.state_dict())
    model, _, _ = train_model(model, ctx.train_set(splits["train"]), ctx.val_ds, cfg, max_epochs=1, head_only=True,
                              lr=1e-2)
    for k, v in model.state_dict().items():
        if not k.startswith("classifier.4."):
            assert torch.equal(v.cpu(), before[k]), k


@pytest.mark.parametrize("name", DEFAULT_MODELS)
def test_freezing_leaves_only_the_final_linear_layer_trainable(name):
    model = freeze_all_but_head(build_model(name, len(CLASSES), pretrained=False))
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert [tuple(p.shape) for p in trainable] == [tuple(p.shape) for p in head(model).parameters()]
    assert head(model).out_features == len(CLASSES)
