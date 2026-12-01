"""Protocol v2 backbones (random weights: no download): shapes, the dropout before the head, PanDerm loading."""
import math

import pytest
import torch
import torch.nn as nn

from config import CLASSES, Config, DEFAULT_BUDGET_MODELS, DEFAULT_MODELS, DEFAULT_STRATEGIES, MODELS
from models import (DISPLAY_NAMES, NormedLinear, build_model, convert_panderm_state_dict, head, require_weights,
                    sincos_2d_position_embedding, use_normed_head)

C = len(CLASSES)


def test_default_lists_are_protocol_v2():
    cfg = Config()
    assert cfg.models == DEFAULT_MODELS == ["efficientnet_b0", "convnext_tiny", "dinov2_vitb14", "panderm"]
    assert cfg.budget_models == DEFAULT_BUDGET_MODELS == ["efficientnet_b0", "dinov2_vitb14", "panderm"]
    assert cfg.strategies == DEFAULT_STRATEGIES
    assert cfg.strategies[:9] == ["baseline", "cwl", "focal", "oversample", "diffusion_sd", "logit_adjusted_loss",
                                  "ldam_drw", "crt", "posthoc_la"]
    for old in ("cnn", "resnet50", "inceptionv3", "mobilenetv2", "vit_b16"):      # code kept, not in the defaults
        assert old in MODELS and old not in cfg.models
    assert "dcgan" not in cfg.strategies and "balanced_softmax" not in cfg.strategies
    assert "diffusion" not in cfg.strategies                                     # replaced by diffusion_sd, code kept
    assert MODELS[:6] == ["cnn", "resnet50", "inceptionv3", "mobilenetv2", "efficientnet_b0", "vit_b16"]
    assert set(DISPLAY_NAMES) == set(MODELS)


def _dropout_before_head(model):
    """The module that feeds the final linear layer inside its nn.Sequential."""
    for mod in model.modules():
        if isinstance(mod, nn.Sequential) and len(mod) >= 2 and mod[-1] is head(model):
            return mod[-2]
    return None


@pytest.mark.parametrize("name", DEFAULT_MODELS)
def test_backbone_has_seven_outputs_and_dropout_before_the_head(name):
    torch.manual_seed(0)
    model = build_model(name, C, pretrained=False)
    drop = _dropout_before_head(model)
    assert isinstance(drop, nn.Dropout) and drop.p == pytest.approx(0.2)
    assert head(model).out_features == C
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        model.train()                                       # random BatchNorm networks give ~0 features in
        for _ in range(3):                                  # inference mode: let the statistics see data first
            model(torch.randn(4, 3, 224, 224))
        model.eval()
        a, b = model(x), model(x)
        assert a.shape == (2, C) and torch.equal(a, b)      # inference is deterministic
        drop.train()                                        # what predict_mc_dropout switches on for BALD
        c, d = model(x), model(x)
    assert not torch.equal(c, d)                            # Monte-Carlo dropout passes differ


@pytest.mark.parametrize("name", DEFAULT_MODELS)
def test_ldam_head_keeps_the_dropout(name):
    model = use_normed_head(build_model(name, C, pretrained=False), 30.0)
    assert isinstance(head(model), NormedLinear) and head(model).out_features == C
    assert isinstance(_dropout_before_head(model), nn.Dropout)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, C) and out.abs().max().item() <= 30.0 + 1e-3    # scale * cosine


def test_dinov2_runs_at_224_px():
    model = build_model("dinov2_vitb14", C, pretrained=False)
    assert tuple(model.patch_embed.grid_size) == (16, 16)       # 224 / 14
    assert model.pos_embed.shape[1] == 1 + 16 * 16


# ---------------------------------------------------------------- PanDerm
def test_sincos_position_embedding_layout():
    pe = sincos_2d_position_embedding(14, 768)
    assert pe.shape == (1, 1 + 196, 768)
    assert torch.count_nonzero(pe[0, 0]) == 0                   # class-token slot
    row, col, k = 3, 5, 7                                       # patch in row 3, column 5; frequency index 7
    omega = 1.0 / (10000 ** (k / 192))
    token = pe[0, 1 + row * 14 + col]
    assert token[k].item() == pytest.approx(math.sin(row * omega), abs=1e-5)
    assert token[192 + k].item() == pytest.approx(math.cos(row * omega), abs=1e-5)
    assert token[384 + k].item() == pytest.approx(math.sin(col * omega), abs=1e-5)
    assert token[576 + k].item() == pytest.approx(math.cos(col * omega), abs=1e-5)


def test_panderm_architecture_and_training_switches():
    cfg = Config()
    model = build_model("panderm", C, pretrained=False, cfg=cfg)
    assert len(model.blocks) == 12 and model.embed_dim == 768 and tuple(model.patch_embed.grid_size) == (14, 14)
    assert model.pos_embed.requires_grad is False              # fixed positions
    assert model.grad_checkpointing is True                    # default: gradient checkpointing on
    assert all(p.requires_grad for n, p in model.named_parameters() if n != "pos_embed")   # full fine-tuning

    cfg.panderm_trainable_blocks = 4                            # the documented fallback for a 16 GB GPU
    model = build_model("panderm", C, pretrained=False, cfg=cfg)
    trainable = {n.split(".")[0] + "." + n.split(".")[1] if n.startswith("blocks.") else n.split(".")[0]
                 for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"blocks.8", "blocks.9", "blocks.10", "blocks.11", "fc_norm", "head"}


@pytest.mark.parametrize("blocks", [0, 4])
def test_panderm_training_step_with_gradient_checkpointing(blocks):
    """Gradient checkpointing must not cut the gradient: full fine-tuning reaches the patch embedding, the
    4-block fallback reaches block 8 and stops there."""
    from train import make_optimizer
    cfg = Config()
    cfg.panderm_trainable_blocks = blocks
    torch.manual_seed(0)
    model = build_model("panderm", C, pretrained=False, cfg=cfg).train()
    assert model.grad_checkpointing is True
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = make_optimizer(model, 1e-3, cfg)
    loss = torch.nn.functional.cross_entropy(model(torch.randn(2, 3, 224, 224)), torch.tensor([0, 3]))
    loss.backward()
    opt.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert "head.1.weight" in changed and "blocks.11.attn.qkv.weight" in changed and "blocks.8.mlp.fc1.weight" in changed
    assert "pos_embed" not in changed
    early = {"patch_embed.proj.weight", "blocks.0.attn.qkv.weight", "blocks.7.mlp.fc2.weight", "cls_token"}
    assert early <= changed if blocks == 0 else not (early & changed)


def test_panderm_network_has_the_tensor_names_of_the_published_encoder():
    """Names read from the model definition in github.com/SiyuanYan1/PanDerm (classification/models/
    modeling_finetune.py); the checkpoint itself could not be downloaded for this test."""
    state = build_model("panderm", C, pretrained=False).state_dict()
    for k, shape in {"cls_token": (1, 1, 768), "pos_embed": (1, 197, 768), "patch_embed.proj.weight": (768, 3, 16, 16),
                     "patch_embed.proj.bias": (768,), "blocks.0.norm1.weight": (768,), "blocks.0.attn.q_bias": (768,),
                     "blocks.0.attn.v_bias": (768,), "blocks.0.attn.qkv.weight": (2304, 768),
                     "blocks.0.attn.proj.weight": (768, 768), "blocks.0.attn.proj.bias": (768,),
                     "blocks.0.gamma_1": (768,), "blocks.0.gamma_2": (768,), "blocks.0.norm2.bias": (768,),
                     "blocks.0.mlp.fc1.weight": (3072, 768), "blocks.0.mlp.fc2.bias": (768,),
                     "blocks.11.attn.relative_position_bias_table": (732, 12), "fc_norm.weight": (768,),
                     "fc_norm.bias": (768,)}.items():
        assert k in state and tuple(state[k].shape) == shape, k
    assert "blocks.0.attn.qkv.bias" not in state               # q and v bias only, as in the published encoder


def _fake_pretraining_checkpoint(source):
    """A checkpoint in the layout of the PanDerm/CAE pre-training code, made from a network of ours."""
    ckpt = {}
    for k, v in source.state_dict().items():
        if k.startswith("head.") or "relative_position" in k or k.endswith("k_bias"):
            continue                                            # not part of a pre-training encoder
        ckpt["encoder." + (k.replace("fc_norm.", "norm.") if k.startswith("fc_norm.") else k)] = v.clone()
    ckpt["decoder.blocks.0.weight"] = torch.zeros(3)
    ckpt["teacher.cls_token"] = torch.zeros(1, 1, 768)
    ckpt["encoder.head.weight"] = torch.zeros(1000, 768)
    return ckpt


def test_panderm_checkpoint_is_mapped_and_loaded(tmp_path):
    torch.manual_seed(1)
    source = build_model("panderm", C, pretrained=False)
    with torch.no_grad():                                       # make every tensor of the source distinctive
        for p in source.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    path = tmp_path / "panderm.pth"
    torch.save({"model": _fake_pretraining_checkpoint(source)}, path)

    converted = convert_panderm_state_dict(torch.load(path, weights_only=True))
    assert not any(k.startswith(("encoder.", "decoder.", "teacher.", "head.", "norm.")) for k in converted)
    assert "fc_norm.weight" in converted and "blocks.11.attn.q_bias" in converted

    cfg = Config()
    cfg.panderm_checkpoint = str(path)
    torch.manual_seed(2)
    model = build_model("panderm", C, pretrained=True, cfg=cfg)
    src, dst = source.state_dict(), model.state_dict()
    compared = 0
    for k in src:
        if k.startswith("head.") or "relative_position" in k or k.endswith("k_bias"):
            continue
        assert torch.equal(src[k], dst[k]), k
        compared += 1
    assert compared > 150                                       # the whole encoder came from the file
    assert model.panderm_report["unexpected"] == []
    assert all("relative_position" in k or k.startswith("head.") or k.endswith("k_bias")
               for k in model.panderm_report["missing"])


def test_panderm_refuses_a_wrong_or_missing_checkpoint(tmp_path):
    cfg = Config()
    cfg.panderm_checkpoint = str(tmp_path / "absent.pth")
    with pytest.raises(FileNotFoundError, match="github.com/SiyuanYan1/PanDerm"):
        build_model("panderm", C, pretrained=True, cfg=cfg)
    with pytest.raises(SystemExit, match="panderm_checkpoint"):          # the runner stops before any training
        require_weights(["efficientnet_b0", "panderm"], cfg)
    require_weights(["efficientnet_b0"], cfg)                            # not needed: no complaint
    require_weights(["panderm"], cfg, pretrained=False)

    source = build_model("panderm", C, pretrained=False)
    partial = {k: v for k, v in _fake_pretraining_checkpoint(source).items() if "blocks.5." not in k}
    cfg.panderm_checkpoint = str(tmp_path / "partial.pth")
    torch.save(partial, cfg.panderm_checkpoint)
    with pytest.raises(RuntimeError, match="does not fit"):     # a block is missing: never a silent random block
        build_model("panderm", C, pretrained=True, cfg=cfg)

    large = {"encoder.cls_token": torch.zeros(1, 1, 1024)}      # e.g. the ViT-L file
    cfg.panderm_checkpoint = str(tmp_path / "large.pth")
    torch.save(large, cfg.panderm_checkpoint)
    with pytest.raises(RuntimeError, match="does not fit"):
        build_model("panderm", C, pretrained=True, cfg=cfg)
