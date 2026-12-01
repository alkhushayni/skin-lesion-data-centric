"""Architectures.

Protocol v2 backbones: EfficientNet-B0 and ConvNeXt-Tiny (torchvision, ImageNet-1k), DINOv2 ViT-B/14
(timm, 224 px) and PanDerm_Base ViT-B/16 (checkpoint of github.com/SiyuanYan1/PanDerm).
Kept from protocol v1, not in the defaults: baseline CNN, ResNet50, InceptionV3, MobileNetV2, ViT-B/16.

Every network has a dropout layer directly before its 7-class output layer (needed for BALD
Monte-Carlo dropout); `head(model)` returns that final linear layer (its input is the feature vector
used by core-set selection and frozen by classifier re-training).
"""
import math
import os
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

DINOV2_TIMM_NAME = "vit_base_patch14_dinov2.lvd142m"
PANDERM_URL = "https://github.com/SiyuanYan1/PanDerm"
PANDERM_FILE = "panderm_bb_data6_checkpoint-499.pth"


class SimpleCNN(nn.Module):
    """Baseline CNN: three convolutional blocks followed by fully connected layers."""

    def __init__(self, num_classes):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(7))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 7 * 7, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class NormedLinear(nn.Linear):
    """Output layer of LDAM: scale * cosine(feature, class weight), no bias. The scale is part of the
    layer, so training, validation and test all see the same logits."""

    def __init__(self, in_features, out_features, scale):
        super().__init__(in_features, out_features, bias=False)
        self.scale = float(scale)

    def forward(self, x):
        return self.scale * F.linear(F.normalize(x.float(), dim=1), F.normalize(self.weight.float(), dim=1))


def _drop_head(in_features, num_classes, p):
    return nn.Sequential(nn.Dropout(p), nn.Linear(in_features, num_classes))


# ---------------------------------------------------------------- PanDerm
def sincos_2d_position_embedding(grid, dim, temperature=10000.0):
    """Fixed 2-D sine-cosine position embedding with a zero class-token slot, shape (1, 1 + grid*grid, dim).
    Patches are in row-major order; the first half of the channels encodes the row, the second the column
    (the layout PanDerm was pre-trained with)."""
    assert dim % 4 == 0
    omega = 1.0 / (temperature ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    rows = torch.arange(grid, dtype=torch.float32).repeat_interleave(grid)      # row index of every patch
    cols = torch.arange(grid, dtype=torch.float32).repeat(grid)                 # column index of every patch
    r, c = rows[:, None] * omega[None, :], cols[:, None] * omega[None, :]
    emb = torch.cat([torch.sin(r), torch.cos(r), torch.sin(c), torch.cos(c)], dim=1)
    return torch.cat([torch.zeros(1, dim), emb], dim=0)[None]


def convert_panderm_state_dict(state):
    """Map a PanDerm pre-training checkpoint to the fine-tuning network, following the published
    fine-tuning recipe: unwrap 'model' / 'module' / 'state_dict', strip the 'encoder.' prefix, drop the
    decoder and teacher of the pre-training task and any old head, use the encoder's final norm as the
    norm after mean pooling ('norm.' -> 'fc_norm.'), expand a shared relative position bias to every block."""
    for key in ("model", "module", "state_dict"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    has_encoder = any(k.startswith("encoder.") for k in state)
    out = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            k = k[len("encoder."):]
        elif has_encoder:
            continue                                  # a checkpoint with an encoder: everything else is not the encoder
        if k.startswith(("decoder.", "teacher.", "head.")) or "relative_position_index" in k:
            continue
        if k.startswith("norm."):
            k = "fc_norm." + k[len("norm."):]
        out[k] = v
    shared = out.pop("rel_pos_bias.relative_position_bias_table", None)
    if shared is not None:
        for i in sorted({int(k.split(".")[1]) for k in out if k.startswith("blocks.")}):
            out[f"blocks.{i}.attn.relative_position_bias_table"] = shared.clone()
    return out


def panderm_missing_message(path):
    return (f"PanDerm checkpoint not found: {path}. Download '{PANDERM_FILE}' (PanDerm_Base, ViT-B/16) from the "
            f"table in {PANDERM_URL} and pass its location with --set panderm_checkpoint=<path>. The weights are "
            f"released under CC-BY-NC-ND 4.0 (non-commercial research) and are not part of this repository.")


def require_weights(model_names, cfg, pretrained=True):
    """Stop before any training if a backbone of this run needs a file that is not there."""
    if pretrained and "panderm" in model_names and not os.path.exists(cfg.panderm_checkpoint):
        raise SystemExit(panderm_missing_message(cfg.panderm_checkpoint))


def load_panderm_weights(model, path):
    """Load the PanDerm_Base encoder into `model`; returns a report. Stops if the checkpoint does not
    fit the network, so a wrong file can never end as a silently random backbone."""
    if not os.path.exists(path):
        raise FileNotFoundError(panderm_missing_message(path))
    state = convert_panderm_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    own = model.state_dict()
    wrong = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    if wrong:
        raise RuntimeError(f"PanDerm checkpoint does not fit the ViT-B/16 network (shape of {wrong[:5]}). "
                           f"Is {path} the PanDerm_Base file '{PANDERM_FILE}'?")
    missing, unexpected = model.load_state_dict(state, strict=False)
    # allowed to be absent from a pre-training checkpoint: the new head, tables that start at zero, fixed buffers
    allowed = ("head.", "relative_position_bias_table", "relative_position_index", "k_bias", "pos_embed")
    bad = [k for k in missing if not any(a in k for a in allowed)]
    if bad:
        raise RuntimeError(f"PanDerm checkpoint does not fit the network: {len(bad)} backbone tensors are not in "
                           f"{path}, e.g. {bad[:8]}; tensors of the file that the network does not have: "
                           f"{list(unexpected)[:8]} ({len(unexpected)} in all).")
    report = dict(loaded=len(state) - len(unexpected), missing=sorted(missing), unexpected=sorted(unexpected))
    print(f"PanDerm: {report['loaded']} tensors loaded from {path}; not in the file (kept at their initial "
          f"value): {report['missing']}; in the file but not used: {report['unexpected']}", flush=True)
    return report


def build_panderm(num_classes, pretrained, cfg=None):
    """PanDerm_Base: a BEiT/CAE-style ViT-B/16 (q/v bias, layer scale 0.1, fixed sine-cosine positions,
    per-block relative position bias, mean pooling + norm), built with timm's implementation of that
    architecture. No file of the PanDerm repository is copied."""
    from timm.models.beit import Beit
    m = Beit(img_size=224, patch_size=16, num_classes=0, global_pool="avg", embed_dim=768, depth=12, num_heads=12,
             qkv_bias=True, mlp_ratio=4.0, init_values=0.1, use_abs_pos_emb=True, use_rel_pos_bias=True,
             norm_layer=partial(nn.LayerNorm, eps=1e-6))
    with torch.no_grad():
        m.pos_embed.copy_(sincos_2d_position_embedding(14, 768))
    m.pos_embed.requires_grad_(False)                       # fixed, as in pre-training
    report = None
    if pretrained:
        report = load_panderm_weights(m, cfg.panderm_checkpoint if cfg is not None else
                                      os.path.join("weights", PANDERM_FILE))
    m.head = _drop_head(768, num_classes, cfg.head_dropout if cfg is not None else 0.2)
    blocks = cfg.panderm_trainable_blocks if cfg is not None else 0
    if blocks > 0:                                          # README 3.1: only if full fine-tuning does not fit the GPU
        for p in m.parameters():
            p.requires_grad_(False)
        for part in (*m.blocks[-blocks:], m.fc_norm, m.head):
            for p in part.parameters():
                p.requires_grad_(True)
    m.set_grad_checkpointing(bool(cfg.panderm_grad_checkpointing) if cfg is not None else True)
    m.panderm_report = report
    return m


# ---------------------------------------------------------------- factory
def build_model(name, num_classes, pretrained=True, cfg=None):
    """`cfg` (optional) supplies head_dropout, image_size and the PanDerm settings."""
    W = lambda w: w if pretrained else None
    p = cfg.head_dropout if cfg is not None else 0.2
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet50":
        m = tvm.resnet50(weights=W(tvm.ResNet50_Weights.IMAGENET1K_V1))
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, num_classes))
        return m
    if name == "inceptionv3":
        m = tvm.inception_v3(weights=W(tvm.Inception_V3_Weights.IMAGENET1K_V1), aux_logits=True,
                             init_weights=not pretrained)
        m.aux_logits, m.AuxLogits = False, None          # single head; has its own dropout before fc
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "mobilenetv2":
        m = tvm.mobilenet_v2(weights=W(tvm.MobileNet_V2_Weights.IMAGENET1K_V1))
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=W(tvm.EfficientNet_B0_Weights.IMAGENET1K_V1))
        m.classifier = _drop_head(m.classifier[1].in_features, num_classes, p)
        return m
    if name == "vit_b16":
        m = tvm.vit_b_16(weights=W(tvm.ViT_B_16_Weights.IMAGENET1K_V1))
        m.heads.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.heads.head.in_features, num_classes))
        return m
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=W(tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1))
        m.classifier[2] = _drop_head(m.classifier[2].in_features, num_classes, p)     # after LayerNorm2d, Flatten
        return m
    if name == "dinov2_vitb14":
        import timm
        size = cfg.image_size if cfg is not None else 224
        m = timm.create_model(DINOV2_TIMM_NAME, pretrained=pretrained, num_classes=0, img_size=size)
        m.head = _drop_head(m.num_features, num_classes, p)                           # on the class token
        return m
    if name == "panderm":
        return build_panderm(num_classes, pretrained, cfg)
    raise ValueError(f"unknown model {name}")


def _last_linear(model):
    name = None
    for n, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            name = n
    return name


def head(model):
    """The final linear layer (its input is the penultimate feature vector)."""
    return model.get_submodule(_last_linear(model))


def use_normed_head(model, scale):
    """Replace the final linear layer by a NormedLinear of the same size (LDAM); the dropout before it stays."""
    name = _last_linear(model)
    old = model.get_submodule(name)
    parent = model.get_submodule(name.rpartition(".")[0]) if "." in name else model
    setattr(parent, name.rpartition(".")[2], NormedLinear(old.in_features, old.out_features, scale))
    return model


def freeze_all_but_head(model):
    """Classifier re-training: only the final linear layer keeps requires_grad."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in head(model).parameters():
        p.requires_grad_(True)
    return model


def reset_head(model):
    """Re-initialise the final linear layer (PyTorch default initialisation)."""
    h = head(model)
    nn.init.kaiming_uniform_(h.weight, a=math.sqrt(5))
    if h.bias is not None:
        bound = 1 / math.sqrt(h.in_features)
        nn.init.uniform_(h.bias, -bound, bound)
    return model


DISPLAY_NAMES = {"cnn": "Baseline CNN", "resnet50": "ResNet50", "inceptionv3": "InceptionV3",
                 "mobilenetv2": "MobileNetV2", "efficientnet_b0": "EfficientNet-B0", "vit_b16": "ViT-B/16",
                 "convnext_tiny": "ConvNeXt-Tiny", "dinov2_vitb14": "DINOv2 ViT-B/14", "panderm": "PanDerm ViT-B/16"}
