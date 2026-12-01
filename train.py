"""Training (protocol v2: AdamW, weight decay 0.05, 1-epoch linear warm-up then cosine decay, at most
40 epochs, early stopping on validation macro-F1 with patience 8, mixed precision), prediction,
MC-dropout prediction and feature extraction."""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from losses import Criterion, class_weights_from, focal_loss      # noqa: F401  (re-exported for older callers)
from metrics import compute_metrics
from models import head


def make_loader(ds, cfg, shuffle, sampler=None, batch_size=None):
    return DataLoader(ds, batch_size=batch_size or cfg.batch_size, shuffle=shuffle and sampler is None,
                      sampler=sampler, num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"),
                      drop_last=False, persistent_workers=cfg.num_workers > 0)


def _autocast(cfg):
    dev = cfg.device.split(":")[0]
    return torch.autocast(device_type=dev, enabled=cfg.amp and cfg.device.startswith("cuda"))


@torch.no_grad()
def predict(model, ds, cfg):
    model.eval()
    out = []
    for x, _ in make_loader(ds, cfg, shuffle=False):
        with _autocast(cfg):
            logits = model(x.to(cfg.device, non_blocking=True))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 7), np.float32)


@torch.no_grad()
def predict_mc_dropout(model, ds, cfg, T):
    """T stochastic forward passes with dropout active (BatchNorm stays in inference mode)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    out = []
    for x, _ in make_loader(ds, cfg, shuffle=False):
        x = x.to(cfg.device, non_blocking=True)
        ps = []
        for _ in range(T):
            with _autocast(cfg):
                ps.append(torch.softmax(model(x).float(), 1).cpu().numpy())
        out.append(np.stack(ps, 0))                                   # T x B x C
    model.eval()
    return np.concatenate(out, 1)


@torch.no_grad()
def extract_features(model, ds, cfg):
    """Penultimate features = input of the final linear layer."""
    model.eval()
    feats = []
    h = head(model).register_forward_hook(lambda m, i, o: feats.append(i[0].detach().float().cpu()))
    for x, _ in make_loader(ds, cfg, shuffle=False):
        with _autocast(cfg):
            model(x.to(cfg.device, non_blocking=True))
    h.remove()
    return torch.cat(feats).numpy()


def balanced_sampler(labels, seed):
    """Random oversampling: every class is drawn with equal probability (with replacement). The weights
    come from the labels handed in (the training images of the fold)."""
    counts = np.bincount(labels)
    w = 1.0 / counts[labels]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True,
                                 generator=g)


# ---------------------------------------------------------------- optimiser and schedule
def lr_factor(step, steps_per_epoch, max_epochs, warmup_epochs):
    """Multiplier of the learning rate at optimiser step `step` (0-based): linear warm-up over the first
    `warmup_epochs` epochs (the last warm-up step reaches 1), then cosine decay that would reach 0 after
    the last step of epoch `max_epochs`."""
    warm, total = warmup_epochs * steps_per_epoch, max_epochs * steps_per_epoch
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def make_optimizer(model, lr, cfg):
    """AdamW over the parameters that are trained (requires_grad), weight decay on all of them."""
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay)


def make_scheduler(opt, steps_per_epoch, max_epochs, cfg):
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, max(1, steps_per_epoch), max_epochs, cfg.warmup_epochs))


def train_model(model, train_ds, val_ds, cfg, class_weights=None, max_epochs=None, patience=None, tag="",
                loss="ce", sampler=None, criterion=None, lr=None, head_only=False):
    """Train; keep the epoch with the best validation macro-F1. Returns (model, history, seconds).

    criterion: a losses.Criterion (default: cross-entropy or focal loss, with `class_weights` if given).
    lr: default cfg.lr (the learning rate selected for the backbone).
    head_only: classifier re-training; the network stays in inference mode (fixed BatchNorm statistics, no
    dropout), so the features are frozen, and only parameters with requires_grad are updated.
    """
    dev = cfg.device
    max_epochs = max_epochs or cfg.max_epochs
    patience = patience or cfg.patience
    model.to(dev)
    if criterion is None:
        criterion = Criterion(loss, None, 0, cfg, dev, max_epochs, class_weights=class_weights)
    opt = make_optimizer(model, cfg.lr if lr is None else lr, cfg)
    use_amp = cfg.amp and dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = make_loader(train_ds, cfg, shuffle=True, sampler=sampler)
    sched = make_scheduler(opt, len(loader), max_epochs, cfg)
    val_y = val_ds.all_labels()

    hist = dict(epoch=[], train_loss=[], train_acc=[], val_loss=[], val_acc=[], val_macro_f1=[], lr=[])
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    for ep in range(1, max_epochs + 1):
        model.eval() if head_only else model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with _autocast(cfg):
                logits = model(x)
            l = criterion(logits, y, ep)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += l.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        vp = predict(model, val_ds, cfg)
        vm = compute_metrics(val_y, vp)
        vloss = float(F.nll_loss(torch.log(torch.tensor(vp).clamp_min(1e-12)), torch.tensor(val_y)).item())
        row = dict(epoch=ep, train_loss=tot / n, train_acc=correct / n, val_loss=vloss, val_acc=vm["accuracy"],
                   val_macro_f1=vm["macro_f1"], lr=opt.param_groups[0]["lr"])
        for k, v in row.items():
            hist[k].append(float(v))
        print(f"    {tag} epoch {ep:3d}  loss {tot / n:.4f}  acc {correct / n:.4f}  "
              f"val_loss {vloss:.4f}  val_acc {vm['accuracy']:.4f}  val_macroF1 {vm['macro_f1']:.4f}", flush=True)
        if vm["macro_f1"] > best + 1e-6:
            best, bad = vm["macro_f1"], 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        if ep < criterion.min_epochs:
            bad = 0                              # LDAM-DRW: the patience count starts with the re-weighting
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    hist["best_val_macro_f1"] = best
    hist["best_epoch"] = int(hist["epoch"][int(np.argmax(hist["val_macro_f1"]))])
    return model, hist, time.time() - t0
