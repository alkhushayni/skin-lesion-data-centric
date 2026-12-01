"""FixMatch (Sohn et al., 2020): confidence-thresholded pseudo-labels from weakly augmented views,
consistency on strongly augmented views of the same unlabelled images. With a target prior
(condition `fixmatch_da`): distribution alignment as in ReMixMatch (Berthelot et al., ICLR 2020).

Distribution alignment was checked (2026-12-01) against section 3.1.2 and Algorithm 1 of the paper (arXiv
1911.09785) and against the published code, github.com/google-research/remixmatch (libml/layers.py:
PMovingAverage, PData; remixmatch_no_cta.py: guess_label and the post-step update). The same here:
  - q~ = Normalize(q x p(y) / p~(y)) for the prediction q on the weakly augmented unlabelled image, with
    1e-6 added to both terms of the ratio;
  - p~(y): the mean of the unaligned predictions on unlabelled images over the last 128 batches (a buffer of
    128 batch means that starts uniform); a batch is aligned with the buffer of the batches before it and
    enters the buffer afterwards;
  - p(y): the class distribution of the labelled images, not uniform.
Different, and why: (1) p(y) is the class frequencies of the labelled subset, computed once; the published
code uses a given class distribution where it has one and otherwise estimates it from the labels of the
labelled batches (decay 0.999, starting uniform), which converges to the same frequencies. (2) ReMixMatch
sharpens the aligned guess; FixMatch has no sharpening: the confidence threshold and the arg-max are applied
to the aligned probabilities. (3) Only the weak view of an unlabelled image is predicted for the guess, so
only its prediction enters p~(y).
The USB library (microsoft/Semi-supervised-learning) was read for comparison; it differs from the paper (its
ReMixMatch uses an exponential average instead of 128 batches and updates before aligning) and is not followed."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from data import train_transform, IMAGENET_MEAN, IMAGENET_STD
from metrics import compute_metrics
from train import predict, make_loader, make_optimizer, make_scheduler, _autocast


def strong_transform():
    """Weak geometry + RandAugment + cutout (random erasing)."""
    return T.Compose([
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomAffine(degrees=30, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.RandAugment(num_ops=2, magnitude=10),
        T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=1.0, scale=(0.02, 0.15), value=0),
    ])


class UnlabelledPair(Dataset):
    def __init__(self, images, idx):
        self.images, self.idx = images, np.asarray(idx)
        self.weak, self.strong = train_transform(), strong_transform()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.images[self.idx[i]], copy=True)).permute(2, 0, 1)
        return self.weak(x), self.strong(x)


DA_EPS = 1e-6                                         # added to both terms of the ratio (published code)


def align_distribution(probs, model_prior, target_prior):
    """q~ = Normalize(q x p(y) / p~(y)): every row of `probs` (q) times the target class distribution
    p(y), divided by the model's marginal on unlabelled data p~(y), renormalised to sum to 1."""
    q = probs * (target_prior + DA_EPS) / (model_prior + DA_EPS)
    return q / q.sum(1, keepdim=True)


class PredictionAverage:
    """p~(y): mean of the model's class probabilities on the unlabelled images over the last `window`
    batches (128 in ReMixMatch). The buffer holds one batch mean per row and starts uniform, so until
    `window` batches were seen the mean still holds uniform rows (PMovingAverage of the published code)."""

    def __init__(self, n_classes, window, device):
        self.buffer = torch.full((window, n_classes), 1.0 / n_classes, device=device)
        self.i = 0

    def value(self):
        v = self.buffer.mean(0)
        return v / v.sum()

    def update(self, probs):
        self.buffer[self.i % len(self.buffer)] = probs.mean(0)      # replaces the oldest batch
        self.i += 1


class DistributionAlignment:
    """Distribution alignment over one training run. target_prior = p(y), the class distribution of the
    labelled images (never uniform by default, never from unlabelled, validation or test labels).
    Calling it with the predictions of a batch of weakly augmented unlabelled images returns the aligned
    probabilities, computed with p~(y) of the EARLIER batches; the batch enters p~(y) afterwards."""

    def __init__(self, target_prior, window, device):
        target = torch.as_tensor(np.asarray(target_prior), dtype=torch.float32, device=device)
        self.target = target / target.sum()
        self.average = PredictionAverage(len(target), window, device)

    def __call__(self, probs):
        aligned = align_distribution(probs, self.average.value(), self.target)
        self.average.update(probs)                    # the unaligned predictions, after they were aligned
        return aligned


def train_fixmatch(model, labelled_ds, images, unlabelled_idx, val_ds, cfg, tag="", target_prior=None):
    """target_prior: None = plain FixMatch (`fixmatch`); the class prior of the labelled images = FixMatch
    with distribution alignment (`fixmatch_da`): the probabilities of the weak views are aligned to it
    before the confidence threshold is applied."""
    dev = cfg.device
    model.to(dev)
    opt = make_optimizer(model, cfg.lr, cfg)          # same optimiser and schedule shape as train_model
    use_amp = cfg.amp and dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lab = make_loader(labelled_ds, cfg, shuffle=True)
    sched = make_scheduler(opt, len(lab), cfg.fixmatch_epochs, cfg)
    unl = DataLoader(UnlabelledPair(images, unlabelled_idx), batch_size=cfg.batch_size * cfg.fixmatch_mu, shuffle=True,
                     num_workers=cfg.num_workers, drop_last=True, persistent_workers=cfg.num_workers > 0)
    unl_it = iter(unl)
    val_y = val_ds.all_labels()
    hist = dict(epoch=[], loss_l=[], loss_u=[], mask_rate=[], val_macro_f1=[])
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    align = DistributionAlignment(target_prior, cfg.fixmatch_da_window, dev) if target_prior is not None else None
    for ep in range(1, cfg.fixmatch_epochs + 1):
        model.train()
        sl = su = sm = 0.0
        nb = 0
        for x, y in lab:
            try:
                uw, us = next(unl_it)
            except StopIteration:
                unl_it = iter(unl)
                uw, us = next(unl_it)
            x, y, uw, us = (t.to(dev, non_blocking=True) for t in (x, y, uw, us))
            with _autocast(cfg):
                logits = model(torch.cat([x, uw, us]))
            lx, lw, ls = logits.float().split([len(x), len(uw), len(us)])
            loss_l = F.cross_entropy(lx, y)
            probs = torch.softmax(lw.detach(), 1)
            if align is not None:                     # fixmatch_da: threshold and arg-max on the aligned probabilities
                probs = align(probs)
            conf, pl = probs.max(1)
            mask = (conf >= cfg.fixmatch_threshold).float()
            loss_u = (F.cross_entropy(ls, pl, reduction="none") * mask).mean()
            loss = loss_l + cfg.fixmatch_lambda * loss_u
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            sl, su, sm, nb = sl + loss_l.item(), su + loss_u.item(), sm + mask.mean().item(), nb + 1
        vm = compute_metrics(val_y, predict(model, val_ds, cfg))
        for k, v in zip(hist, (ep, sl / nb, su / nb, sm / nb, vm["macro_f1"])):
            hist[k].append(float(v))
        print(f"    {tag} epoch {ep:3d}  loss_l {sl / nb:.4f}  loss_u {su / nb:.4f}  mask {sm / nb:.3f}  "
              f"val_macroF1 {vm['macro_f1']:.4f}", flush=True)
        if vm["macro_f1"] > best + 1e-6:
            best, bad = vm["macro_f1"], 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    hist["best_val_macro_f1"] = best
    return model, hist, time.time() - t0
