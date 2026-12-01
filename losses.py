"""Class statistics and losses of the full-label conditions.

Every statistic here is computed from the labels handed in, and callers hand in the labels of the
images a model is trained on in one fold: never validation or test labels. A class without a training
image is counted as one image, so no prior is zero.
"""
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- class statistics (training fold only)
def class_counts(labels, n_classes):
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    return counts


def class_priors(labels, n_classes):
    counts = class_counts(labels, n_classes)
    return counts / counts.sum()


def class_weights_from(labels, n_classes):
    """Class-weighted loss: w_c = N / (C * n_c)."""
    return len(labels) / (n_classes * class_counts(labels, n_classes))


def effective_number_weights(counts, beta):
    """Deferred re-weighting (Cui et al. 2019): w_c proportional to (1 - beta) / (1 - beta^n_c), mean 1."""
    counts = np.asarray(counts, dtype=float)
    w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    return w / w.sum() * len(counts)


def ldam_margins(counts, max_margin):
    """LDAM (Cao et al. 2019): margin_c proportional to n_c^(-1/4), the rarest class gets max_margin."""
    m = 1.0 / np.power(np.asarray(counts, dtype=float), 0.25)
    return m * (max_margin / m.max())


# ---------------------------------------------------------------- losses
def focal_loss(logits, y, gamma, weight=None):
    logp = F.log_softmax(logits.float(), 1)
    logpt = logp.gather(1, y[:, None]).squeeze(1)
    loss = -((1 - logpt.exp()) ** gamma) * logpt
    if weight is not None:
        loss = loss * weight[y]
    return loss.mean()


def logit_adjusted_loss(logits, y, log_prior, tau=1.0):
    """Menon et al. 2021: cross-entropy of logits + tau * log(prior). Inference uses the raw logits."""
    return F.cross_entropy(logits.float() + tau * log_prior, y)


def balanced_softmax_loss(logits, y, log_counts):
    """Ren et al. 2020: cross-entropy of logits + log(n_c). Equal to logit_adjusted_loss with tau = 1."""
    return F.cross_entropy(logits.float() + log_counts, y)


def ldam_loss(logits, y, margins, scale, weight=None):
    """`logits` come from a normalised output layer and already carry `scale` (scale * cosine); the
    margin of the true class is subtracted on the cosine, i.e. scale * margin on the logit."""
    z = logits.float().clone()
    rows = torch.arange(len(y), device=y.device)
    z[rows, y] = z[rows, y] - scale * margins[y]
    return F.cross_entropy(z, y, weight=weight)


def posthoc_logit_adjust(probs, prior, tau=1.0):
    """Post-hoc logit adjustment of saved probabilities: p'_c proportional to p_c / prior_c^tau."""
    z = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, None)) - tau * np.log(np.asarray(prior, float))
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def drw_start_epoch(max_epochs, fraction):
    """First epoch (1-based) with deferred re-weighting: epochs after `fraction` of max_epochs."""
    return int(np.floor(fraction * max_epochs + 1e-9)) + 1


class Criterion:
    """loss = criterion(logits, y, epoch). Built from the training labels of one fold.

    kind: ce | focal | logit_adjusted | balanced_softmax | ldam_drw. `class_weights` (ce, focal) are
    passed in by the caller, who computes them from the same training labels.
    """

    def __init__(self, kind, train_labels, n_classes, cfg, device, max_epochs, class_weights=None):
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.kind, self.cfg = kind, cfg
        self.min_epochs = 0                      # early stopping does not count patience before this epoch
        self.weight = None if class_weights is None else t(class_weights)
        self.info = {}
        if kind in ("ce", "focal"):
            if kind == "focal":
                self.info["gamma"] = float(cfg.focal_gamma)
            return
        counts = class_counts(train_labels, n_classes)
        self.info["class_counts"] = [float(c) for c in counts]
        self.info["class_priors"] = [float(p) for p in counts / counts.sum()]
        if kind == "logit_adjusted":
            self.log_prior = t(np.log(counts / counts.sum()))
            self.info["tau"] = float(cfg.la_tau)
        elif kind == "balanced_softmax":
            self.log_counts = t(np.log(counts))
        elif kind == "ldam_drw":
            margins = ldam_margins(counts, cfg.ldam_max_margin)
            drw = effective_number_weights(counts, cfg.drw_beta)
            self.margins, self.drw_weight = t(margins), t(drw)
            self.drw_from = drw_start_epoch(max_epochs, cfg.drw_start_fraction)
            self.min_epochs = self.drw_from
            self.info.update(margins=[float(m) for m in margins], drw_weights=[float(w) for w in drw],
                             drw_from_epoch=int(self.drw_from), scale=float(cfg.ldam_scale),
                             max_margin=float(cfg.ldam_max_margin))
        else:
            raise ValueError(f"unknown loss {kind}")

    def __call__(self, logits, y, epoch=1):
        k = self.kind
        if k == "ce":
            return F.cross_entropy(logits.float(), y, weight=self.weight)
        if k == "focal":
            return focal_loss(logits, y, self.cfg.focal_gamma, self.weight)
        if k == "logit_adjusted":
            return logit_adjusted_loss(logits, y, self.log_prior, self.cfg.la_tau)
        if k == "balanced_softmax":
            return balanced_softmax_loss(logits, y, self.log_counts)
        w = self.drw_weight if epoch >= self.drw_from else None
        return ldam_loss(logits, y, self.margins, self.cfg.ldam_scale, w)
