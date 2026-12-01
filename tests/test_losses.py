"""Every loss and class statistic against a small example computed by hand (plain math, no torch)."""
import math

import numpy as np
import pytest
import torch

from config import Config
from losses import (Criterion, balanced_softmax_loss, class_counts, class_priors, class_weights_from,
                    drw_start_epoch, effective_number_weights, focal_loss, ldam_loss, ldam_margins,
                    logit_adjusted_loss, posthoc_logit_adjust)
from models import NormedLinear
from train import lr_factor, make_optimizer

T = lambda a: torch.tensor(a, dtype=torch.float32)
Y = lambda a: torch.tensor(a, dtype=torch.long)
softplus = lambda d: math.log(1 + math.exp(d))            # two-class cross-entropy: log(1 + e^(other - true))


def test_class_statistics():
    labels = [0, 0, 0, 1]                                  # class 2 has no image: counted as one
    assert class_counts(labels, 3).tolist() == [3, 1, 1]
    assert class_priors(labels, 3) == pytest.approx([0.6, 0.2, 0.2])
    assert class_weights_from(labels, 3) == pytest.approx([4 / 9, 4 / 3, 4 / 3])      # N / (C n_c)


def test_class_weighted_cross_entropy():
    cfg = Config()
    crit = Criterion("ce", None, 0, cfg, "cpu", 40, class_weights=[1.0, 3.0])
    ce0, ce1 = softplus(0 - 2), softplus(0 - 1)            # samples: logits (2, 0) class 0; (0, 1) class 1
    expected = (1 * ce0 + 3 * ce1) / (1 + 3)               # weighted mean, weights of the true classes
    assert crit(T([[2, 0], [0, 1]]), Y([0, 1])).item() == pytest.approx(expected, abs=1e-6)
    plain = Criterion("ce", None, 0, cfg, "cpu", 40)
    assert plain(T([[2, 0], [0, 1]]), Y([0, 1])).item() == pytest.approx((ce0 + ce1) / 2, abs=1e-6)


def test_focal_loss():
    # p_true = 0.5: (1 - 0.5)^gamma * ln 2
    assert focal_loss(T([[0, 0]]), Y([0]), 2.0).item() == pytest.approx(0.25 * math.log(2), abs=1e-6)
    assert focal_loss(T([[0, 0]]), Y([0]), 1.0).item() == pytest.approx(0.5 * math.log(2), abs=1e-6)
    # p_true = 0.8 (logit gap ln 4) and 0.5, gamma 2, mean of the two
    expected = (0.2 ** 2 * -math.log(0.8) + 0.5 ** 2 * -math.log(0.5)) / 2
    got = focal_loss(T([[math.log(4), 0], [0, 0]]), Y([0, 1]), 2.0).item()
    assert got == pytest.approx(expected, abs=1e-6)
    # gamma 0 is cross-entropy
    assert focal_loss(T([[2, 0]]), Y([0]), 0.0).item() == pytest.approx(softplus(-2), abs=1e-6)


def test_logit_adjusted_loss():
    log_prior = T(np.log([0.75, 0.25]))
    # equal logits: the adjusted softmax is the prior itself
    assert logit_adjusted_loss(T([[0, 0]]), Y([1]), log_prior, 1.0).item() == pytest.approx(-math.log(0.25), abs=1e-6)
    assert logit_adjusted_loss(T([[0, 0]]), Y([0]), log_prior, 1.0).item() == pytest.approx(-math.log(0.75), abs=1e-6)
    # tau = 2: proportional to 0.75^2 : 0.25^2 = 0.9 : 0.1
    assert logit_adjusted_loss(T([[0, 0]]), Y([1]), log_prior, 2.0).item() == pytest.approx(-math.log(0.1), abs=1e-6)
    # logits (1, 0), class 1: e^1 * 0.75 against e^0 * 0.25
    expected = -math.log(0.25 / (0.75 * math.e + 0.25))
    assert logit_adjusted_loss(T([[1, 0]]), Y([1]), log_prior, 1.0).item() == pytest.approx(expected, abs=1e-6)


def test_balanced_softmax_loss_and_its_identity_with_logit_adjustment():
    log_counts = T(np.log([3.0, 1.0]))
    assert balanced_softmax_loss(T([[0, 0]]), Y([1]), log_counts).item() == pytest.approx(-math.log(1 / 4), abs=1e-6)
    expected = -math.log(1 / (3 * math.e + 1))             # logits (1, 0), class 1: 1 e^0 against 3 e^1
    assert balanced_softmax_loss(T([[1, 0]]), Y([1]), log_counts).item() == pytest.approx(expected, abs=1e-6)
    # the reason balanced_softmax is not a protocol-v2 condition: it equals the logit-adjusted loss at tau = 1
    g = torch.Generator().manual_seed(0)
    logits, y = torch.randn(32, 7, generator=g), torch.randint(0, 7, (32,), generator=g)
    counts = np.array([327, 514, 1099, 115, 1113, 6705, 142], float)
    a = balanced_softmax_loss(logits, y, T(np.log(counts)))
    b = logit_adjusted_loss(logits, y, T(np.log(counts / counts.sum())), 1.0)
    assert a.item() == pytest.approx(b.item(), abs=1e-5)


def test_ldam_margins_and_loss():
    margins = ldam_margins([16, 1], 0.5)                   # n^(-1/4) = 0.5, 1 -> scaled so the largest is 0.5
    assert margins == pytest.approx([0.25, 0.5])
    scale = 2.0
    logits, y = T([[3, 0], [0, 1]]), Y([0, 1])             # logits already carry the scale
    ce0 = softplus(0 - (3 - scale * 0.25))                 # true logit 3 -> 2.5
    ce1 = softplus(0 - (1 - scale * 0.5))                  # true logit 1 -> 0
    assert ldam_loss(logits, y, T(margins), scale).item() == pytest.approx((ce0 + ce1) / 2, abs=1e-6)
    w = [1.2, 0.8]
    got = ldam_loss(logits, y, T(margins), scale, weight=T(w)).item()
    assert got == pytest.approx((1.2 * ce0 + 0.8 * ce1) / 2.0, abs=1e-6)
    assert logits.tolist() == [[3, 0], [0, 1]]             # the caller's logits are not changed


def test_effective_number_weights_and_drw_start():
    # beta 0.5, counts 1 and 2: 0.5/0.5 = 1 and 0.5/0.75 = 2/3, scaled to mean 1
    assert effective_number_weights([1, 2], 0.5) == pytest.approx([1.2, 0.8])
    assert drw_start_epoch(40, 0.6) == 25                  # 60 % of 40 epochs are 24 plain epochs
    assert drw_start_epoch(10, 0.6) == 7
    assert drw_start_epoch(5, 0.6) == 4


def test_ldam_drw_criterion_reweights_from_60_percent_only():
    cfg = Config()
    cfg.ldam_max_margin, cfg.ldam_scale, cfg.drw_beta = 0.5, 2.0, 0.5
    labels = [0] * 16 + [1]                                # counts 16 and 1, as above
    crit = Criterion("ldam_drw", labels, 2, cfg, "cpu", max_epochs=40)
    assert crit.drw_from == 25 and crit.min_epochs == 25
    logits, y = T([[3, 0], [0, 1]]), Y([0, 1])
    ce0, ce1 = softplus(-2.5), softplus(0)
    assert crit(logits, y, 24).item() == pytest.approx((ce0 + ce1) / 2, abs=1e-6)
    w0, w1 = 0.5 / (1 - 0.5 ** 16), 0.5 / (1 - 0.5)        # effective-number weights before scaling
    expected = (w0 * ce0 + w1 * ce1) / (w0 + w1)           # the common scale cancels in the weighted mean
    assert crit(logits, y, 25).item() == pytest.approx(expected, abs=1e-6)
    assert crit.info["class_priors"] == pytest.approx([16 / 17, 1 / 17])


def test_criterion_logit_adjusted_uses_the_priors_of_the_labels_it_is_given():
    cfg = Config()
    crit = Criterion("logit_adjusted", [0, 0, 0, 1], 2, cfg, "cpu", 40)
    assert crit.info["class_priors"] == pytest.approx([0.75, 0.25])
    assert crit(T([[0, 0]]), Y([1])).item() == pytest.approx(-math.log(0.25), abs=1e-6)
    bs = Criterion("balanced_softmax", [0, 0, 0, 1], 2, cfg, "cpu", 40)
    assert bs(T([[0, 0]]), Y([1])).item() == pytest.approx(-math.log(0.25), abs=1e-6)


def test_posthoc_logit_adjustment():
    out = posthoc_logit_adjust([[0.5, 0.5]], [0.75, 0.25])          # 0.5/0.75 : 0.5/0.25 = 1 : 3
    assert out[0] == pytest.approx([0.25, 0.75])
    out = posthoc_logit_adjust([[0.9, 0.1]], [0.75, 0.25])          # 1.2 : 0.4
    assert out[0] == pytest.approx([0.75, 0.25])
    out = posthoc_logit_adjust([[0.9, 0.1]], [0.75, 0.25], tau=2)   # 1.6 : 1.6
    assert out[0] == pytest.approx([0.5, 0.5])
    p = np.array([[0.7, 0.2, 0.1], [0.0, 1.0, 0.0]])
    assert posthoc_logit_adjust(p, [0.5, 0.3, 0.2], tau=0)[0] == pytest.approx(p[0])
    assert posthoc_logit_adjust(p, [0.5, 0.3, 0.2]).sum(1) == pytest.approx([1, 1])


def test_normed_linear_is_scale_times_cosine():
    layer = NormedLinear(2, 2, scale=30.0)
    with torch.no_grad():
        layer.weight.copy_(T([[1, 0], [0, 2]]))
    assert layer(T([[3, 4]]))[0].tolist() == pytest.approx([30 * 0.6, 30 * 0.8], abs=1e-4)
    assert layer.bias is None


def test_learning_rate_schedule_and_optimizer():
    f = lambda s: lr_factor(s, steps_per_epoch=4, max_epochs=3, warmup_epochs=1)
    assert [f(s) for s in range(4)] == pytest.approx([0.25, 0.5, 0.75, 1.0])     # linear warm-up, one epoch
    assert f(4) == pytest.approx(1.0)                                            # cosine starts at the full rate
    assert f(8) == pytest.approx(0.5)                                            # half-way
    assert f(11) == pytest.approx(0.5 * (1 + math.cos(math.pi * 7 / 8)))        # last step: close to 0
    assert all(f(s) >= f(s + 1) for s in range(4, 11))
    cfg = Config()
    assert (cfg.max_epochs, cfg.patience, cfg.warmup_epochs, cfg.weight_decay, cfg.batch_size, cfg.amp) == \
        (40, 8, 1, 0.05, 16, True)
    opt = make_optimizer(torch.nn.Linear(2, 2), 3e-5, cfg)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.defaults["weight_decay"] == 0.05 and opt.defaults["lr"] == 3e-5
