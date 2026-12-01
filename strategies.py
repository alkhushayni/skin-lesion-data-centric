"""All experimental conditions.

Full-label regime (all labelled training images). Every class prior, weight, margin and sampling weight
is computed from the labels of the training images of the fold (ctx.s["train"]) and nothing else:
  baseline             standard cross-entropy
  cwl                  class-weighted cross-entropy, w_c = N / (C n_c)
  focal                focal loss (gamma selected on validation, fold 0)
  oversample           random oversampling (class-balanced sampling with replacement)
  diffusion_sd         + synthetic minority images from Stable Diffusion 1.5 with a LoRA trained on the training
                       fold (diffusion_sd.py); the synthetic images enter the training set only
  logit_adjusted_loss  logit-adjusted cross-entropy (Menon et al. 2021), tau = 1
  ldam_drw             LDAM loss on a normalised output layer + deferred re-weighting from 60 % of max_epochs
  crt                  classifier re-training: frozen features of the trained baseline, new output layer,
                       10 epochs with class-balanced sampling
  posthoc_la           post-hoc logit adjustment of the saved baseline probabilities (no training)
 kept in the code, not part of protocol v2:
  dcgan                + synthetic minority images from one DCGAN per minority class
  diffusion            + synthetic minority images from one class-conditional DDPM per fold, trained from
                       scratch (diffusion.py); replaced by diffusion_sd
  balanced_softmax     balanced softmax (Ren et al. 2020); the same loss as logit_adjusted_loss with tau = 1
Label-budget regime (ANALYSIS_PLAN.md, Deviation 2): every condition is run at each budget of
cfg.label_budget (10 %, 25 %, 50 % of the training fold labelled; whole lesions drawn per class, data.py):
  sup          supervised on the labelled subset of the budget          (reference for the semi-supervised ones)
  selftrain    iterative pseudo-labelling of the other training images, starting from sup of the same budget
  fixmatch_da  FixMatch with distribution alignment (ReMixMatch) on the same labelled / unlabelled split
  random       random queries from half the budget (at least 5 % of the training fold) up to the budget, in 6
               equal rounds                                              (reference for all active learning)
  al_entropy / al_bald / al_coreset   active learning with entropy, BALD, core-set; same start and rounds
 kept in the code, not part of protocol v2:
  fixmatch     FixMatch without distribution alignment
  st_cwl       selftrain with class-weighted loss
  al_lc        active learning with least confidence;  al_cwl   al_lc with class-weighted loss
"""
import dataclasses
import os

import numpy as np
import torch

from config import CLASSES, MODELS, FULL_STRATEGIES, budget_tag
from data import ImageSet, subset_key, train_transform, eval_transform
from losses import Criterion, class_priors, class_weights_from, posthoc_logit_adjust
from metrics import compute_metrics, binary_melanoma_metrics
from models import build_model, use_normed_head, freeze_all_but_head, reset_head
from train import train_model, predict, predict_mc_dropout, extract_features, balanced_sampler

C = len(CLASSES)
SYNTH_STRATEGIES = ("dcgan", "diffusion", "diffusion_sd")   # training fold + synthetic minority images
LOSS_KIND = {"focal": "focal", "logit_adjusted_loss": "logit_adjusted", "balanced_softmax": "balanced_softmax",
             "ldam_drw": "ldam_drw"}


class FoldContext:
    """One backbone on one fold. `hp` holds the hyper-parameters selected for the backbone (lr, focal_gamma,
    ldam_max_margin); they replace the config defaults for everything this context trains."""

    def __init__(self, images, meta, splits, cfg, fold, model_name, pretrained, work_dir, external=None, hp=None):
        cfg = dataclasses.replace(cfg, **hp) if hp else cfg
        self.images, self.meta, self.s, self.cfg = images, meta, splits, cfg
        self.fold, self.model_name, self.pretrained, self.work_dir = fold, model_name, pretrained, work_dir
        self.y = meta.label.values
        self.val_ds = ImageSet(images, splits["val"], self.y[splits["val"]], eval_transform())
        self.test_ds = ImageSet(images, splits["test"], self.y[splits["test"]], eval_transform())
        self.external = {n: (m, ImageSet(imgs, np.arange(len(m)), m.label.values, eval_transform()))
                         for n, (m, imgs) in (external or {}).items()}
        self.model_seed = cfg.run_seed + 10 * fold + MODELS.index(model_name)

    def train_labels(self):
        """Labels of the training images of this fold: the only source of priors, weights and margins."""
        return self.y[self.s["train"]]

    def new_model(self, normed_head=False):
        torch.manual_seed(self.model_seed)            # identical initial weights for every condition
        model = build_model(self.model_name, C, self.pretrained, self.cfg)
        return use_normed_head(model, self.cfg.ldam_scale) if normed_head else model

    def train_set(self, idx, labels=None, extra_x=None, extra_y=None):
        labels = self.y[idx] if labels is None else labels
        return ImageSet(self.images, idx, labels, train_transform(), extra_x, extra_y)

    def pool_set(self, idx):
        return ImageSet(self.images, idx, self.y[idx], eval_transform())

    def evaluate(self, model):
        p = predict(model, self.test_ds, self.cfg)
        return p, compute_metrics(self.y[self.s["test"]], p)

    def state_path(self, name):
        return os.path.join(self.work_dir, f"_{name}_state.pt")


def _external_metrics(name, labels, p):
    return binary_melanoma_metrics(labels, p) if name == "ph2" else compute_metrics(labels, p)


def _result(ctx, model, hist, seconds, extras=None):
    probs, test_m = ctx.evaluate(model)
    vp = predict(model, ctx.val_ds, ctx.cfg)
    ext_probs, ext_metrics = {}, {}
    for name, (m, ds) in ctx.external.items():
        p = predict(model, ds, ctx.cfg)
        ext_probs[name] = p
        ext_metrics[name] = _external_metrics(name, m.label.values, p)
    return dict(probs=probs, val_probs=vp, test_metrics=test_m,
                val_metrics=compute_metrics(ctx.y[ctx.s["val"]], vp),
                external_probs=ext_probs, external_metrics=ext_metrics,
                history=hist, train_seconds=seconds, extras=extras or {})


# ======================================================================= full-label regime
def fit_full(ctx, tag, kind, synth=None):
    """Train one full-label condition. Returns (model, history, seconds, extras); predicts on the
    validation set only (scripts/select_lr.py uses this, so selection never sees a test fold)."""
    train_idx = ctx.s["train"]
    y = ctx.train_labels()                                # the training fold: nothing else enters a statistic
    cfg = ctx.cfg
    extras, kw = {}, {}
    if kind == "cwl":
        w = class_weights_from(y, C)
        kw["class_weights"] = w
        extras["class_weights"] = dict(zip(CLASSES, map(float, w)))
    elif kind == "oversample":
        kw["sampler"] = balanced_sampler(y, ctx.model_seed)
    elif kind in LOSS_KIND:
        kw["criterion"] = Criterion(LOSS_KIND[kind], y, C, cfg, cfg.device, cfg.max_epochs)
        extras.update(kw["criterion"].info)
    ex_x = ex_y = None
    if kind in SYNTH_STRATEGIES:                          # synthetic images are added to the training set only:
        ex_x, ex_y, report = synth                        # ctx.val_ds and ctx.test_ds never receive them
        extras["synthetic_per_class"] = {CLASSES[c]: int((ex_y == c).sum()) for c in range(C)}
        extras["generator_seconds_fold"] = sum(v.get("train_seconds", 0) + v.get("sample_seconds", 0)
                                               for v in report.values())
    model, hist, sec = train_model(ctx.new_model(normed_head=kind == "ldam_drw"),
                                   ctx.train_set(train_idx, extra_x=ex_x, extra_y=ex_y), ctx.val_ds, cfg, tag=tag, **kw)
    return model, hist, sec, extras


def run_full(ctx, tag, kind, synth=None):
    model, hist, sec, extras = fit_full(ctx, tag, kind, synth)
    if kind == "baseline":                                # crt starts from exactly this network
        torch.save(model.state_dict(), ctx.state_path("baseline"))
    return _result(ctx, model, hist, sec, extras)


def _load_baseline(ctx, tag):
    """The trained baseline of this backbone and fold (retrained only if its weights were not kept)."""
    model = ctx.new_model()
    if os.path.exists(ctx.state_path("baseline")):
        model.load_state_dict(torch.load(ctx.state_path("baseline"), map_location="cpu"))
        return model.to(ctx.cfg.device), 0.0, False
    model, _, sec = train_model(model, ctx.train_set(ctx.s["train"]), ctx.val_ds, ctx.cfg, tag=tag + " baseline")
    return model, sec, True


def fit_crt(ctx, tag):
    """Classifier re-training (Kang et al. 2020): everything before the output layer of the trained
    baseline is frozen (the network stays in inference mode, so BatchNorm statistics do not move either);
    the output layer is re-initialised and trained with class-balanced sampling."""
    cfg = ctx.cfg
    model, base_sec, retrained = _load_baseline(ctx, tag)
    torch.manual_seed(ctx.model_seed + 1)
    freeze_all_but_head(reset_head(model))
    model, hist, sec = train_model(model, ctx.train_set(ctx.s["train"]), ctx.val_ds, cfg, tag=tag,
                                   sampler=balanced_sampler(ctx.train_labels(), ctx.model_seed), lr=cfg.crt_lr,
                                   max_epochs=cfg.crt_epochs, patience=cfg.crt_epochs, head_only=True)
    return model, hist, base_sec + sec, retrained


def run_crt(ctx, tag):
    cfg, y = ctx.cfg, ctx.train_labels()
    model, hist, sec, retrained = fit_crt(ctx, tag)
    return _result(ctx, model, hist, sec,
                   extras=dict(crt_epochs=cfg.crt_epochs, crt_lr=cfg.crt_lr, baseline_retrained=retrained,
                               class_priors=[float(p) for p in class_priors(y, C)]))


def run_posthoc_la(ctx, tag):
    """Post-hoc logit adjustment (Menon et al. 2021) of the saved baseline probabilities; no training.
    The prior comes from the training images of the fold."""
    path = os.path.join(ctx.work_dir, "baseline.npz")
    if not os.path.exists(path):
        raise SystemExit(f"{tag}: posthoc_la needs the finished baseline of the same backbone and fold ({path}).")
    z = np.load(path, allow_pickle=True)
    if list(z["image_id"]) != list(ctx.meta.image_id.values[ctx.s["test"]]) or "val_probs" not in z.files:
        raise SystemExit(f"{tag}: {path} does not belong to this fold's test images or has no validation "
                         f"probabilities; rerun the baseline.")
    prior = class_priors(ctx.train_labels(), C)
    adjust = lambda p: posthoc_logit_adjust(p, prior, ctx.cfg.la_tau).astype(np.float32)
    probs, vp = adjust(z["probs"]), adjust(z["val_probs"])
    ext_probs, ext_metrics = {}, {}
    for name, (m, _) in ctx.external.items():
        if f"ext_{name}" not in z.files:
            raise SystemExit(f"{tag}: {path} has no predictions for the external set '{name}'; rerun the baseline.")
        ext_probs[name] = adjust(z[f"ext_{name}"])
        ext_metrics[name] = _external_metrics(name, m.label.values, ext_probs[name])
    return dict(probs=probs, val_probs=vp, test_metrics=compute_metrics(ctx.y[ctx.s["test"]], probs),
                val_metrics=compute_metrics(ctx.y[ctx.s["val"]], vp), external_probs=ext_probs,
                external_metrics=ext_metrics, history={}, train_seconds=0.0,
                extras=dict(tau=float(ctx.cfg.la_tau), class_priors=[float(p) for p in prior], source="baseline.npz"))


# ======================================================================= semi-supervised
def run_sup(ctx, tag, budget):
    L = ctx.s[subset_key(budget, "labelled")]
    model, hist, sec = train_model(ctx.new_model(), ctx.train_set(L), ctx.val_ds, ctx.cfg, tag=tag)
    torch.save(model.state_dict(), ctx.state_path(f"sup_{budget_tag(budget)}"))
    return _result(ctx, model, hist, sec, extras=dict(n_labelled=int(len(L)), label_budget=float(budget)))


def _load_sup(ctx, tag, budget):
    """The trained sup of this backbone, fold and budget (retrained only if its weights were not kept)."""
    model = ctx.new_model()
    path = ctx.state_path(f"sup_{budget_tag(budget)}")
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(ctx.cfg.device), 0.0
    model, _, sec = train_model(model, ctx.train_set(ctx.s[subset_key(budget, "labelled")]), ctx.val_ds, ctx.cfg,
                                tag=tag + " init")
    return model, sec


def run_selftrain(ctx, tag, budget, cwl=False):
    cfg = ctx.cfg
    L, U = ctx.s[subset_key(budget, "labelled")], ctx.s[subset_key(budget, "unlabelled")]
    model, total_sec = _load_sup(ctx, tag, budget)
    best_val = compute_metrics(ctx.y[ctx.s["val"]], predict(model, ctx.val_ds, cfg))["macro_f1"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _, m0 = ctx.evaluate(model)
    rounds = [dict(iteration=0, n_pseudo=0, pseudo_acc=None, val_macro_f1=best_val,
                   test_accuracy=m0["accuracy"], test_macro_f1=m0["macro_f1"])]
    best_iter = 0
    for it in range(1, cfg.st_iterations + 1):
        pu = predict(model, ctx.pool_set(U), cfg)                 # pseudo-labels recomputed for all of U
        conf, pl = pu.max(1), pu.argmax(1)
        keep = conf >= cfg.st_threshold
        if not keep.any():
            rounds.append(dict(iteration=it, n_pseudo=0, pseudo_acc=None, stopped="no pseudo-labels above threshold"))
            break
        P = U[keep]
        idx = np.concatenate([L, P])
        labels = np.concatenate([ctx.y[L], pl[keep]])           # pseudo-labels, never the hidden truth
        kw = dict(class_weights=class_weights_from(labels, C)) if cwl else {}
        model, hist, sec = train_model(model, ctx.train_set(idx, labels), ctx.val_ds, cfg,
                                       max_epochs=cfg.st_epochs_per_round,
                                       patience=min(cfg.patience, cfg.st_epochs_per_round), tag=f"{tag} it{it}", **kw)
        total_sec += sec
        _, mt = ctx.evaluate(model)
        v = hist["best_val_macro_f1"]
        rounds.append(dict(iteration=it, n_pseudo=int(keep.sum()), pseudo_acc=float((pl[keep] == ctx.y[P]).mean()),
                           pseudo_per_class={CLASSES[c]: int((pl[keep] == c).sum()) for c in range(C)},
                           pseudo_f1_per_class={CLASSES[c]: float(_f1(ctx.y[P], pl[keep], c)) for c in range(C)},
                           val_macro_f1=v, test_accuracy=mt["accuracy"], test_macro_f1=mt["macro_f1"]))
        if v > best_val + 1e-6:
            best_val, best_iter = v, it
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)                             # iteration chosen on validation only
    return _result(ctx, model, {}, total_sec,
                   extras=dict(rounds=rounds, selected_iteration=best_iter, threshold=cfg.st_threshold, cwl=cwl,
                               n_labelled=int(len(L)), label_budget=float(budget)))


def _f1(y, p, c):
    tp = ((y == c) & (p == c)).sum()
    d = (y == c).sum() + (p == c).sum()
    return 2 * tp / d if d else 0.0


def run_fixmatch(ctx, tag, budget, distribution_alignment=False):
    """FixMatch on the labelled / unlabelled split of the budget. With distribution alignment (fixmatch_da)
    the target distribution is the class prior of the labelled subset: labelled training images only."""
    from fixmatch import train_fixmatch
    L, U = ctx.s[subset_key(budget, "labelled")], ctx.s[subset_key(budget, "unlabelled")]
    prior = class_priors(ctx.y[L], C) if distribution_alignment else None
    model, hist, sec = train_fixmatch(ctx.new_model(), ctx.train_set(L), ctx.images, U, ctx.val_ds, ctx.cfg, tag=tag,
                                      target_prior=prior)
    extras = dict(threshold=ctx.cfg.fixmatch_threshold, mu=ctx.cfg.fixmatch_mu, n_labelled=int(len(L)),
                  label_budget=float(budget), distribution_alignment=distribution_alignment)
    if distribution_alignment:
        extras.update(target_prior=[float(p) for p in prior], da_window=ctx.cfg.fixmatch_da_window)
    return _result(ctx, model, hist, sec, extras=extras)


# ======================================================================= active learning
def al_targets(n_initial, n_train, budget, rounds):
    """Number of labelled images after each query round: `rounds` equal steps from the images active learning
    starts with to round(budget x n_train). It depends on the fold and the budget only, so `random` and
    every criterion label the same number of images in every round. (If the start already holds the budget,
    which happens on tiny data only, nothing is queried.)"""
    target = max(n_initial, int(round(budget * n_train)))
    return [n_initial + int(round(r * (target - n_initial) / rounds)) for r in range(1, rounds + 1)]


def _al_initial(ctx, tag, budget):
    """Model trained on the images active learning starts from at this budget; shared by every query
    strategy, so all start identically."""
    path = ctx.state_path(f"al_init_{budget_tag(budget)}")
    model = ctx.new_model()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(ctx.cfg.device), 0.0
    model, _, sec = train_model(model, ctx.train_set(ctx.s[subset_key(budget, "al_initial")]), ctx.val_ds, ctx.cfg,
                                tag=tag + " init")
    torch.save(model.state_dict(), path)
    return model, sec


def _kcenter_greedy(f_lab, f_pool, k, device):
    """Core-set selection (Sener & Savarese, 2018): repeatedly take the pool point farthest from all centres."""
    P = torch.tensor(f_pool, device=device)
    mind = torch.full((len(P),), float("inf"), device=device)
    for s in range(0, len(f_lab), 1024):
        mind = torch.minimum(mind, torch.cdist(P, torch.tensor(f_lab[s:s + 1024], device=device)).min(1).values)
    chosen = []
    for _ in range(k):
        i = int(torch.argmax(mind))
        chosen.append(i)
        mind = torch.minimum(mind, torch.cdist(P, P[i:i + 1]).squeeze(1))
        mind[i] = -1
    return np.array(chosen)


def acquire(ctx, model, L, pool, k, method, rng):
    cfg = ctx.cfg
    if method == "random":
        return rng.choice(len(pool), size=k, replace=False)
    if method in ("lc", "entropy"):
        p = predict(model, ctx.pool_set(pool), cfg)
        score = 1 - p.max(1) if method == "lc" else -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    elif method == "bald":
        ps = predict_mc_dropout(model, ctx.pool_set(pool), cfg, cfg.bald_mc_samples)   # T x N x C
        H = lambda q: -(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)
        score = H(ps.mean(0)) - H(ps).mean(0)
    elif method == "coreset":
        fl = extract_features(model, ctx.pool_set(np.array(L)), cfg)
        fp = extract_features(model, ctx.pool_set(pool), cfg)
        return _kcenter_greedy(fl, fp, k, cfg.device)
    else:
        raise ValueError(method)
    return np.argsort(-score, kind="stable")[:k]


def run_query_loop(ctx, tag, budget, method, cwl=False):
    """method: random | lc | entropy | bald | coreset. Oracle = HAM10000 ground truth (simulated).
    Starts from the al_initial subset of the budget (whole lesions) and queries single images of the pool
    (the rest of the training fold) in cfg.al_rounds equal rounds up to the budget."""
    cfg = ctx.cfg
    rng = np.random.default_rng(cfg.seed + ctx.fold)
    n_train = len(ctx.s["train"])
    initial = ctx.s[subset_key(budget, "al_initial")]
    L, pool = list(initial), np.array(ctx.s[subset_key(budget, "al_pool")])
    targets = al_targets(len(L), n_train, budget, cfg.al_rounds)
    model, sec = _al_initial(ctx, tag, budget)
    total_sec = sec
    _, m = ctx.evaluate(model)
    curve = [dict(round=0, n_labelled=len(L), frac_labelled=len(L) / n_train, test_accuracy=m["accuracy"],
                  test_macro_f1=m["macro_f1"], queried_per_class=None)]
    r = 0
    for target in targets:
        k = min(target - len(L), len(pool))
        if k <= 0:
            continue
        r += 1
        pick = acquire(ctx, model, L, pool, k, method, rng)
        chosen = pool[pick]
        L.extend(chosen.tolist())
        pool = np.delete(pool, pick)
        Ly = ctx.y[np.array(L)]
        kw = dict(class_weights=class_weights_from(Ly, C)) if cwl else {}
        model, hist, s = train_model(model, ctx.train_set(np.array(L)), ctx.val_ds, cfg,
                                     max_epochs=cfg.al_epochs_per_round,
                                     patience=min(cfg.patience, cfg.al_epochs_per_round), tag=f"{tag} r{r}", **kw)
        total_sec += s
        _, m = ctx.evaluate(model)
        curve.append(dict(round=r, n_labelled=len(L), frac_labelled=len(L) / n_train,
                          val_macro_f1=hist["best_val_macro_f1"], test_accuracy=m["accuracy"],
                          test_macro_f1=m["macro_f1"],
                          queried_per_class={CLASSES[c]: int((ctx.y[chosen] == c).sum()) for c in range(C)}))
    return _result(ctx, model, {}, total_sec,
                   extras=dict(curve=curve, n_labelled=len(L), query_size=(len(L) - len(initial)) / max(r, 1),
                               rounds=r, method=method, cwl=cwl, initial_labelled=len(initial), init_seconds=sec,
                               label_budget=float(budget), target_labelled=targets[-1]))


QUERY = {"random": ("random", False), "al_lc": ("lc", False), "al_entropy": ("entropy", False),
         "al_bald": ("bald", False), "al_coreset": ("coreset", False), "al_cwl": ("lc", True)}


def run(ctx, strategy, tag, synth=None, budget=None):
    """One run. `budget` (a share of the training fold) is needed by the label-budget conditions only."""
    if strategy == "crt":
        return run_crt(ctx, tag)
    if strategy == "posthoc_la":
        return run_posthoc_la(ctx, tag)
    if strategy in FULL_STRATEGIES:
        return run_full(ctx, tag, strategy, synth)
    if budget is None:
        raise ValueError(f"{strategy}: a label-budget condition needs its budget")
    if strategy == "sup":
        return run_sup(ctx, tag, budget)
    if strategy == "selftrain":
        return run_selftrain(ctx, tag, budget)
    if strategy == "st_cwl":
        return run_selftrain(ctx, tag, budget, cwl=True)
    if strategy == "fixmatch":
        return run_fixmatch(ctx, tag, budget)
    if strategy == "fixmatch_da":
        return run_fixmatch(ctx, tag, budget, distribution_alignment=True)
    if strategy in QUERY:
        return run_query_loop(ctx, tag, budget, *QUERY[strategy])
    raise ValueError(strategy)
