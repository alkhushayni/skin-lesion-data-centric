"""Synthetic-image quality and memorisation checks.

Per class, generated images against the TRAINING-FOLD images of the same class (never validation or test):
  FID and KID on Inception pool features (2048); KID is unbiased, which matters for the small classes;
  nearest-neighbour SSIM  = for every generated image, the largest SSIM with a training image;
  nearest-neighbour LPIPS = for every generated image, the smallest LPIPS (AlexNet) with a training image.
A generated image with nearest-neighbour SSIM above 0.9 is counted as a copy of a training image.

image_quality() is the older, cheaper check of the dcgan and diffusion conditions (SSIM on a subset).
generator_quality() is the full check of diffusion_sd; diffusion_sd.py writes its result per fold to
<cache-dir>/diffusion_sd_fold<k>/quality.json, next to the samples.
"""
import numpy as np
import torch

FID_FEATURE = 2048        # Inception pool features; tests put a small network here (no download)


def _nchw(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)


@torch.no_grad()
def fid_kid(real, fake, device, feature=None):
    """FID and KID of two uint8 image arrays [n, H, W, 3]. `feature`: 2048 or a network that maps uint8
    images to feature vectors."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    feature = FID_FEATURE if feature is None else feature
    subset = int(max(2, min(50, len(real), len(fake))))
    fid = FrechetInceptionDistance(feature=feature, normalize=False).to(device)
    kid = KernelInceptionDistance(feature=feature, subset_size=subset, subsets=50, normalize=False).to(device)
    for arr, is_real in ((real, True), (fake, False)):
        for s in range(0, len(arr), 64):
            batch = _nchw(arr[s:s + 64]).to(device)
            fid.update(batch, real=is_real)
            kid.update(batch, real=is_real)
    kid_mean, kid_std = kid.compute()
    return dict(fid=float(fid.compute()), kid=float(kid_mean), kid_std=float(kid_std))


@torch.no_grad()
def nearest_neighbour_ssim(fake, real, device, pairs=256):
    """For every image in `fake` the largest SSIM with an image in `real`: float array [len(fake)]."""
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
    real_t = _nchw(real).float().div(255).to(device)
    out = np.zeros(len(fake), np.float32)
    for i in range(len(fake)):
        f = _nchw(fake[i:i + 1]).float().div(255).to(device)
        out[i] = max(float(ssim(f.expand(len(r), -1, -1, -1), r, data_range=1.0, reduction="none").max())
                     for r in real_t.split(pairs))
    return out


def lpips_network(device, pretrained_backbone=True):
    """LPIPS (AlexNet, version 0.1) as shipped with torchmetrics. pretrained_backbone=False gives a random
    AlexNet (tests only: nothing is downloaded)."""
    from torchmetrics.functional.image.lpips import _LPIPS
    return _LPIPS(pretrained=True, net="alex", pnet_rand=not pretrained_backbone).to(device).eval()


def _lpips_features(net, x):
    """One vector per uint8 image such that the squared distance of two vectors is their LPIPS distance."""
    from torchmetrics.functional.image.lpips import _normalize_tensor
    x = net.scaling_layer(x.float() / 127.5 - 1)
    out = []
    for k, f in enumerate(net.net.forward(x)):
        w = net.lins[k].model[-1].weight.view(1, -1, 1, 1)             # layer weights of LPIPS, non-negative
        f = _normalize_tensor(f) * w.clamp(min=0).sqrt()
        out.append(f.flatten(1) / (f.shape[2] * f.shape[3]) ** 0.5)     # LPIPS averages over positions
    return torch.cat(out, 1)


@torch.no_grad()
def nearest_neighbour_lpips(fake, real, device, net=None, batch=64, real_chunk=256):
    """For every image in `fake` the smallest LPIPS distance to an image in `real`: float array [len(fake)].
    Every pair is compared; the features of an image are computed once per chunk instead of once per pair."""
    net = lpips_network(device) if net is None else net
    best = torch.full((len(fake),), float("inf"), device=device)
    for s in range(0, len(real), real_chunk):
        fr = _lpips_features(net, _nchw(real[s:s + real_chunk]).to(device))
        rr = (fr * fr).sum(1)
        for g in range(0, len(fake), batch):
            ff = _lpips_features(net, _nchw(fake[g:g + batch]).to(device))
            d = (ff * ff).sum(1)[:, None] + rr[None] - 2 * ff @ fr.T
            best[g:g + batch] = torch.minimum(best[g:g + batch], d.min(1).values)
    return best.clamp(min=0).cpu().numpy()


def generator_quality(real, fake, device, ssim_threshold=0.9, feature=None, lpips_net=None):
    """FID, KID and the memorisation checks of one class. real: the training-fold images of the class."""
    q = fid_kid(real, fake, device, feature)
    s = nearest_neighbour_ssim(fake, real, device)
    d = nearest_neighbour_lpips(fake, real, device, lpips_net)
    q.update(nn_ssim=float(s.mean()), nn_ssim_max=float(s.max()), ssim_threshold=float(ssim_threshold),
             frac_nn_ssim_above_threshold=float((s > ssim_threshold).mean()),
             nn_lpips=float(d.mean()), nn_lpips_min=float(d.min()), nn_lpips_p05=float(np.percentile(d, 5)))
    return q


@torch.no_grad()
def image_quality(real, fake, device):
    """FID, KID and the mean nearest-neighbour SSIM of 50 generated images against 100 real images."""
    out = fid_kid(real, fake, device, 2048)
    rng = np.random.default_rng(0)
    ref = real[rng.choice(len(real), size=min(100, len(real)), replace=False)]
    out["nn_ssim"] = float(nearest_neighbour_ssim(fake[:50], ref, device, pairs=len(ref)).mean())
    return out
