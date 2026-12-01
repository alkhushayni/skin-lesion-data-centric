"""quality.py: FID/KID wiring and the memorisation checks (nearest-neighbour SSIM and LPIPS). CPU, no download:
the Inception network is replaced by a small fixed network and LPIPS runs on a random AlexNet."""
import numpy as np
import pytest
import torch

import quality as Q


class Features(torch.nn.Module):
    """Stand-in for the Inception features: mean colour of a 4 x 4 grid, projected to 8 numbers."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(48, 8)
        with torch.no_grad():
            self.lin.weight.copy_(torch.linspace(-1, 1, 8 * 48).reshape(8, 48).sin())
            self.lin.bias.zero_()

    def forward(self, x):
        assert x.dtype == torch.uint8                       # the metrics receive the stored images unchanged
        return self.lin(torch.nn.functional.adaptive_avg_pool2d(x.float() / 255, 4).flatten(1))


def images(n, seed, size=64, shift=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.integers(0, 200, size=(n, size, size, 3)) + shift, 0, 255).astype(np.uint8)


def test_fid_and_kid_are_small_for_the_same_distribution_and_large_for_another():
    real, same, other = images(60, 0), images(60, 1), images(60, 2, shift=55)
    near, far = Q.fid_kid(real, same, "cpu", Features()), Q.fid_kid(real, other, "cpu", Features())
    assert set(near) == {"fid", "kid", "kid_std"} and all(np.isfinite(v) for v in list(near.values()) + list(far.values()))
    assert far["fid"] > 10 * max(near["fid"], 1e-6) and far["kid"] > near["kid"]


def test_nearest_neighbour_ssim_finds_copies_of_training_images():
    real = images(7, 0)
    fake = images(5, 1)
    fake[1], fake[3] = real[4], real[0]                     # two memorised training images
    s = Q.nearest_neighbour_ssim(fake, real, "cpu", pairs=3)   # 3 pairs per call: the maximum spans several calls
    assert s.shape == (5,) and s[1] == pytest.approx(1.0, abs=1e-5) and s[3] == pytest.approx(1.0, abs=1e-5)
    assert (s[[0, 2, 4]] < 0.2).all()                       # independent noise images are not similar
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
    to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255
    direct = [max(float(ssim(to_t(fake[i:i + 1]), to_t(real[j:j + 1]), data_range=1.0)) for j in range(7)) for i in range(5)]
    assert s == pytest.approx(direct, abs=1e-5)


def test_nearest_neighbour_lpips_equals_the_pairwise_lpips_distance():
    net = Q.lpips_network("cpu", pretrained_backbone=False)
    assert all(float(lin.model[-1].weight.min()) >= 0 for lin in net.lins)   # needed for the square-root form
    real, fake = images(6, 0), images(4, 1)
    fake[2] = real[5]
    d = Q.nearest_neighbour_lpips(fake, real, "cpu", net, batch=3, real_chunk=4)
    to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float() / 127.5 - 1
    with torch.no_grad():
        direct = [min(float(net(to_t(fake[i:i + 1]), to_t(real[j:j + 1]))) for j in range(6)) for i in range(4)]
    assert d == pytest.approx(direct, rel=1e-3, abs=1e-5)
    assert d[2] == pytest.approx(0.0, abs=1e-5) and (d[[0, 1, 3]] > 1e-3).all()


def test_generator_quality_reports_the_share_of_copies(monkeypatch):
    monkeypatch.setattr(Q, "FID_FEATURE", Features())
    net = Q.lpips_network("cpu", pretrained_backbone=False)
    real, fake = images(20, 0), images(10, 1)
    fake[:3] = real[:3]                                     # 3 of 10 generated images are copies
    q = Q.generator_quality(real, fake, "cpu", ssim_threshold=0.9, lpips_net=net)
    assert q["frac_nn_ssim_above_threshold"] == pytest.approx(0.3) and q["ssim_threshold"] == 0.9
    assert q["nn_ssim_max"] == pytest.approx(1.0, abs=1e-5) and 0.3 < q["nn_ssim"] < 0.5
    assert q["nn_lpips_min"] == pytest.approx(0.0, abs=1e-5) and q["nn_lpips"] > 0 and q["nn_lpips_p05"] >= 0
    assert np.isfinite(q["fid"]) and np.isfinite(q["kid"])
    clean = Q.generator_quality(real, images(10, 2), "cpu", lpips_net=net)
    assert clean["frac_nn_ssim_above_threshold"] == 0.0 and clean["nn_lpips_min"] > 0
