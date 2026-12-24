import numpy as np, torch
from webspi.bayes import CameraPosterior, StagePosterior, fabric_prior
from webspi.optics import LineScan, SinglePixel, hadamard_matrix, order_by_fabric_variance

rng = np.random.default_rng(0)
N, SIDE = 256, 16
yy, xx = np.mgrid[0:SIDE, 0:SIDE]
D = (yy.ravel()[:, None] - yy.ravel()) ** 2 + (xx.ravel()[:, None] - xx.ravel()) ** 2
L = np.linalg.cholesky(0.004 * np.exp(-D / 6.0) + 1e-6 * np.eye(N))
draw = lambda n: np.clip(0.5 + rng.standard_normal((n, N)) @ L.T, 0, 1).astype(np.float32)
MU, C, TEX = fabric_prior(draw(20000))
H = hadamard_matrix(N)
ROWS = torch.from_numpy(H[order_by_fabric_variance(H, C)][:128])
ST = (16, 32, 64, 128)


def make(phi):
    s = SinglePixel(phi, ROWS)
    return s, StagePosterior(C, MU, ROWS, s.variance(0.5), ST)


def test_uncertainty_shrinks_with_patterns_and_photons():
    _, lo = make(1e2); _, hi = make(1e4)
    m = [float(s.mean()) for s in hi.std]
    assert all(a > b for a, b in zip(m, m[1:]))
    assert float(hi.std[-1].mean()) < float(lo.std[-1].mean())


def test_predicted_std_matches_actual_error():
    """The property the evidential head lacked: predicted error equals observed error."""
    x = torch.from_numpy(draw(4000))
    for phi in (3e2, 1e4):
        s, p = make(phi)
        y = s.measure(x, torch.Generator().manual_seed(1))
        for k in range(len(ST)):
            rmse = (p.mean(y, k) - x).pow(2).mean().sqrt()
            assert abs(float(rmse) / float(p.std[k].pow(2).mean().sqrt()) - 1) < 0.05


def test_chi2_is_one_on_normal_fabric():
    x = torch.from_numpy(draw(4000)); s, p = make(3e3)
    assert abs(float(p.chi2(s.measure(x), 3).mean()) - 1) < 0.05


def test_refinement_leaves_measured_coefficients_alone():
    """With many photons, no learned correction can change what the patterns measured."""
    _, p = make(1e9)
    f = torch.randn(2, N)
    out = p.refine(torch.zeros(2, N), f, 3)
    assert (out @ ROWS.T).norm() < 0.02 * (f @ ROWS.T).norm()
    assert out.norm() > 0.3 * f.norm()          # and it is free to act elsewhere


def test_camera_posterior_matches_its_error():
    x = torch.from_numpy(draw(4000)); c = LineScan(3e3, 5.0, "flood", SIDE)
    p = CameraPosterior(C, MU, c.variance(0.5))
    rmse = (p.mean(c.measure(x, torch.Generator().manual_seed(2))) - x).pow(2).mean().sqrt()
    assert abs(float(rmse) / float(p.std.pow(2).mean().sqrt()) - 1) < 0.05
