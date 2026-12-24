"""CPU results must not move when the code changes (device support, logging, resume).

The numbers below were re-recorded on 24 December 2026, after the single-pixel pattern product was made exact (float64,
webspi/optics.py). Before that, the Poisson draws depended on the last bits of a float32 matrix product, which differ with
the thread count and the CPU, so these values came out differently on another machine (the CI runner). They no longer
depend on the thread count (test_noise_does_not_depend_on_thread_count) and are not expected to depend on the CPU;
CI on another machine is the check of that.
A change that moves them by more than 1e-4 has changed the physics or the training, not the plumbing.
"""
import numpy as np
import torch

import v2_fixtures as fx
from webspi import engine

TOL = 1e-4
SPI_S = [[0.1108, 0.01811, 0.03006],
         [-0.11779, 0.03833, 0.07444],
         [0.1155, 0.13108, 0.0711],
         [0.03396, 0.04124, 0.06205],
         [0.23585, 0.32792, 0.27191]]
SPI_Q = [[1.75193, 1.1476, 1.158],
         [0.7808, 1.19898, 1.06259],
         [1.47038, 1.51032, 1.16154],
         [0.86035, 0.72659, 0.74562],
         [1.46034, 2.11504, 1.47306]]
CAM_S = [[-0.00459],
         [0.1558],
         [0.01748],
         [0.03413],
         [0.17834]]
CAM_Q = [[0.90336],
         [0.94109],
         [0.99054],
         [1.04823],
         [1.05032]]


def build():
    mu, C, tex = fx.prior()
    spi = engine.SpiFront(1e3, fx.rows(64, C), C, mu, 0.5, (16, 32, 64))
    cam = engine.CameraFront(1e3, C, mu, 0.5, 250.0, "line", np.linalg.eigh(C), side=fx.SIDE)
    return spi, cam, tex


def test_front_ends_are_unchanged():
    spi, cam, _ = build()
    x = torch.from_numpy(fx.draw(6, seed=77))
    mean, std, frac, chi = spi.view(spi.observe(x, torch.Generator().manual_seed(5)), 1)
    assert abs(float(mean.sum()) - 782.32684) < 1e-2 and abs(float(std.mean()) - 0.049079) < TOL
    assert frac == 0.5 and abs(float(chi.mean()) - 0.95917) < TOL
    mean, std, _, chi = cam.view(cam.observe(x, torch.Generator().manual_seed(5)), 0)
    assert abs(float(mean.sum()) - 771.5415) < 1e-2 and abs(float(chi.mean()) - 1.02473) < TOL


def test_three_training_steps_are_unchanged():
    spi, cam, tex = build()
    net = engine.train([spi, cam], fx.tiles(), tex, steps=3, batch=8, seed=0)
    test = fx.draw(5, seed=99).reshape(-1, fx.SIDE, fx.SIDE)
    for front, S, Q in ((spi, SPI_S, SPI_Q), (cam, CAM_S, CAM_Q)):
        s, q, _ = engine.score(net, front, test, tex, seed=1)
        assert np.abs(s - np.array(S)).max() < TOL and np.abs(q - np.array(Q)).max() < TOL


def test_noise_does_not_depend_on_thread_count():
    """The same seed gives the same photon counts at any thread count: the rates are computed exactly."""
    spi, _, _ = build()
    x = torch.from_numpy(fx.draw(6, seed=77))
    before = torch.get_num_threads()
    try:
        draws = []
        for n in (1, 2, max(before, 3)):
            torch.set_num_threads(n)
            draws.append(spi.observe(x, torch.Generator().manual_seed(5)))
    finally:
        torch.set_num_threads(before)
    assert all(torch.equal(draws[0], d) for d in draws[1:])
