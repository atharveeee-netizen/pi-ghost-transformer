"""CPU results must not move when the code changes (device support, logging, resume).

The numbers below were recorded from the code as it stood before device support was added.
A change that moves them by more than 1e-4 has changed the physics or the training, not the plumbing.
"""
import numpy as np
import torch

import v2_fixtures as fx
from webspi import engine

TOL = 1e-4
SPI_S = [[0.02391, -0.05588, -0.00537], [0.00613, 0.06022, 0.03514], [0.06835, 0.02205, -0.02554],
         [-0.03934, -0.06084, -0.04613], [0.10745, 0.17171, 0.10793]]
SPI_Q = [[1.26979, 0.85899, 1.01341], [0.7829, 1.0857, 1.00637], [1.43121, 1.30964, 1.16635],
         [0.79739, 0.68943, 0.72723], [1.46034, 2.11504, 1.47306]]
CAM_S = [[0.01232], [0.06032], [-0.09247], [0.02269], [0.08736]]
CAM_Q = [[0.90336], [0.94109], [0.99054], [1.04823], [1.05032]]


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
    assert frac == 0.5 and abs(float(chi.mean()) - 0.94215) < TOL
    mean, std, _, chi = cam.view(cam.observe(x, torch.Generator().manual_seed(5)), 0)
    assert abs(float(mean.sum()) - 771.5415) < 1e-2 and abs(float(chi.mean()) - 1.02473) < TOL


def test_three_training_steps_are_unchanged():
    spi, cam, tex = build()
    net = engine.train([spi, cam], fx.tiles(), tex, steps=3, batch=8, seed=0)
    test = fx.draw(5, seed=99).reshape(-1, fx.SIDE, fx.SIDE)
    for front, S, Q in ((spi, SPI_S, SPI_Q), (cam, CAM_S, CAM_Q)):
        s, q, _ = engine.score(net, front, test, tex, seed=1)
        assert np.abs(s - np.array(S)).max() < TOL and np.abs(q - np.array(Q)).max() < TOL
