import numpy as np
import pytest
import torch

import v2_fixtures as fx
from webspi import detectors, engine, optics, patterns, robustness as rb
from webspi.baselines.sequential import SequentialTest
from webspi.net import StageNet

PHI, M = 1e4, 16


def model():
    return patterns.fit_fabric(fx.tiles(), np.random.default_rng(0))


def spi(m=None, phi=PHI, **detector):
    m = m or model()
    return engine.SpiFront(phi, patterns.task_rows(m, phi, M), m.C, m.mu, m.xbar, (8, 16), **detector)


def camera(m=None):
    m = m or model()
    rows = patterns.camera_task_rows(m, PHI, M, 30.0, "line")
    return engine.FeatureCameraFront(PHI, m.C, m.mu, m.xbar, 30.0, "line", rows, side=fx.SIDE)


def tiles(n=12):
    return torch.from_numpy(fx.tiles().x[:n].reshape(n, -1))


def seen(front, x, seed=3):
    return front.observe(x, torch.Generator().manual_seed(seed))


def test_every_operator_at_level_zero_changes_nothing():
    f, x = spi(), tiles()
    base = seen(f, x)
    for g in (rb.ScrollError(f, 0.0), rb.LightDrift(f, 0.0), rb.DarkCounts(f, 0.0)):
        assert torch.allclose(seen(g, x), base, atol=1e-5), type(g).__name__
    dead = rb.DeadTime(f, 0.0, 1e-3)
    assert torch.allclose(seen(dead, x), base, rtol=1e-4, atol=1e-3)
    c = camera()
    assert torch.allclose(seen(rb.LightDrift(c, 0.0), x), seen(c, x), atol=1e-5)


def test_each_operator_changes_what_is_measured_when_it_is_switched_on():
    f, x = spi(), tiles()
    base = seen(f, x)
    for g in (rb.ScrollError(f, 3.0), rb.LightDrift(f, 0.2), rb.DarkCounts(f, 500.0), rb.DeadTime(f, 2e-8, 1e-3), rb.Defocus(f, 1.0)):
        assert not torch.allclose(seen(g, x), base, atol=1e-3), type(g).__name__


def test_light_drift_scales_the_signal_by_the_error_in_the_light():
    f, x = spi(phi=1e7), tiles(20)
    clean, up, down = (seen(g, x) for g in (f, rb.LightDrift(f, 0.2), rb.LightDrift(f, -0.2)))
    ratio = lambda y: float((y * clean).sum() / (clean * clean).sum())
    assert ratio(up) == pytest.approx(1.2, abs=0.01) and ratio(down) == pytest.approx(0.8, abs=0.01)


def test_dark_counts_add_noise_and_dead_time_removes_signal():
    f, x = spi(phi=1e3), tiles(40)                   # about 4,000 photon counts per bucket read on these 16 x 16 tiles
    spread = lambda g: float(torch.stack([seen(g, x, q) for q in range(8)]).std(0).mean())
    assert spread(rb.DarkCounts(f, 20000.0)) > 1.5 * spread(f)
    f = spi(phi=1e5)
    strong = lambda g: float(seen(g, x).abs().mean())
    assert strong(rb.DeadTime(f, 5e-8, 1e-3)) < 0.9 * strong(f)


def test_scroll_error_uses_the_drifted_operator_and_nothing_else():
    f, x = spi(), tiles()
    g = rb.ScrollError(f, 2.0)
    want = f.observe(x, torch.Generator().manual_seed(3), rows=optics.drifted_rows(f.sensor.rows, fx.SIDE, 2.0))
    assert torch.equal(seen(g, x), want)


def test_defocus_kernels_are_normalised_odd_and_keep_99_percent_of_the_energy():
    sizes = []
    for w in (0.0, 0.5, 1.0, 2.0):
        k = rb.defocus_kernel(w)
        assert k.shape[0] == k.shape[1] and k.shape[0] % 2 == 1 and float(k.sum()) == pytest.approx(1.0, abs=1e-5)
        assert torch.allclose(k, k.flip(0), atol=1e-6) and torch.allclose(k, k.flip(1), atol=1e-6)
        sizes.append(k.shape[0])
    tighter = rb.defocus_kernel(1.0, min_energy=0.9)
    assert tighter.shape[0] < rb.defocus_kernel(1.0).shape[0]
    assert sizes[-1] >= sizes[1]                                              # more defocus, a wider kernel


def test_blur_keeps_the_mean_level_and_removes_fine_texture():
    x = tiles(8)
    k = rb.defocus_kernel(1.0)
    y = rb.blur(x, k)
    assert y.shape == x.shape and torch.allclose(rb.blur(torch.full((2, fx.N), 0.4), k), torch.full((2, fx.N), 0.4), atol=1e-5)
    assert float(y.std(1).mean()) < float(x.std(1).mean())
    assert abs(float(y.mean() - x.mean())) < 0.02


def test_operators_that_need_a_single_pixel_refuse_a_camera_and_perturb_skips_them():
    c = camera()
    for make in (lambda: rb.ScrollError(c, 1.0), lambda: rb.DarkCounts(c, 1.0), lambda: rb.DeadTime(c, 1e-9, 1e-3)):
        with pytest.raises(TypeError):
            make()
    assert rb.perturb(c, "scroll_px", 1.0) is None and rb.perturb(c, "dead_time_s", 1e-9, 1e-3) is None
    assert isinstance(rb.perturb(c, "defocus_waves", 0.5), rb.Defocus) and isinstance(rb.perturb(c, "light_drift", 0.1), rb.LightDrift)
    assert rb.perturb(engine.CleanFront(model().C, 0.5, np.linalg.eigh(model().C)), "light_drift", 0.1) is None
    with pytest.raises(KeyError):
        rb.perturb(spi(), "gravity", 1.0)


def test_a_wrapped_front_works_with_scoring_and_the_baselines():
    m = model()
    f, t = spi(m), fx.tiles()
    for g in (rb.LightDrift(f, 0.1), rb.ScrollError(f, 1.0), rb.Defocus(f, 0.5)):
        assert g.K == f.K and g.phi == f.phi and g.device == f.device and g.post is f.post
        S, Q, _ = engine.score(StageNet(), g, t.x[:6], m.tex)
        assert S.shape == (6, 2) and Q.shape == (6, 2)
        assert SequentialTest(m).scores(g, t.x[:6]).shape == (6, 2)
    assert rb.ScrollError(rb.LightDrift(f, 0.1), 1.0).base is f
