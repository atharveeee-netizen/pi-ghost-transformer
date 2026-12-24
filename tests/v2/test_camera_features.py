import numpy as np
import torch

import v2_fixtures as fx
from webspi import bayes, engine, optics, patterns

READ_NOISE = 30.0


def model():
    return patterns.fit_fabric(fx.tiles(), np.random.default_rng(0))


def feature_camera(m, phi=1e4, M=16, light="line"):
    rows = patterns.camera_task_rows(m, phi, M, READ_NOISE, light)
    return engine.FeatureCameraFront(phi, m.C, m.mu, m.xbar, READ_NOISE, light, rows, side=fx.SIDE), rows


def test_feature_camera_statistic_is_the_one_matched_subspace_computes():
    """The same three steps as scripts/v2/matched_subspace.py, written out again from the optics."""
    m, t = model(), fx.tiles()
    x = torch.from_numpy(t.x.reshape(len(t), -1))
    for light in ("flood", "line"):
        phi, M = 1e4, 16
        front, rows = feature_camera(m, phi, M, light)
        cam = optics.LineScan(phi, READ_NOISE, light, fx.SIDE)
        nv = fx.N * cam.variance(m.xbar)
        H = optics.hadamard_matrix(fx.N)
        script_rows = torch.from_numpy(H[optics.order_by_task(H, m.C.astype(np.float32), m.C_defect, nv)[:M]])
        assert torch.equal(rows, script_rows)
        post = bayes.StagePosterior(m.C, m.mu, script_rows, nv, (8, M))
        obs = front.observe(x, torch.Generator().manual_seed(4))
        want = post.chi2(cam.measure(x, torch.Generator().manual_seed(4)) @ script_rows.T, 1)
        assert torch.allclose(front.view(obs, 0)[3], want, rtol=1e-4)


def test_camera_gets_as_many_features_as_the_single_pixel_gets_patterns():
    m = model()
    front, _ = feature_camera(m, M=16)
    spi = engine.SpiFront(1e4, patterns.task_rows(m, 1e4, 16), m.C, m.mu, m.xbar, (16,))
    assert front.K == 1 and front.post.rows.shape == spi.post.rows.shape
    mean, std, frac, chi2 = front.view(front.observe(torch.from_numpy(fx.tiles().x[:3].reshape(3, -1))), 0)
    assert mean.shape == (3, fx.N) and std.shape == (fx.N,) and frac == 1.0 and chi2.shape == (3,)


def test_feature_camera_works_through_the_same_network_and_training_loop():
    m, t = model(), fx.tiles()
    front, _ = feature_camera(m)
    net = engine.train([front], t, m.tex, steps=2, batch=8)
    s, q, _ = engine.score(net, front, t.x[:5], m.tex)
    assert s.shape == (5, 1) and q.shape == (5, 1)


def test_pattern_order_is_set_for_each_light_level():
    m = model()
    dim, bright = patterns.task_rows(m, 1e0, 16), patterns.task_rows(m, 1e7, 16)
    assert not torch.equal(dim, bright)
    assert not torch.equal(patterns.camera_task_rows(m, 1e0, 16, READ_NOISE, "line"),
                           patterns.camera_task_rows(m, 1e7, 16, READ_NOISE, "line"))


def test_camera_feature_count_comes_from_training_fabrics_alone():
    full = fx.tiles(("a", "b", "c"))
    train = full[full.fabric != "c"]
    kw = dict(phi=1e3, read_noise=READ_NOISE, light="line", candidates=(8, 16, 32))
    before = patterns.select_camera_feature_count(train, **kw)
    assert before in (8, 16, 32)
    full.x[full.fabric == "c"] = np.random.default_rng(0).random(full.x[full.fabric == "c"].shape)
    full.y[full.fabric == "c"] = 1 - full.y[full.fabric == "c"]
    assert patterns.select_camera_feature_count(full[full.fabric != "c"], **kw) == before
