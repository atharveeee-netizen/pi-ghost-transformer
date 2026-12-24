import numpy as np
import pytest
import torch

import v2_fixtures as fx
from webspi import engine, patterns
from webspi.data import Tiles, synth_defect
from webspi.net import StageNet


def inputs(B=4, N=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    info = torch.stack([torch.rand(B, generator=g), torch.rand(B, generator=g), torch.randn(B, generator=g)], 1)
    return torch.randn(B, N, generator=g), torch.rand(N, generator=g), info


def count(net):
    return sum(p.numel() for p in net.parameters())


def test_width_changes_the_size_of_the_network():
    assert count(StageNet(width=16)) < count(StageNet(width=32)) < count(StageNet(width=48))


def test_residual_head_starts_out_equal_to_the_statistic():
    net = StageNet(residual=True).eval()
    mean, std, info = inputs()
    logit, _ = net(mean, std, 0.1, info, correct=False)
    assert torch.equal(logit, info[:, 2])
    plain, _ = StageNet().eval()(mean, std, 0.1, info, correct=False)
    assert not torch.equal(plain, info[:, 2])


def test_a_residual_head_needs_the_chi2_input():
    with pytest.raises(ValueError):
        StageNet(residual=True, use_chi2=False)


def test_hidden_inputs_cannot_reach_the_output():
    mean, std, info = inputs()
    more_chi, more_spread = info.clone(), info.clone()
    more_chi[:, 2] += 5
    more_spread[:, 0] += 5

    def logit(flag, on, std_in, info_in):
        torch.manual_seed(0)
        net = StageNet(**{flag: on}).eval()
        for m in net.modules():                       # the FiLM layers start at zero, so wake them up: info[:, 0] acts only there
            if hasattr(m, "film"):
                torch.nn.init.normal_(m.film.weight, std=0.5)
        return net(mean, std_in, 0.1, info_in, correct=False)[0]

    for on in (True, False):
        assert torch.equal(logit("use_chi2", on, std, info), logit("use_chi2", on, std, more_chi)) == (not on)
        assert torch.equal(logit("use_std", on, std, info), logit("use_std", on, std * 3 + 1, info)) == (not on)
        assert torch.equal(logit("use_std", on, std, info), logit("use_std", on, std, more_spread)) == (not on)


def two_level_tiles():
    rng = np.random.default_rng(0)
    x, y, fab = [], [], []
    for j, (f, level) in enumerate((("dark", 0.2), ("light", 0.8))):
        base = fx.draw(30, j, level=level).reshape(-1, fx.SIDE, fx.SIDE)
        x += list(base) + [synth_defect(b, rng) for b in base[:6]]
        y += [0] * 30 + [1] * 6
        fab += [f] * 36
    return Tiles(np.stack(x), np.array(y), np.array(fab), np.arange(len(y)))


def test_without_fabric_match_normal_partners_come_from_any_fabric():
    sampler = engine.Sampler(two_level_tiles(), 8, match=False)
    rng, mismatched = np.random.default_rng(1), 0
    for _ in range(30):
        b, _ = sampler.draw(rng)
        mismatched += int(((b[:4].mean((1, 2)) > 0.5) != (b[4:].mean((1, 2)) > 0.5)).sum())
    assert mismatched > 0


def test_training_options_reach_the_network_and_the_checkpoint(tmp_path):
    mu, C, tex = fx.prior()
    front = engine.SpiFront(1e3, fx.rows(32, C), C, mu, 0.5, (8, 16, 32))
    path = str(tmp_path / "run.ckpt")
    kw = dict(steps=2, batch=8, ckpt=path, ckpt_every=1)
    net = engine.train([front], fx.tiles(), tex, net_kw=dict(width=24, use_std=False), match=False, **kw)
    assert count(net) == count(StageNet(width=24)) and net.use_std is False
    with pytest.raises(ValueError):                                       # the same file, another width: not this run
        engine.train([front], fx.tiles(), tex, net_kw=dict(width=16), match=False, **kw)


def test_pattern_orders_are_valid_and_reproducible():
    m = patterns.fit_fabric(fx.tiles(), np.random.default_rng(0))
    for order in patterns.ORDERS:
        rows = patterns.ordered_rows(m, 1e3, 16, order, seed=1)
        assert rows.shape == (16, fx.N) and (rows[0] == 1).all()
        assert len({tuple(r.tolist()) for r in rows}) == 16
    assert torch.equal(patterns.ordered_rows(m, 1e3, 16, "random", seed=1), patterns.ordered_rows(m, 1e3, 16, "random", seed=1))
    assert not torch.equal(patterns.ordered_rows(m, 1e3, 16, "random", seed=1), patterns.ordered_rows(m, 1e3, 16, "random", seed=2))
    assert torch.equal(patterns.ordered_rows(m, 1e3, 16, "task"), patterns.task_rows(m, 1e3, 16))
    with pytest.raises(ValueError):
        patterns.ordered_rows(m, 1e3, 16, "alphabetical")
