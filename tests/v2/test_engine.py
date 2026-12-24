import inspect
import json

import numpy as np
import pytest
import torch

import v2_fixtures as fx
from webspi import engine


def spi(phi=1e3, M=32, stages=(8, 16, 32), device="cpu"):
    mu, C, tex = fx.prior()
    return engine.SpiFront(phi, fx.rows(M, C), C, mu, 0.5, stages, device=device), tex


def same_weights(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


class Crash(engine.SpiFront):
    """A sensor that dies on its n-th observation, like a power cut in the middle of a run."""

    def __init__(self, *a, after, **k):
        super().__init__(*a, **k)
        self.after, self.calls = after, 0

    def observe(self, x, gen=None, rows=None):
        self.calls += 1
        if self.calls > self.after:
            raise KeyboardInterrupt
        return super().observe(x, gen, rows)


def test_resume_after_a_crash_equals_an_uninterrupted_run(tmp_path):
    """5 steps straight equal 3 steps, a restart, and 2 more."""
    mu, C, tex = fx.prior()
    args = (1e3, fx.rows(32, C), C, mu, 0.5, (8, 16, 32))
    kw = dict(steps=5, batch=8, seed=3)
    straight = engine.train([engine.SpiFront(*args)], fx.tiles(), tex, **kw)
    path = str(tmp_path / "run.ckpt")
    with pytest.raises(KeyboardInterrupt):
        engine.train([Crash(*args, after=3)], fx.tiles(), tex, ckpt=path, ckpt_every=3, **kw)
    resumed = engine.train([engine.SpiFront(*args)], fx.tiles(), tex, ckpt=path, ckpt_every=3, **kw)
    assert same_weights(straight, resumed)


def test_finished_checkpoint_is_not_trained_again(tmp_path):
    mu, C, tex = fx.prior()
    args = (1e3, fx.rows(32, C), C, mu, 0.5, (8, 16, 32))
    path = str(tmp_path / "run.ckpt")
    kw = dict(steps=2, batch=8, ckpt=path, ckpt_every=1)
    a = engine.train([engine.SpiFront(*args)], fx.tiles(), tex, **kw)
    b = engine.train([Crash(*args, after=0)], fx.tiles(), tex, **kw)      # would raise if it trained at all
    assert same_weights(a, b)


def test_checkpoint_of_another_run_is_refused(tmp_path):
    f, tex = spi()
    path = str(tmp_path / "run.ckpt")
    engine.train([f], fx.tiles(), tex, steps=2, batch=8, seed=0, ckpt=path, ckpt_every=1)
    with pytest.raises(ValueError):
        engine.train([f], fx.tiles(), tex, steps=2, batch=8, seed=1, ckpt=path, ckpt_every=1)


def test_log_is_one_json_line_per_step(tmp_path):
    f, tex = spi()
    path = tmp_path / "log.jsonl"
    engine.train([f], fx.tiles(), tex, steps=3, batch=8, log_every=1, log_path=str(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert all(set(r) == {"step", "loss", "lr", "phi", "stage"} and r["phi"] == 1e3 and np.isfinite(r["loss"]) for r in rows)


def test_one_network_serves_fronts_with_different_pattern_counts():
    mu, C, tex = fx.prior()
    short = engine.SpiFront(1e3, fx.rows(16, C), C, mu, 0.5, (8, 16))
    long = engine.SpiFront(1e4, fx.rows(32, C), C, mu, 0.5, (8, 16, 32))
    net = engine.train([short, long], fx.tiles(), tex, steps=4, batch=8)
    x = fx.draw(5, seed=9).reshape(-1, fx.SIDE, fx.SIDE)
    (s1, q1, _), (s2, q2, _) = engine.score(net, short, x, tex), engine.score(net, long, x, tex)
    assert s1.shape == q1.shape == (5, 2) and s2.shape == q2.shape == (5, 3)
    assert short.view(short.observe(torch.from_numpy(x.reshape(5, -1))), 1)[2] == 1.0       # last stage uses all patterns
    assert long.view(long.observe(torch.from_numpy(x.reshape(5, -1))), 0)[2] == 0.25


def test_no_test_data_reaches_training():
    """Fixed steps, last weights, and no argument through which a test score could pick an epoch."""
    names = set(inspect.signature(engine.train).parameters)
    assert not [n for n in names if "test" in n or "val" in n or "eval" in n]
    assert {"steps"} <= names and "epochs" not in names


def test_training_is_deterministic():
    f, tex = spi()
    a = engine.train([f], fx.tiles(), tex, steps=3, batch=8, seed=2)
    b = engine.train([f], fx.tiles(), tex, steps=3, batch=8, seed=2)
    assert same_weights(a, b)


def test_mixed_precision_changes_only_the_network():
    f, tex = spi()
    net = engine.train([f], fx.tiles(), tex, steps=2, batch=8, amp=True)
    s, q, _ = engine.score(net, f, fx.draw(4, seed=5).reshape(-1, fx.SIDE, fx.SIDE), tex)
    assert np.isfinite(s).all() and s.dtype == np.float32 and q.dtype == np.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cpu_and_gpu_posteriors_agree():
    """Same measurements through the same prior: the factors are built on the CPU, so only float32 rounding remains."""
    cpu, _ = spi(device="cpu")
    gpu, _ = spi(device="cuda")
    y = cpu.observe(torch.from_numpy(fx.draw(8, seed=4)), torch.Generator().manual_seed(1))
    for k in range(cpu.K):
        for a, b in zip(cpu.view(y, k), gpu.view(y.cuda(), k)):
            a = torch.as_tensor(a); b = torch.as_tensor(b)
            assert (a - b.cpu()).abs().max() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_a_network_trains_and_scores_on_the_gpu():
    f, tex = spi(device="cuda")
    net = engine.train([f], fx.tiles(), tex, steps=2, batch=8, device="cuda", amp=True)
    s, _, _ = engine.score(net, f, fx.draw(4, seed=5).reshape(-1, fx.SIDE, fx.SIDE), tex)
    assert np.isfinite(s).all()
