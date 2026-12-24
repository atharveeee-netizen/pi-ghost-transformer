"""Sensors as interchangeable front ends, plus training and scoring shared by all of them."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import bayes, optics
from .data import Tiles, synth_defect
from .net import StageNet, stage_info

STAGES = (32, 64, 128, 256, 512)


class SpiFront:
    """Single-pixel sensor + staged posterior."""

    def __init__(self, phi, rows, C, mu, xbar, stages=STAGES, **detector):
        self.sensor = optics.SinglePixel(phi, rows, **detector)
        self.post = bayes.StagePosterior(C, mu, rows, self.sensor.variance(xbar), stages)
        self.K = len(stages)

    def observe(self, x, gen=None, rows=None):
        return self.sensor.measure(x, gen, rows=rows)

    def view(self, obs, k):
        return self.post.mean(obs, k), self.post.std[k], self.post.stages[k] / self.sensor.M, self.post.chi2(obs, k)

    def refine(self, mean, f, k):
        return self.post.refine(mean, f, k)


class CameraFront:
    """Line-scan camera + the same prior. One stage: the camera has no partial result."""
    K = 1

    def __init__(self, phi, C, mu, xbar, read_noise, light, eig, side=64):
        self.sensor = optics.LineScan(phi, read_noise, light, side)
        self.post = bayes.CameraPosterior(C, mu, self.sensor.variance(xbar), eig)

    def observe(self, x, gen=None, rows=None):
        return self.sensor.measure(x, gen)

    def view(self, obs, k):
        return self.post.mean(obs), self.post.std, 1.0, self.post.chi2(obs)

    def refine(self, mean, f, k):
        return mean + f


class CleanFront:
    """Noise-free pixels: the ceiling for this tile size, label set and network."""
    K = 1

    def __init__(self, C, mu, eig):
        self.post = bayes.CameraPosterior(C, mu, 1e-5, eig)

    def observe(self, x, gen=None, rows=None):
        return x

    def view(self, obs, k):
        return obs, torch.zeros(obs.shape[1]), 1.0, self.post.chi2(obs)

    def refine(self, mean, f, k):
        return mean + f


def augment(b: np.ndarray, rng) -> np.ndarray:
    if rng.random() < 0.5: b = b[:, ::-1]
    if rng.random() < 0.5: b = b[:, :, ::-1]
    return b


def train(fronts, tiles: Tiles, tex: float, steps=700, batch=32, lr=2e-3, lam=0.0, seed=0, log=False):
    """One network for all fronts in the list (e.g. several photon levels) and all their stages.

    Half of every batch is defective: real training defects and drawn ones, in equal parts.
    Fabrics are drawn first and evenly, and each defective tile is matched by a normal tile
    of the same fabric. Without this the network learns which fabric has most defects.
    lam > 0 also trains the image correction; inspection alone does not need it.
    """
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = StageNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    neg = {f: np.flatnonzero((tiles.y == 0) & (tiles.fabric == f)) for f in np.unique(tiles.fabric)}
    pos = {f: np.flatnonzero((tiles.y == 1) & (tiles.fabric == f)) for f in neg}
    codes, sick = list(neg), [f for f in pos if len(pos[f])]
    t0 = time.time()
    for it in range(steps):
        h = batch // 2
        nr = h // 2 if sick else 0
        fr, fd = rng.choice(sick, nr) if nr else [], rng.choice(codes, h - nr)
        r = [tiles.x[rng.choice(pos[f])] for f in fr]
        d = [synth_defect(tiles.x[rng.choice(neg[f])], rng) for f in fd]
        a = [tiles.x[rng.choice(neg[f])] for f in [*fr, *fd]]          # same fabrics as the defects
        x = torch.from_numpy(augment(np.stack([*a, *r, *d]), rng).copy()).flatten(1)
        y = torch.cat([torch.zeros(h), torch.ones(h)])
        f = fronts[rng.integers(len(fronts))]
        k = int(rng.integers(f.K))
        mean, std, frac, chi = f.view(f.observe(x, gen), k)
        logit, corr = net(mean, std, tex, stage_info(std, tex, frac, chi), correct=lam > 0)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        if lam > 0:
            loss = loss + lam * F.mse_loss(f.refine(mean, corr, k), x) / tex ** 2
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if log and it % 200 == 0:
            print(f"  step {it} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    return net.eval()


@torch.no_grad()
def score(net, front, x: np.ndarray, tex: float, seed=0, rows=None, batch=256, want_rec=False):
    """(n, K) defect scores at every stage, the non-learned chi2 score, and reconstructions."""
    gen = torch.Generator().manual_seed(seed)
    S, Q, R = [], [], []
    for i in range(0, len(x), batch):
        b = torch.from_numpy(x[i:i + batch].reshape(len(x[i:i + batch]), -1))
        obs = front.observe(b, gen, rows=rows)
        s, q = [], []
        for k in range(front.K):
            mean, std, frac, chi = front.view(obs, k)
            lo, corr = net(mean, std, tex, stage_info(std, tex, frac, chi), correct=want_rec and k == front.K - 1)
            s.append(lo)
            q.append(chi)
        if want_rec:
            R.append(torch.stack([mean, front.refine(mean, corr, front.K - 1)], 1))   # last stage
        S.append(torch.stack(s, 1))
        Q.append(torch.stack(q, 1))
    cat = lambda L: torch.cat(L).numpy() if L else None
    return cat(S), cat(Q), cat(R)
