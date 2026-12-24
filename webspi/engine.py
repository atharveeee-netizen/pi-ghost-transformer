"""Sensors as interchangeable front ends, plus training and scoring shared by all of them.

Every front end and the network live on one `device`. The posterior factors are built in float64 on the CPU and
applied in float32; `amp=True` runs only the network in bfloat16. A CUDA generator cannot make the same noise
as a CPU one, so CPU and GPU runs agree in distribution, not sample by sample.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import bayes, optics
from .data import Tiles, synth_defect
from .net import StageNet, stage_info

STAGES = (32, 64, 128, 256, 512)


def generator(device, seed: int) -> torch.Generator:
    """A random generator that lives where the tensors live."""
    return torch.Generator(device=device).manual_seed(seed)


class SpiFront:
    """Single-pixel sensor + staged posterior."""

    def __init__(self, phi, rows, C, mu, xbar, stages=STAGES, device="cpu", **detector):
        self.phi, self.device = phi, torch.device(device)
        self.sensor = optics.SinglePixel(phi, rows.to(device), **detector)
        self.post = bayes.StagePosterior(C, mu, rows, self.sensor.variance(xbar), stages, device)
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

    def __init__(self, phi, C, mu, xbar, read_noise, light, eig, side=64, device="cpu"):
        self.phi, self.device = phi, torch.device(device)
        self.sensor = optics.LineScan(phi, read_noise, light, side)
        self.post = bayes.CameraPosterior(C, mu, self.sensor.variance(xbar), eig, device)

    def observe(self, x, gen=None, rows=None):
        return self.sensor.measure(x, gen)

    def view(self, obs, k):
        return self.post.mean(obs), self.post.std, 1.0, self.post.chi2(obs)

    def refine(self, mean, f, k):
        return mean + f


class CleanFront:
    """Noise-free pixels: the ceiling for this tile size, label set and network."""
    K = 1
    phi = None

    def __init__(self, C, mu, eig, device="cpu"):
        self.device = torch.device(device)
        self.post = bayes.CameraPosterior(C, mu, 1e-5, eig, device)

    def observe(self, x, gen=None, rows=None):
        return x

    def view(self, obs, k):
        return obs, torch.zeros(obs.shape[1], device=obs.device), 1.0, self.post.chi2(obs)

    def refine(self, mean, f, k):
        return mean + f


def augment(b: np.ndarray, rng) -> np.ndarray:
    if rng.random() < 0.5: b = b[:, ::-1]
    if rng.random() < 0.5: b = b[:, :, ::-1]
    return b


def _save(path, step, cfg, net, opt, sched, rng, gen, dev):
    """Write everything that decides what the next step does, then swap the file in whole."""
    state = dict(step=step, cfg=cfg, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                 numpy=rng.bit_generator.state, torch=torch.get_rng_state(), gen=gen.get_state(),
                 cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def _resume(path, cfg, net, opt, sched, rng, gen) -> int:
    s = torch.load(path, map_location="cpu", weights_only=True)
    if s["cfg"] != cfg:
        raise ValueError(f"{path} belongs to a different run: {s['cfg']} instead of {cfg}")
    net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
    rng.bit_generator.state = s["numpy"]; torch.set_rng_state(s["torch"]); gen.set_state(s["gen"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state_all(s["cuda"])
    return s["step"]


def train(fronts, tiles: Tiles, tex: float, steps=700, batch=32, lr=2e-3, lam=0.0, seed=0, device="cpu", amp=False,
          log_every=0, log_path=None, ckpt=None, ckpt_every=0):
    """One network for all fronts in the list (e.g. several photon levels) and all their stages.

    Half of every batch is defective: real training defects and drawn ones, in equal parts.
    Fabrics are drawn first and evenly, and each defective tile is matched by a normal tile
    of the same fabric. Without this the network learns which fabric has most defects.
    lam > 0 also trains the image correction; inspection alone does not need it.

    The number of steps is fixed and the weights of the last step are returned. `tiles` are training
    tiles; no test data reaches this function, so no epoch can be chosen by a test score.

    log_every > 0 writes one JSON line (step, loss, lr, phi, stage) to log_path, or prints it.
    ckpt names a checkpoint file. It is rewritten every ckpt_every steps and at the end, and an existing
    file is resumed from: weights, optimiser, schedule and every random state, so n steps equal k steps
    plus n - k after a restart.
    """
    dev, cfg = torch.device(device), dict(steps=steps, batch=batch, lr=lr, lam=lam, seed=seed)
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    gen = generator(dev, seed + 1)
    net = StageNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    start = _resume(ckpt, cfg, net, opt, sched, rng, gen) if ckpt and os.path.exists(ckpt) else 0
    neg = {f: np.flatnonzero((tiles.y == 0) & (tiles.fabric == f)) for f in np.unique(tiles.fabric)}
    pos = {f: np.flatnonzero((tiles.y == 1) & (tiles.fabric == f)) for f in neg}
    codes, sick = list(neg), [f for f in pos if len(pos[f])]
    t0 = time.time()
    for it in range(start, steps):
        h = batch // 2
        nr = h // 2 if sick else 0
        fr, fd = rng.choice(sick, nr) if nr else [], rng.choice(codes, h - nr)
        r = [tiles.x[rng.choice(pos[f])] for f in fr]
        d = [synth_defect(tiles.x[rng.choice(neg[f])], rng) for f in fd]
        a = [tiles.x[rng.choice(neg[f])] for f in [*fr, *fd]]          # same fabrics as the defects
        x = torch.from_numpy(augment(np.stack([*a, *r, *d]), rng).copy()).flatten(1).to(dev)
        y = torch.cat([torch.zeros(h), torch.ones(h)]).to(dev)
        f = fronts[rng.integers(len(fronts))]
        k = int(rng.integers(f.K))
        mean, std, frac, chi = f.view(f.observe(x, gen), k)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logit, corr = net(mean, std, tex, stage_info(std, tex, frac, chi), correct=lam > 0)
        loss = F.binary_cross_entropy_with_logits(logit.float(), y)
        if lam > 0:
            loss = loss + lam * F.mse_loss(f.refine(mean, corr.float(), k), x) / tex ** 2
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if log_every and it % log_every == 0:
            line = json.dumps(dict(step=it, loss=loss.item(), lr=sched.get_last_lr()[0],
                                   phi=None if f.phi is None else float(f.phi), stage=k))
            if log_path:
                with open(log_path, "a") as fh:
                    fh.write(line + "\n")
            else:
                print(line, f"{time.time() - t0:.0f}s", flush=True)
        if ckpt and ckpt_every and ((it + 1) % ckpt_every == 0 or it + 1 == steps):
            _save(ckpt, it + 1, cfg, net, opt, sched, rng, gen, dev)
    return net.eval()


@torch.no_grad()
def score(net, front, x: np.ndarray, tex: float, seed=0, rows=None, batch=256, want_rec=False):
    """(n, K) defect scores at every stage, the non-learned chi2 score, and reconstructions.

    The network and the front end must be on the same device."""
    gen = generator(front.device, seed)
    S, Q, R = [], [], []
    for i in range(0, len(x), batch):
        b = torch.from_numpy(x[i:i + batch].reshape(len(x[i:i + batch]), -1)).to(front.device)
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
    cat = lambda L: torch.cat(L).cpu().numpy() if L else None
    return cat(S), cat(Q), cat(R)
