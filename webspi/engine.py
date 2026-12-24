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
        self.noise_var = self.sensor.variance(xbar)         # of one difference y; baselines build their own models from it
        self.post = bayes.StagePosterior(C, mu, rows, self.noise_var, stages, device)
        self.K = len(stages)

    def observe(self, x, gen=None, rows=None):
        return self.sensor.measure(x, gen, rows=rows)

    def view(self, obs, k):
        return self.post.mean(obs, k), self.post.std[k], self.post.stages[k] / self.sensor.M, self.post.chi2(obs, k)

    def refine(self, mean, f, k):
        return self.post.refine(mean, f, k)


class FeatureCameraFront:
    """Line-scan camera read through its own M task-ordered features: the camera counterpart of SpiFront.

    The single pixel is judged on its best few features, so the camera is too: its image is projected on M
    task-ordered Hadamard rows (patterns.camera_task_rows) and the same Gaussian posterior and chi2 are applied to
    those M numbers, exactly as scripts/v2/matched_subspace.py does. One stage: the camera has no partial result.
    `observe` returns the camera image; the features are taken in `view`.
    """
    K = 1

    def __init__(self, phi, C, mu, xbar, read_noise, light, rows, side=64, device="cpu"):
        self.phi, self.device = phi, torch.device(device)
        self.sensor = optics.LineScan(phi, read_noise, light, side)
        self.noise_var = rows.shape[1] * self.sensor.variance(xbar)         # of a +-1 feature of the whole image
        self.post = bayes.StagePosterior(C, mu, rows, self.noise_var, (rows.shape[0],), device)

    def observe(self, x, gen=None, rows=None):
        return self.sensor.measure(x, gen)

    def view(self, obs, k):
        y = obs @ self.post.rows.T
        return self.post.mean(y, 0), self.post.std[0], 1.0, self.post.chi2(y, 0)

    def refine(self, mean, f, k):
        return self.post.refine(mean, f, 0)


class CameraFront:
    """LEGACY whole-image camera: its chi2 uses every pixel, while the single pixel's uses its best few features.

    Kept because the saved 512-pattern results were made with it. New runs use FeatureCameraFront, which is the
    fair counterpart; this one would hand the camera's network a weaker input than the single pixel's.
    One stage: the camera has no partial result."""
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


class Sampler:
    """Half-defective batches, matched by fabric: the sampling every learned model in this package trains on.

    Fabrics are drawn first and evenly, and each defective tile is matched by a normal tile of the same
    fabric. Without this a network learns which fabric has most defects. Defective tiles are real training
    defects and drawn ones in equal parts (all drawn if the training fabrics have no labelled defect).
    """

    def __init__(self, tiles: Tiles, batch: int, match: bool = True):
        self.tiles, self.h, self.match = tiles, batch // 2, match          # match=False is the "no fabric match" ablation
        self.any_neg = np.flatnonzero(tiles.y == 0)
        self.neg = {f: np.flatnonzero((tiles.y == 0) & (tiles.fabric == f)) for f in np.unique(tiles.fabric)}
        self.pos = {f: np.flatnonzero((tiles.y == 1) & (tiles.fabric == f)) for f in self.neg}
        self.codes, self.sick = list(self.neg), [f for f in self.pos if len(self.pos[f])]

    def draw(self, rng):
        """(batch, side, side) tiles, h normal then h defective, and their 0/1 labels."""
        t, h = self.tiles, self.h
        nr = h // 2 if self.sick else 0
        fr, fd = rng.choice(self.sick, nr) if nr else [], rng.choice(self.codes, h - nr)
        r = [t.x[rng.choice(self.pos[f])] for f in fr]
        d = [synth_defect(t.x[rng.choice(self.neg[f])], rng) for f in fd]
        a = [t.x[rng.choice(self.neg[f])] if self.match else t.x[rng.choice(self.any_neg)] for f in [*fr, *fd]]
        return augment(np.stack([*a, *r, *d]), rng).copy(), torch.cat([torch.zeros(h), torch.ones(h)])


class StageHead:
    """The main model: StageNet and the way it reads a front end. Other heads (baselines) have the same two members."""

    def __init__(self, tex: float, lam: float = 0.0, **net):
        self.net, self.tex, self.lam = StageNet(**net), tex, lam

    def logits(self, f, obs, k, x, amp):
        """(logit, extra loss). x is only needed for the optional image-correction loss."""
        mean, std, frac, chi = f.view(obs, k)
        with torch.autocast(f.device.type, dtype=torch.bfloat16, enabled=amp):         # the network only
            logit, corr = self.net(mean, std, self.tex, stage_info(std, self.tex, frac, chi), correct=self.lam > 0)
        extra = self.lam * F.mse_loss(f.refine(mean, corr.float(), k), x) / self.tex ** 2 if self.lam > 0 else 0.0
        return logit.float(), extra


def observations(front, x: np.ndarray, seed=0, batch=256, rows=None):
    """Yield (flat tiles, what the front end observes of them), a batch at a time, from one noise stream."""
    gen = generator(front.device, seed)
    for i in range(0, len(x), batch):
        b = torch.from_numpy(x[i:i + batch].reshape(len(x[i:i + batch]), -1)).to(front.device)
        yield b, front.observe(b, gen, rows=rows)


@torch.no_grad()
def score_head(head, front, x: np.ndarray, seed=0, batch=256) -> np.ndarray:
    """(n, K) defect logits of any head, one column per stage."""
    return torch.cat([torch.stack([head.logits(front, obs, k, b, False)[0] for k in range(front.K)], 1)
                      for b, obs in observations(front, x, seed, batch)]).cpu().numpy()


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


def train(fronts, tiles: Tiles, tex: float | None, steps=700, batch=32, lr=2e-3, lam=0.0, seed=0, device="cpu", amp=False,
          log_every=0, log_path=None, ckpt=None, ckpt_every=0, head=None, net_kw=None, match=True):
    """One network for all fronts in the list (e.g. several photon levels) and all their stages.

    Batches come from Sampler. lam > 0 also trains the image correction; inspection alone does not need it.
    head: another model to train with the same loop and sampling (a baseline); it must build its own weights
    from its own seed and offer .net and .logits(front, obs, k, x, amp). The default is StageHead(tex, lam),
    which is the only user of `tex` (texture std); a head that brings its own scaling may be given tex=None.
    net_kw: options of the default StageNet (width, residual, use_chi2, use_std). match=False draws the normal
    half of every batch from any fabric, not from the fabric of its defective partner (an ablation).

    The number of steps is fixed and the weights of the last step are returned. `tiles` are training
    tiles; no test data reaches this function, so no epoch can be chosen by a test score.

    log_every > 0 writes one JSON line (step, loss, lr, phi, stage) to log_path, or prints it.
    ckpt names a checkpoint file. It is rewritten every ckpt_every steps and at the end, and an existing
    file is resumed from: weights, optimiser, schedule and every random state, so n steps equal k steps
    plus n - k after a restart.
    """
    dev, cfg = torch.device(device), dict(steps=steps, batch=batch, lr=lr, lam=lam, seed=seed)
    if net_kw:                                      # only when set, so older checkpoints keep their meaning
        cfg["net"] = dict(net_kw)
    if not match:
        cfg["match"] = False
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    gen = generator(dev, seed + 1)
    head = head or StageHead(tex, lam, **(net_kw or {}))        # builds StageNet here, after the seed, as it always did
    net = head.net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    start = _resume(ckpt, cfg, net, opt, sched, rng, gen) if ckpt and os.path.exists(ckpt) else 0
    sampler, t0 = Sampler(tiles, batch, match), time.time()
    for it in range(start, steps):
        x, y = sampler.draw(rng)
        x, y = torch.from_numpy(x).flatten(1).to(dev), y.to(dev)
        f = fronts[rng.integers(len(fronts))]
        k = int(rng.integers(f.K))
        logit, extra = head.logits(f, f.observe(x, gen), k, x, amp)
        loss = F.binary_cross_entropy_with_logits(logit, y) + extra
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
    S, Q, R = [], [], []
    for _, obs in observations(front, x, seed, batch, rows):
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
