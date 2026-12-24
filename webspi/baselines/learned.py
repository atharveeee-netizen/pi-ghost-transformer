"""The two learned baselines, which never see the Gaussian posterior or chi2: only the measurements.

raw_counts      an MLP on the standardised measurements in the order they were taken, plus which stage this is.
pattern_tokens  a transformer whose tokens join each pattern (its Walsh index) with its measurement, so it knows
                which pattern gave which value. This is the nearest thing to recent ghost-imaging transformers.

Both use the same loop, the same batches (engine.Sampler) and the same optimiser as the main network: they are
trained through engine.train(head=...). Standardising uses the mean and std of each pattern's measurement over
normal TRAINING tiles seen through the same front end; it does not use the prior covariance.

Sizes are chosen to be near the main network (about 237k weights at 32 patterns); tests/v2/test_baselines.py pins that.
Both are for single-pixel front ends. A raw-count net reads pattern j from slot j, so fronts whose pattern order
differs (the order is set per light level) are told apart only by the log-light condition; the token model is not
affected, since each token carries its own pattern.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .. import engine


def hadamard_index(rows: torch.Tensor) -> torch.Tensor:
    """Walsh index of each +-1 row of a natural-order Hadamard matrix: bit b of the index is the sign at column 2**b."""
    M, N = rows.shape
    nbits = N.bit_length() - 1
    if 1 << nbits != N:
        raise ValueError(f"{N} pixels is not a power of two")
    idx = sum((rows[:, 1 << b] < 0).long() << b for b in range(nbits))
    j = torch.arange(N, device=rows.device)
    parity = sum(((idx[:, None] >> b) & (j[None] >> b) & 1) for b in range(nbits)) % 2
    if not torch.equal(1 - 2 * parity.to(rows.dtype), rows):
        raise ValueError("rows are not rows of the natural-order Hadamard matrix")
    return idx


@torch.no_grad()
def measurement_stats(front, tiles, n: int = 512, seed: int = 0):
    """Mean and std of every pattern's measurement over normal training tiles, as two (M,) CPU tensors."""
    pick = np.random.default_rng(seed).permutation(np.flatnonzero(tiles.y == 0))[:n]
    y = torch.cat([obs for _, obs in engine.observations(front, tiles.x[pick], seed, 256)])
    return y.mean(0).cpu(), y.std(0).clamp(min=1e-6).cpu()


class RawCountNet(nn.Module):
    """MLP on [standardised measurements padded to M, which of them are present, condition]."""

    def __init__(self, M: int, hidden: int = 384):
        super().__init__()
        self.M = M
        self.mlp = nn.Sequential(nn.Linear(2 * M + 2, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor, idx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """z: (B, m) standardised measurements of the first m patterns; idx is unused (the slot is the identity)."""
        B, m = z.shape
        x = z.new_zeros(B, 2 * self.M)
        x[:, :m], x[:, self.M:self.M + m] = z, 1.0
        return self.mlp(torch.cat([x, cond], 1)).squeeze(1)


class PatternTokenNet(nn.Module):
    """Transformer on tokens = row-frequency + column-frequency embedding of the pattern + its value + the condition."""

    def __init__(self, side: int, d: int = 96, heads: int = 4, layers: int = 3, ff: int = 192):
        super().__init__()
        self.side = side
        self.row, self.col = nn.Embedding(side, d), nn.Embedding(side, d)
        self.value, self.cond = nn.Linear(1, d), nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, z: torch.Tensor, idx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """z: (B, m) standardised measurements; idx: (m,) Walsh index of the pattern behind each one."""
        pattern = self.row(idx // self.side) + self.col(idx % self.side)             # (m, d)
        h = pattern[None] + self.value(z[..., None]) + self.cond(cond)[:, None]
        return self.out(self.encoder(h).mean(1)).squeeze(1)


class _Head:
    """What engine.train needs (.net and .logits), plus .inputs, which tests use to see what the model is given."""

    def __init__(self, fronts, tiles, seed: int = 0):
        if not all(isinstance(f, engine.SpiFront) for f in fronts):
            raise TypeError("this baseline reads single-pixel measurements")
        self.stats = {f: measurement_stats(f, tiles, seed=seed) for f in fronts}
        self.index = {f: hadamard_index(f.post.rows) for f in fronts}                  # checked once, not every step
        with torch.random.fork_rng(devices=[]):          # own weights from own seed, global random state untouched
            torch.manual_seed(seed)
            self.net = self.build(fronts)

    def inputs(self, f, obs, k):
        """(standardised measurements of stage k, Walsh index of each, condition) for one front end."""
        m = f.post.stages[k]
        mean, std = (t[:m].to(obs.device) for t in self.stats[f])
        z = (obs[:, :m] - mean) / std
        cond = torch.tensor([[float(np.log10(f.phi)) - 4.0, m / f.sensor.M]], device=obs.device).expand(len(z), 2)
        return z, self.index[f][:m], cond

    def logits(self, f, obs, k, x, amp):
        z, idx, cond = self.inputs(f, obs, k)
        with torch.autocast(f.device.type, dtype=torch.bfloat16, enabled=amp):
            return self.net(z, idx, cond).float(), 0.0


class RawCountHead(_Head):
    def build(self, fronts):
        return RawCountNet(max(f.sensor.M for f in fronts))


class PatternTokenHead(_Head):
    def build(self, fronts):
        return PatternTokenNet(int(round(fronts[0].post.rows.shape[1] ** 0.5)))


HEADS = {"raw_counts": RawCountHead, "pattern_tokens": PatternTokenHead}


class Learned:
    """A trained baseline with the common interface. Training is engine.train, so it resumes from a checkpoint too."""

    def __init__(self, kind: str, steps: int = 700, batch: int = 32, lr: float = 2e-3, seed: int = 0, device="cpu",
                 amp: bool = False, **train_kw):
        if kind not in HEADS:
            raise ValueError(f"unknown learned baseline {kind!r}; choose from {tuple(HEADS)}")
        self.name, self.head = kind, None
        self.kw = dict(steps=steps, batch=batch, lr=lr, seed=seed, device=device, amp=amp, **train_kw)

    def fit(self, fronts, tiles):
        self.head = HEADS[self.name](fronts, tiles, self.kw["seed"])
        engine.train(fronts, tiles, None, head=self.head, **self.kw)
        return self

    def scores(self, front, x: np.ndarray, seed: int = 0, batch: int = 256) -> np.ndarray:
        return engine.score_head(self.head, front, x, seed, batch)
