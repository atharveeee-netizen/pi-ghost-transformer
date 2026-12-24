"""One small network for every stage, photon level and sensor.

Input: posterior mean (tile level removed), posterior std, both in units of the fabric's
texture std, plus stage_info. Output: a defect logit and a
correction that StagePosterior.refine adds only where the measurements are silent.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, c: int, cond: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1)
        self.film = nn.Linear(cond, 2 * c)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, h, e):
        a, b = self.film(e)[..., None, None].chunk(2, 1)
        r = self.c1(F.gelu(self.n1(h)))
        return h + self.c2(F.gelu(self.n2(r) * (1 + a) + b))


class StageNet(nn.Module):
    """width: channels of the first layer. The three flags are the ablations and the fallback of TRAINING_PLAN.md:
    use_std=False hides the posterior std, use_chi2=False hides the chi2 input, residual=True makes the logit
    4 log chi2 plus a correction that starts at zero (so the network starts out equal to the statistic)."""

    def __init__(self, width: int = 16, cond: int = 32, residual: bool = False, use_chi2: bool = True, use_std: bool = True):
        super().__init__()
        if residual and not use_chi2:
            raise ValueError("a residual head corrects log chi2, so it needs the chi2 input")
        self.residual, self.use_chi2, self.use_std = residual, use_chi2, use_std
        w = width
        self.embed = nn.Sequential(nn.Linear(3, cond), nn.GELU(), nn.Linear(cond, cond))
        self.stem = nn.Conv2d(2, w, 3, padding=1)
        self.down1, self.b1 = nn.Conv2d(w, 2 * w, 4, 2, 1), Block(2 * w, cond)
        self.down2, self.b2 = nn.Conv2d(2 * w, 4 * w, 4, 2, 1), Block(4 * w, cond)
        self.b3 = Block(4 * w, cond)
        self.cls = nn.Sequential(nn.Linear(8 * w + 1, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.up = nn.Conv2d(4 * w, 4 * w, 1)
        self.rec = nn.Sequential(nn.Conv2d(w + w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 1, 3, padding=1))
        nn.init.zeros_(self.rec[-1].weight); nn.init.zeros_(self.rec[-1].bias)
        if residual:
            nn.init.zeros_(self.cls[-1].weight); nn.init.zeros_(self.cls[-1].bias)

    def forward(self, mean, std, tex: float, info, correct: bool = True):
        """mean: (B, N); std: (N,); tex: texture std; info: (B, 3) from stage_info.

        correct=False skips the image correction, which a pass/fail decision does not need.
        """
        B, N = mean.shape
        s = int(N ** 0.5)
        base = info[:, 2]
        if not self.use_std:
            std, info = torch.zeros_like(std), info * info.new_tensor([0.0, 1.0, 1.0])
        if not self.use_chi2:
            info = info * info.new_tensor([1.0, 1.0, 0.0])
        lvl = mean.mean(1, keepdim=True)
        h = torch.stack([(mean - lvl) / tex, (std / tex).expand(B, N)], 1).view(B, 2, s, s)
        e = self.embed(info)
        h0 = F.gelu(self.stem(h))
        h2 = self.b3(self.b2(self.down2(self.b1(self.down1(h0), e)), e), e)
        logit = self.cls(torch.cat([h2.mean((2, 3)), h2.amax((2, 3)), info[:, 2:]], 1)).squeeze(1)
        if self.residual:
            logit = base + logit
        if not correct:
            return logit, None
        u = F.pixel_shuffle(self.up(h2), 2)
        u = F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False)
        corr = self.rec(torch.cat([h0, u], 1)).view(B, N) * tex
        return logit, corr


def stage_info(std: torch.Tensor, tex: float, frac: float, chi2: torch.Tensor) -> torch.Tensor:
    """Per tile: mean posterior std, share of patterns shown, log distance from normal fabric.

    The distance is the non-learned detector. Handing it to the network keeps the network
    from falling below it when light is too scarce for any visible feature.
    """
    B = len(chi2)
    a = torch.tensor([[float(std.mean()) / tex, frac]], device=chi2.device).expand(B, 2)
    return torch.cat([a, 4 * torch.log(chi2.clamp(min=1e-3))[:, None]], 1)
