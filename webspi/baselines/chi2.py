"""The non-learned detector: distance from normal fabric. Any network has to beat this."""
from __future__ import annotations

import numpy as np
import torch

from .. import engine


class Chi2Statistic:
    name = "chi2"

    def fit(self, fronts, tiles):
        return self

    @torch.no_grad()
    def scores(self, front, x: np.ndarray, seed: int = 0, batch: int = 256) -> np.ndarray:
        """(n, K) chi2 at every stage: 1 on normal fabric, larger on defects."""
        return torch.cat([torch.stack([front.view(obs, k)[3] for k in range(front.K)], 1)
                          for _, obs in engine.observations(front, x, seed, batch)]).cpu().numpy()
