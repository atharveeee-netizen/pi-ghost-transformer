"""Sequential likelihood-ratio test: the classical answer to "when can I stop looking".

After the first m patterns the innovation r = y - mu W 1 is Gaussian under both hypotheses:

    normal     r ~ N(0, K0),  K0 = W C W' + noise I
    defective  r ~ N(0, K1),  K1 = W (C + Cd) W' + noise I

where Cd is the second moment of drawn defects (patterns.FabricModel.C_defect), the same drawn defects the
networks train on. The score is log p(r | defective) - log p(r | normal), so it grows with the evidence for a defect:

    0.5 r'(K0^-1 - K1^-1) r + 0.5 (logdet K0 - logdet K1)

The patterns of stage m are the first m rows, so K_m is the leading m x m block of the full matrix: the two large
products W C W' and W Cd W' are formed once per front end, and each stage only factorises its own block.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular

from .. import engine
from ..patterns import FabricModel


class SequentialTest:
    name = "sequential"

    def __init__(self, model: FabricModel):
        self.model, self._factors = model, {}

    def fit(self, fronts, tiles):
        """Builds the two covariance models for each front end. Uses no tile: the model already holds the training fit."""
        for f in fronts:
            self._get(f)
        return self

    def _get(self, front):
        base = getattr(front, "base", front)            # a robustness wrapper shares the model of the front it wraps
        if not isinstance(base, engine.SpiFront):
            raise TypeError("the sequential test reads single-pixel measurements")
        front = base
        if front not in self._factors:
            W = front.post.rows.double().cpu().numpy()
            C, Cd = self.model.C.astype(np.float64), self.model.C_defect.astype(np.float64)
            K0 = W @ C @ W.T
            K1 = K0 + W @ Cd @ W.T
            K0[np.diag_indices(len(W))] += front.noise_var
            K1[np.diag_indices(len(W))] += front.noise_var
            per_stage = []
            for m in front.post.stages:
                parts = []
                for K in (K0, K1):
                    L = cholesky(K[:m, :m], lower=True)
                    Li = solve_triangular(L, np.eye(m), lower=True)
                    parts.append((torch.from_numpy(Li.astype(np.float32)).to(front.device), 2 * np.log(np.diag(L)).sum()))
                per_stage.append(parts)
            self._factors[front] = per_stage
        return self._factors[front]

    def llr(self, front, obs: torch.Tensor) -> torch.Tensor:
        """(n, K) log-likelihood ratios of the measurements `obs`, one column per stage."""
        cols = []
        for k, ((L0i, ld0), (L1i, ld1)) in enumerate(self._get(front)):
            r = front.post.innovation(obs, k)
            cols.append(0.5 * ((r @ L0i.T).pow(2).sum(1) - (r @ L1i.T).pow(2).sum(1)) + 0.5 * (ld0 - ld1))
        return torch.stack(cols, 1)

    @torch.no_grad()
    def scores(self, front, x: np.ndarray, seed: int = 0, batch: int = 256) -> np.ndarray:
        return torch.cat([self.llr(front, obs) for _, obs in engine.observations(front, x, seed, batch)]).cpu().numpy()
