"""Closed-form Gaussian posterior after any number of patterns.

Prior: x ~ N(mu, C) with C estimated on defect-free fabric. Measurement: y = W x + n,
var(n) = r for every pattern (complementary detection makes it constant). Then

    G_k = C W_k' (W_k C W_k' + r I)^-1
    mean_k = mu + G_k (y_k - W_k mu)
    cov_k  = (I - G_k W_k) C

The posterior standard deviation is a real uncertainty: it depends on the photon
count and on which patterns were shown, and it shrinks as either grows. It replaces
the evidential head of the earlier model, whose output did not respond to its input.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve


def fabric_prior(tiles: np.ndarray, ridge: float = 1e-6):
    """tiles: (n, N) defect-free reflectance. Returns mean level, covariance, mean reflectance.

    Texture covariance is estimated about each tile's own level and the level itself is
    given a separate variance, so a new fabric with another shade is not an outlier.
    """
    level = tiles.mean(1, keepdims=True)
    ac = tiles - level
    N = tiles.shape[1]
    C = (ac.T @ ac / len(ac)).astype(np.float64)
    C += max(float(level.var()), 0.05 ** 2) + ridge * np.eye(N)
    return float(level.mean()), C, float((ac ** 2).mean())


class StagePosterior:
    """Posterior mean, std and whitened residual for each stage k (first M_k patterns).

    The factors are built once in float64 on the CPU (a Cholesky factor of a nearly singular matrix is the
    one place float32 fails) and applied in float32 on `device`.
    """

    def __init__(self, C: np.ndarray, mu: float, rows: torch.Tensor, noise_var: float, stages, device="cpu"):
        W = rows.double().cpu().numpy()
        self.mu, self.stages = mu, tuple(stages)
        self.G, self.std, self.L = [], [], []
        self.rows = rows.to(device)
        for m in self.stages:
            Wk = W[:m]
            CW = C @ Wk.T
            K = Wk @ CW
            K[np.diag_indices(m)] += noise_var
            cf = cho_factor(K, lower=True)
            G = cho_solve(cf, CW.T).T
            var = np.clip(np.diag(C) - np.einsum("ij,ij->i", G, CW), 0, None)
            self.G.append(torch.from_numpy(G.astype(np.float32)).to(device))
            self.std.append(torch.from_numpy(np.sqrt(var).astype(np.float32)).to(device))
            Li = np.linalg.inv(np.tril(cf[0]))
            self.L.append(torch.from_numpy(Li.astype(np.float32)).to(device))

    def innovation(self, y: torch.Tensor, k: int) -> torch.Tensor:
        m = self.stages[k]
        return y[:, :m] - self.mu * self.rows[:m].sum(1)

    def mean(self, y: torch.Tensor, k: int) -> torch.Tensor:
        return self.mu + self.innovation(y, k) @ self.G[k].T

    def chi2(self, y: torch.Tensor, k: int, skip_level: bool = True) -> torch.Tensor:
        """Mahalanobis distance per pattern under 'normal fabric + noise' (mean 1 if normal)."""
        z = self.innovation(y, k) @ self.L[k].T
        return (z[:, 1:] if skip_level else z).pow(2).mean(1)

    def refine(self, mean: torch.Tensor, f: torch.Tensor, k: int) -> torch.Tensor:
        """Add a learned correction only where the data are silent: mean + (I - G W) f."""
        m = self.stages[k]
        return mean + f - (f @ self.rows[:m].T) @ self.G[k].T


class CameraPosterior:
    """The same Gaussian prior applied to a camera image, so priors never favour one sensor."""

    def __init__(self, C: np.ndarray, mu: float, noise_var: float, eig=None, device="cpu"):
        lam, V = eig if eig is not None else np.linalg.eigh(C)
        g = np.clip(lam, 0, None) / (np.clip(lam, 0, None) + noise_var)
        self.mu = mu
        to = lambda a: torch.from_numpy(a.astype(np.float32)).to(device)
        self.w = to(1.0 / (np.clip(lam, 0, None) + noise_var))
        self.V = to(V)
        self.g = to(g)
        var = np.einsum("ij,j,ij->i", V, np.clip(lam, 0, None) * (1 - g), V)
        self.std = to(np.sqrt(np.clip(var, 0, None)))

    def mean(self, z: torch.Tensor) -> torch.Tensor:
        return self.mu + (((z - self.mu) @ self.V) * self.g) @ self.V.T

    def chi2(self, z: torch.Tensor) -> torch.Tensor:
        """Same normal-fabric distance as StagePosterior.chi2, for a camera image (level removed)."""
        e = (z - z.mean(1, keepdim=True)) @ self.V
        return (e.pow(2) * self.w).mean(1)
