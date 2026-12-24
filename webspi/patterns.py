"""Pattern sets: the Hadamard rows, the order they are shown in, and how many to show.

Every choice here is made from TRAINING tiles. No function in this module accepts a test tile.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from scipy.linalg import hadamard

from . import bayes
from .data import Tiles, synth_defect
from .metrics import auroc

COUNTS = (8, 16, 32, 64, 128)           # pattern counts that may share the light of one tile
_SEEN = {}                              # content hash -> projections, see pattern_variance


@lru_cache(maxsize=4)
def _hadamard(n: int) -> np.ndarray:
    return hadamard(n).astype(np.float32)


def hadamard_matrix(n: int) -> np.ndarray:
    """Separable 2-D Walsh-Hadamard rows for a sqrt(n) x sqrt(n) tile, entries +-1. A fresh array each call."""
    return _hadamard(n).copy()


def pattern_variance(H: np.ndarray, C: np.ndarray) -> np.ndarray:
    """h' C h for every row h of H.

    The 4096 x 4096 product costs about 70 GFLOP, and the order is asked for once per light level
    and pattern count with the same covariance, so the result is kept, keyed on the contents.
    """
    key = (H.shape, C.dtype.str) + tuple(hashlib.blake2b(np.ascontiguousarray(a), digest_size=16).digest() for a in (H, C))
    if key not in _SEEN:
        if len(_SEEN) >= 8:
            _SEEN.pop(next(iter(_SEEN)))
        _SEEN[key] = np.einsum("ij,ij->i", H @ C, H)
    return _SEEN[key]


def order_by_fabric_variance(H: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Row order: the all-open pattern first, then largest variance over normal fabric."""
    o = np.argsort(-pattern_variance(H, C))
    return np.r_[0, o[o != 0]]


def order_by_task(H: np.ndarray, C_normal: np.ndarray, C_defect: np.ndarray, noise_var: float) -> np.ndarray:
    """Row order by single-pattern defect contrast: defect variance / (fabric variance + noise)."""
    o = np.argsort(-(pattern_variance(H, C_defect) / (pattern_variance(H, C_normal) + noise_var)))
    return np.r_[0, o[o != 0]]


def halvings(M: int) -> tuple:
    """Stages at which a decision is possible: the pattern count halved down to 8, at most five stages."""
    return tuple(m for m in (8, 16, 32, 64, 128, 256, 512) if m <= M)[-5:]


@dataclass
class FabricModel:
    """What is known about one set of training fabrics: normal texture and drawn defects."""
    mu: float
    C: np.ndarray            # texture covariance of a normal tile
    tex: float               # texture standard deviation
    xbar: float              # mean reflectance
    C_defect: np.ndarray     # covariance of (drawn defect - normal tile)


def fit_fabric(tiles: Tiles, rng: np.random.Generator, max_normal: int = 7000, n_drawn: int = 3000) -> FabricModel:
    n = tiles.x[tiles.y == 0]
    n = n[rng.permutation(len(n))[:max_normal]]
    mu, C, tv = bayes.fabric_prior(n.reshape(len(n), -1))
    d = np.stack([synth_defect(t, rng) - t for t in n[:n_drawn]]).reshape(-1, C.shape[0])
    return FabricModel(mu, C, tv ** 0.5, float(n.mean()), (d.T @ d / len(d)).astype(np.float32))


def task_rows(m: FabricModel, phi: float, M: int, detector=None, web=None) -> torch.Tensor:
    """The first M patterns in task order for this light level, as (M, N) rows of +-1."""
    from . import detectors, optics          # optics imports this module, so these come late
    detector, web = detector or detectors.COUNTING, web or detectors.Web()
    probe = optics.SinglePixel(phi, torch.zeros(M, m.C.shape[0]), **detector.sensor_args(M, web))
    H = hadamard_matrix(m.C.shape[0])
    order = order_by_task(H, m.C.astype(np.float32), m.C_defect, probe.variance(m.xbar))
    return torch.from_numpy(H[order[:M]])


def select_pattern_count(train: Tiles, phi: float, candidates=COUNTS, detector=None, web=None, seed: int = 0) -> int:
    """The pattern count that detects best at this light level, judged on training fabrics only.

    Leave one TRAINING fabric out in turn: fit the prior and the task order on the others, measure the
    left-out fabric through M patterns, and score the non-learned chi2 detector by AUROC. The count with
    the best mean over fabrics wins; a tie goes to the smaller count, which needs a slower mirror.
    """
    from . import detectors, optics
    detector, web = detector or detectors.COUNTING, web or detectors.Web()
    fabrics = [f for f in np.unique(train.fabric) if ((train.fabric == f) & (train.y == 1)).any()]
    if len(np.unique(train.fabric)) < 2 or not fabrics:
        raise ValueError("needs at least two training fabrics, one of them with defects")
    scores = np.full((len(candidates), len(fabrics)), np.nan)
    for j, f in enumerate(fabrics):
        m = fit_fabric(train[train.fabric != f], np.random.default_rng(seed))
        held = train[train.fabric == f]
        x = torch.from_numpy(held.x.reshape(len(held), -1))
        for i, M in enumerate(candidates):
            rows = task_rows(m, phi, M, detector, web)
            s = optics.SinglePixel(phi, rows, **detector.sensor_args(M, web))
            post = bayes.StagePosterior(m.C, m.mu, rows, s.variance(m.xbar), (M,))
            y = s.measure(x, torch.Generator().manual_seed(seed))
            scores[i, j] = auroc(held.y, post.chi2(y, 0).numpy())
    return int(candidates[int(np.argmax(scores.mean(1)))])
