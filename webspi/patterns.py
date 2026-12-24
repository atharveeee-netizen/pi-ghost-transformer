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


ORDERS = ("task", "variance", "random")


def ordered_rows(m: FabricModel, phi: float, M: int, order: str = "task", detector=None, web=None, seed: int = 0) -> torch.Tensor:
    """The first M patterns in the named order: task (the default), fabric variance, or random (open pattern first)."""
    if order == "task":
        return task_rows(m, phi, M, detector, web)
    H = hadamard_matrix(m.C.shape[0])
    if order == "variance":
        o = order_by_fabric_variance(H, m.C.astype(np.float32))
    elif order == "random":
        o = np.r_[0, 1 + np.random.default_rng(seed).permutation(len(H) - 1)]
    else:
        raise ValueError(f"order must be one of {ORDERS}")
    return torch.from_numpy(H[o[:M]])


def camera_task_rows(m: FabricModel, phi: float, M: int, read_noise: float, light: str) -> torch.Tensor:
    """The camera's own first M features in task order, as (M, N) rows of +-1.

    Each pixel of the camera image has the noise of `LineScan.variance`; a Hadamard feature of N pixels has N times
    that, and the order is set for this noise exactly as the single pixel's order is set for its own (task_rows).
    """
    from . import optics
    N = m.C.shape[0]
    cam = optics.LineScan(phi, read_noise, light, int(round(N ** 0.5)))
    H = hadamard_matrix(N)
    return torch.from_numpy(H[order_by_task(H, m.C.astype(np.float32), m.C_defect, N * cam.variance(m.xbar))[:M]])


def _best_count(train: Tiles, candidates, seed: int, chi2_scores) -> int:
    """The count with the best mean AUROC of `chi2_scores(model, held_out_x, M)`, leaving one TRAINING fabric out in turn.

    The prior and the task order are fitted on the other fabrics only, and the count is judged on the left-out one.
    A tie goes to the smaller count, which needs a slower mirror.
    """
    fabrics = [f for f in np.unique(train.fabric) if ((train.fabric == f) & (train.y == 1)).any()]
    if len(np.unique(train.fabric)) < 2 or not fabrics:
        raise ValueError("needs at least two training fabrics, one of them with defects")
    scores = np.full((len(candidates), len(fabrics)), np.nan)
    for j, f in enumerate(fabrics):
        m = fit_fabric(train[train.fabric != f], np.random.default_rng(seed))
        held = train[train.fabric == f]
        x = torch.from_numpy(held.x.reshape(len(held), -1))
        for i, M in enumerate(candidates):
            scores[i, j] = auroc(held.y, chi2_scores(m, x, M))
    return int(candidates[int(np.argmax(scores.mean(1)))])


def select_pattern_count(train: Tiles, phi: float, candidates=COUNTS, detector=None, web=None, seed: int = 0) -> int:
    """The single pixel's pattern count at this light level, judged by the non-learned chi2 detector on training fabrics."""
    from . import detectors, optics
    detector, web = detector or detectors.COUNTING, web or detectors.Web()

    def chi2(m, x, M):
        rows = task_rows(m, phi, M, detector, web)
        s = optics.SinglePixel(phi, rows, **detector.sensor_args(M, web))
        post = bayes.StagePosterior(m.C, m.mu, rows, s.variance(m.xbar), (M,))
        return post.chi2(s.measure(x, torch.Generator().manual_seed(seed)), 0).numpy()
    return _best_count(train, candidates, seed, chi2)


def select_camera_feature_count(train: Tiles, phi: float, read_noise: float, light: str, candidates=COUNTS, seed: int = 0) -> int:
    """The same choice for a camera's number of task-ordered features: the same candidates, folds and statistic."""
    from . import optics
    def chi2(m, x, M):
        rows = camera_task_rows(m, phi, M, read_noise, light)
        cam = optics.LineScan(phi, read_noise, light, int(round(m.C.shape[0] ** 0.5)))
        post = bayes.StagePosterior(m.C, m.mu, rows, m.C.shape[0] * cam.variance(m.xbar), (M,))
        return post.chi2(cam.measure(x, torch.Generator().manual_seed(seed)) @ rows.T, 0).numpy()
    return _best_count(train, candidates, seed, chi2)
