"""Metrics that cannot be won by a flat image, with intervals over independent units."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def texture_nmse(x: np.ndarray, xhat: np.ndarray) -> np.ndarray:
    """Per-tile error after removing each tile's level, divided by the texture's own energy.

    1.0 is what a perfectly guessed flat image scores. PSNR hides this: on smooth fabric a
    flat image already reaches 20 to 30 dB.
    """
    a = x - x.mean(1, keepdims=True)
    b = xhat - xhat.mean(1, keepdims=True)
    return ((a - b) ** 2).sum(1) / (a ** 2).sum(1)


def psnr(x: np.ndarray, xhat: np.ndarray) -> np.ndarray:
    """Per image, never pooled over a batch."""
    return -10 * np.log10(((x - xhat) ** 2).mean(1))


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    p, n = int((y == 1).sum()), int((y == 0).sum())
    if p == 0 or n == 0:
        return float("nan")
    return float((rankdata(s)[y == 1].sum() - p * (p + 1) / 2) / (p * n))


def cluster_bootstrap(fn, groups: np.ndarray, strata: np.ndarray, B: int = 1000, seed: int = 0):
    """95% interval of fn(index array), resampling whole source images within strata."""
    rng = np.random.default_rng(seed)
    by = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    st = {}
    for g, i in by.items():
        st.setdefault(strata[i].max(), []).append(g)
    vals = []
    for _ in range(B):
        idx = np.concatenate([by[g] for gs in st.values() for g in rng.choice(gs, len(gs))])
        vals.append(fn(idx))
    v = np.array(vals, float)
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def image_level(y: np.ndarray, s: np.ndarray, image: np.ndarray):
    """One label and one score per source image: its worst tile. For data that only say which images are defective."""
    ids = np.unique(image)
    return (np.array([y[image == i].max() for i in ids]), np.array([s[image == i].max() for i in ids]), ids)
