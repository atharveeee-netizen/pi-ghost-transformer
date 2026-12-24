"""Baselines behind one interface, so every comparison uses the same light, tiles and sampling.

    b = make("sequential", model=fabric_model).fit(fronts, tiles)
    s = b.scores(front, x, seed=0)        # (n, K) array, larger = more likely defective, one column per stage

`fit` receives training tiles only; no baseline has a place to put a test tile. A baseline that needs no fitting
(the chi2 statistic) still has `fit`, so a runner treats all of them alike.

    chi2            no training    the statistic the networks must beat (any front end)
    sequential      no training    log-likelihood ratio of defective against normal, single-pixel fronts
    patchcore       no training    nearest-patch distance on ImageNet features, camera fronts
    raw_counts      trained        MLP on the standardised measurements in their fixed order, single-pixel fronts
    pattern_tokens  trained        transformer on (pattern, measurement) tokens, single-pixel fronts
"""
from __future__ import annotations

NAMES = ("chi2", "sequential", "patchcore", "raw_counts", "pattern_tokens")


def make(name: str, **kw):
    """The baseline called `name`; keyword arguments go to its constructor."""
    if name == "chi2":
        from .chi2 import Chi2Statistic as B
    elif name == "sequential":
        from .sequential import SequentialTest as B
    elif name == "patchcore":
        from .patchcore import PatchCore as B
    elif name in ("raw_counts", "pattern_tokens"):
        from .learned import Learned
        return Learned(name, **kw)
    else:
        raise ValueError(f"unknown baseline {name!r}; choose from {NAMES}")
    return B(**kw)
