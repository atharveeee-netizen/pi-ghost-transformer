"""Release / keep measuring / flag, with the missed-defect rate controlled at EVERY stage at once.

Why not calibrate each stage separately? If each stage may release a defect with
probability alpha, a tile that is looked at K times can be missed with probability up
to K * alpha. The rule here is calibrated on the whole path instead:

    a defect is missed  <=>  every tile of it scores below t at some stage before being flagged
    S_i = max over its tiles of (min over stages of the normalised score)
    t   = the floor(alpha (n + 1))-th smallest S_i over n calibration defects

If calibration and test defects are exchangeable, P(S_new < t) <= alpha, so the chance
that a new defect is ever released is at most alpha, whatever stage inspection stops at.
The same argument with max over stages on normal tiles bounds false flags by beta.

This is split conformal prediction applied to a path statistic; the guarantee is
marginal, and it is lost when the fabric changes. Measure that loss, do not assume it away.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RELEASE, CONTINUE, FLAG, REFER = 0, 1, 2, 3


def normalise(ref_normal: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per-stage score -> its quantile among normal reference tiles, so stages share a scale.

    Ties and values beyond the reference are ordered by the raw score (tiny slope).
    """
    out = np.empty_like(s, dtype=np.float64)
    for k in range(s.shape[1]):
        r = np.sort(ref_normal[:, k])
        out[:, k] = np.interp(s[:, k], r, np.linspace(0, 1, len(r)))
        sd = r.std() + 1e-12
        out[:, k] += 1e-3 * (np.clip(s[:, k] - r[-1], 0, None) - np.clip(r[0] - s[:, k], 0, None)) / sd
    return out


def min_units(alpha: float) -> int:
    """Fewest calibration units for which `lower_quantile` is finite: floor(alpha (n + 1)) >= 1, i.e. n >= 1 / alpha - 1."""
    return int(np.ceil(1.0 / alpha - 1.0 - 1e-9))


def split_units(units: np.ndarray, parts: int, rng: np.random.Generator) -> list:
    """The distinct units (source images) in random order, cut into `parts` groups of near-equal size.

    Cut the units, never the tiles: tiles of one image are not independent, so an image must be wholly inside
    one part (reference, calibration or evaluation) or calibration would see what evaluation sees.
    """
    return np.array_split(rng.permutation(np.unique(units)), parts)


def one_per_unit(units: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Index of one random member of every distinct unit (in sorted unit order): one independent draw per image."""
    return np.array([rng.choice(np.flatnonzero(units == u)) for u in np.unique(units)], dtype=int)


def group_max(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return np.array([v[groups == g].max() for g in np.unique(groups)])


def lower_quantile(S: np.ndarray, alpha: float) -> float:
    """Largest t with P(S_new < t) <= alpha under exchangeability; -inf if n is too small."""
    k = int(np.floor(alpha * (len(S) + 1)))
    return -np.inf if k < 1 else float(np.sort(S)[k - 1])


@dataclass
class AnyStageRule:
    release_below: float
    flag_above: float
    n_defects: int
    n_normals: int

    @classmethod
    def fit(cls, u_defect, defect_groups, u_normal, normal_groups=None, alpha=0.1, beta=0.05):
        S = group_max(u_defect.min(1), defect_groups)
        m = u_normal.max(1)
        if normal_groups is not None:         # one draw per source image keeps units independent
            rng = np.random.default_rng(0)
            m = np.array([rng.choice(m[normal_groups == g]) for g in np.unique(normal_groups)])
        return cls(lower_quantile(S, alpha), -lower_quantile(-m, beta), len(S), len(m))

    def run(self, u: np.ndarray):
        """u: (n, K) normalised scores. Returns (action, stage index at which it was taken)."""
        n, K = u.shape
        act, at = np.full(n, REFER), np.full(n, K - 1)
        open_ = np.ones(n, bool)
        for k in range(K):
            flag = open_ & (u[:, k] > self.flag_above)
            rel = open_ & ~flag & (u[:, k] < self.release_below)
            act[flag], act[rel] = FLAG, RELEASE
            at[flag | rel] = k
            open_ &= ~(flag | rel)
        return act, at


class PerStageRule(AnyStageRule):
    """Baseline: each stage calibrated on its own at the same alpha and beta (no path control)."""

    @classmethod
    def fit(cls, u_defect, defect_groups, u_normal, normal_groups=None, alpha=0.1, beta=0.05):
        K = u_defect.shape[1]
        lo = np.array([lower_quantile(group_max(u_defect[:, k], defect_groups), alpha) for k in range(K)])
        hi = np.array([-lower_quantile(-u_normal[:, k], beta) for k in range(K)])
        r = cls(0.0, 0.0, len(np.unique(defect_groups)), len(u_normal))
        r.release_below, r.flag_above = lo, hi
        return r

    def run(self, u):
        z = np.where(u < self.release_below, -1.0, np.where(u > self.flag_above, 1.0, 0.0))
        return AnyStageRule(-0.5, 0.5, 0, 0).run(z)


def missed(act: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """One entry per defect: True if every one of its tiles was released."""
    return np.array([(act[groups == g] == RELEASE).all() for g in np.unique(groups)])
