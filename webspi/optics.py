"""Sensor models that share one photon ledger.

Unit convention (the only one used in this package)
---------------------------------------------------
phi : photoelectrons that ONE pixel of reflectance 1 would give if it were lit and
      detected for the whole time the tile takes to pass (the tile time).

Everything else follows from phi, so two sensors given the same phi are compared
at the same irradiance and the same time. `photoelectrons()` returns what each
sensor really detects, and `tests/v2/test_optics.py` checks it against samples.

Line-scan camera, tile of T rows
    light="flood": the whole tile is lit; each row is exposed for 1/T of the tile time.
    light="line" : the same optical power is squeezed onto the exposed row (T x irradiance).
Single-pixel camera, M patterns, both DMD arms detected
    each pattern lasts 1/M of the tile time; every photon lands in one of two buckets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .patterns import hadamard_matrix, order_by_fabric_variance, order_by_task  # noqa: F401  (old import names)

Q_E = 1.602176634e-19


def amplifier_noise_electrons(i_n: float, window_s: float) -> float:
    """rms electrons from a white current noise i_n [A/sqrt(Hz)] integrated for window_s."""
    return i_n * np.sqrt(window_s / 2.0) / Q_E


def feasible_patterns(f_dmd_hz: float, pixel_m: float, speed_m_s: float, rows: int) -> int:
    """How many patterns fit in the time a tile of `rows` pixels takes to pass."""
    return int(f_dmd_hz * rows * pixel_m / speed_m_s)


@dataclass(frozen=True)
class LineScan:
    phi: float
    read_noise: float            # e- rms per pixel read
    light: str = "flood"         # "flood" or "line"
    rows: int = 64

    @property
    def gain(self) -> float:
        """Electrons per pixel read at reflectance 1."""
        if self.light not in ("flood", "line"):
            raise ValueError(self.light)
        return self.phi / self.rows if self.light == "flood" else self.phi

    def variance(self, xbar: float) -> float:
        """Noise variance of the unbiased reflectance estimate at reflectance xbar."""
        return xbar / self.gain + (self.read_noise / self.gain) ** 2

    def photoelectrons(self, x: torch.Tensor) -> torch.Tensor:
        return self.gain * x.flatten(1).sum(1)

    def measure(self, x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """x: (B, N) reflectance. Returns an unbiased, unclipped estimate of x."""
        n = torch.poisson(self.gain * x.clamp(min=0), generator=gen)
        n = n + self.read_noise * torch.randn(x.shape, generator=gen, device=x.device)
        return n / self.gain


@dataclass(frozen=True)
class SinglePixel:
    phi: float
    rows: torch.Tensor           # (M, N) of +-1, in display order
    bucket_noise: float = 0.0    # e- rms per bucket read, input referred
    dark: float = 0.0            # dark counts per bucket read
    excess: float = 1.0          # excess noise factor F of an APD (1 = photon counting)

    @property
    def M(self) -> int:
        return self.rows.shape[0]

    @property
    def dose(self) -> float:
        """Electrons per pixel per pattern at reflectance 1."""
        return self.phi / self.M

    def variance(self, xbar: float) -> float:
        """Variance of one difference y = (arm+ - arm-)/dose. Independent of the pattern."""
        N = self.rows.shape[1]
        v = self.excess * (self.dose * N * xbar + 2 * self.dark) + 2 * self.bucket_noise ** 2
        return v / self.dose ** 2

    def photoelectrons(self, x: torch.Tensor) -> torch.Tensor:
        return self.phi * x.flatten(1).sum(1)

    def measure(self, x: torch.Tensor, gen: torch.Generator | None = None,
                rows: torch.Tensor | None = None, return_arms: bool = False):
        """x: (B, N). `rows` overrides the true operator, to test operator mismatch."""
        W = self.rows if rows is None else rows
        # The rates feed a Poisson draw, which is chaotic: a change in the last bit of a rate can move the whole noise
        # stream. A float32 product depends on thread count and CPU. In float64 these sums of float32 values are exact
        # (+-1 patterns, ordinary reflectances), so the same seed gives the same noise on every machine.
        xc = x.clamp(min=0).double()
        tot = xc.sum(1, keepdim=True).float()
        dif = (xc @ W.double().T).float()
        plus, minus = [(self.dose * (tot + s * dif) / 2).clamp(min=0) + self.dark for s in (1, -1)]
        if self.excess == 1.0:
            a, b = torch.poisson(plus, generator=gen), torch.poisson(minus, generator=gen)
        else:                    # APD: shot variance scaled by F (Gaussian, valid for >~20 counts)
            a, b = [m + (self.excess * m).sqrt() * torch.randn(m.shape, generator=gen, device=x.device)
                    for m in (plus, minus)]
        if self.bucket_noise > 0:
            a = a + self.bucket_noise * torch.randn(a.shape, generator=gen, device=x.device)
            b = b + self.bucket_noise * torch.randn(b.shape, generator=gen, device=x.device)
        y = (a - b) / self.dose
        return (y, a, b) if return_arms else y


def drifted_rows(rows: torch.Tensor, side: int, total_shift_px: float) -> torch.Tensor:
    """True operator when the pattern scroll and the web disagree by `total_shift_px` over the tile.

    Pattern m sees the web displaced by m/M * total_shift_px rows, i.e. it is itself
    displaced the other way in web coordinates. Linear interpolation, edge clamped.
    """
    M = rows.shape[0]
    P = rows.view(M, side, side)
    s = torch.arange(M, device=rows.device, dtype=rows.dtype) / M * total_shift_px
    r = torch.arange(side, device=rows.device, dtype=rows.dtype)[None] + s[:, None]
    lo = r.floor().clamp(0, side - 1).long()
    hi = (lo + 1).clamp(max=side - 1)
    w = (r - r.floor())[..., None]
    take = lambda i: torch.gather(P, 1, i[..., None].expand(M, side, side))
    return ((1 - w) * take(lo) + w * take(hi)).reshape(M, -1)
