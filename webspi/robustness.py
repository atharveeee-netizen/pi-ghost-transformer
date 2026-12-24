"""Ways the real sensor can differ from the model the posterior and the network were built on.

Each operator wraps a front end and changes only what the sensor measures; the posterior, the weights and the
decision rule keep believing the clean model. They are applied at scoring time to a trained network, so they
train nothing. A wrapper hands every other attribute (phi, K, device, post, view, refine) to the front it wraps.

    ScrollError   the pattern scroll and the web disagree by `shift_px` rows over the tile       (single pixel)
    Defocus       the scene is blurred by the PSF of `waves` of Noll-4 defocus                   (any sensor)
    LightDrift    the true light is (1 + d) times the assumed light; the result is divided by the assumed dose
    DarkCounts    every bucket read gains `counts` dark counts                                   (single pixel)
    DeadTime      the counter loses counts: n becomes n / (1 + n tau) in each pattern window     (single pixel)

Defocus at 0 waves is not the identity: it is the diffraction-limited kernel, so judge a defocus level against the
0-wave level, not against no blur.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from . import detectors, engine, optics


class Perturbed:
    """A front end whose sensor misbehaves. Subclasses override `observe`."""

    def __init__(self, front):
        self.front = front

    @property
    def base(self):
        return self.front.base if isinstance(self.front, Perturbed) else self.front

    def __getattr__(self, name):
        if name == "front":                      # not set yet (copying, unpickling): do not recurse
            raise AttributeError(name)
        return getattr(self.front, name)

    def observe(self, x, gen=None, rows=None):
        return self.front.observe(x, gen, rows=rows)


def _single_pixel(front, what):
    if not isinstance(front.base if isinstance(front, Perturbed) else front, engine.SpiFront):
        raise TypeError(f"{what} acts on a single-pixel sensor")


def _side(x: torch.Tensor) -> int:
    return int(round(x.shape[1] ** 0.5))


class ScrollError(Perturbed):
    def __init__(self, front, shift_px: float):
        _single_pixel(front, "scroll error")
        super().__init__(front)
        self.shift_px = shift_px
        self.rows = optics.drifted_rows(front.sensor.rows, int(round(front.sensor.rows.shape[1] ** 0.5)), shift_px)

    def observe(self, x, gen=None, rows=None):
        return self.front.observe(x, gen, rows=self.rows)


def defocus_kernel(waves: float, min_energy: float = 0.99, pupil_samples: int = 128) -> torch.Tensor:
    """(k, k) blur kernel of Noll-4 defocus (array index 3 of physics.psf.ZernikePSF), k odd and as small as keeps
    `min_energy` of the whole PSF. The kernel is renormalised to sum to 1."""
    from physics.psf import ZernikePSF
    z = ZernikePSF(psf_size=pupil_samples - 1, num_zernike=11, pupil_samples=pupil_samples)
    coeffs = torch.zeros(z.num_zernike)
    coeffs[3] = waves
    with torch.no_grad():
        pupil = z.pupil_mask * torch.exp(2j * math.pi * z.compute_wavefront(coeffs))
        full = torch.fft.fftshift(torch.fft.fft2(pupil)).abs() ** 2
    full = full / full.sum()
    c = pupil_samples // 2
    for half in range(pupil_samples // 2):
        crop = full[c - half:c + half + 1, c - half:c + half + 1]
        if crop.sum() >= min_energy:
            return (crop / crop.sum()).float()
    raise ValueError(f"no kernel inside {pupil_samples} samples keeps {min_energy:.0%} of the energy")


def blur(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """x: (B, N) tiles. Convolve each with `kernel`, replicating the edge pixels, and return (B, N)."""
    side, k = _side(x), kernel.shape[0] // 2
    img = F.pad(x.view(len(x), 1, side, side), (k, k, k, k), mode="replicate")
    return F.conv2d(img, kernel.to(x)[None, None]).flatten(1)


class Defocus(Perturbed):
    def __init__(self, front, waves: float, min_energy: float = 0.99):
        super().__init__(front)
        self.waves, self.kernel = waves, defocus_kernel(waves, min_energy)

    def observe(self, x, gen=None, rows=None):
        return self.front.observe(blur(x, self.kernel), gen, rows=rows)


class LightDrift(Perturbed):
    def __init__(self, front, d: float):
        super().__init__(front)
        self.d, self.sensor = d, replace(front.sensor, phi=front.sensor.phi * (1 + d))

    def observe(self, x, gen=None, rows=None):
        out = self.sensor.measure(x, gen) if isinstance(self.sensor, optics.LineScan) else self.sensor.measure(x, gen, rows=rows)
        return out * (1 + self.d)            # the sensor divides by its true dose, the model by the assumed one


class DarkCounts(Perturbed):
    def __init__(self, front, counts: float):
        _single_pixel(front, "dark counts")
        super().__init__(front)
        self.sensor = replace(front.sensor, dark=front.sensor.dark + counts)

    def observe(self, x, gen=None, rows=None):
        return self.sensor.measure(x, gen, rows=rows)


class DeadTime(Perturbed):
    def __init__(self, front, tau: float, window_s: float):
        _single_pixel(front, "dead time")
        super().__init__(front)
        self.tau, self.window_s = tau, window_s

    def observe(self, x, gen=None, rows=None):
        _, a, b = self.front.sensor.measure(x, gen, rows=rows, return_arms=True)
        a, b = (detectors.lose_counts(n, self.window_s, self.tau) for n in (a, b))
        return (a - b) / self.front.sensor.dose


LEVELS = {"scroll_px": ScrollError, "defocus_waves": Defocus, "light_drift": LightDrift, "dark_counts": DarkCounts}


def perturb(front, kind: str, level: float, window_s: float | None = None):
    """The front with one operator at one level, or None when the operator does not apply to this sensor."""
    base = front.base if isinstance(front, Perturbed) else front
    single = isinstance(base, engine.SpiFront)
    if kind in ("scroll_px", "dark_counts", "dead_time_s") and not single:
        return None
    if kind == "dead_time_s":
        return DeadTime(front, level, window_s)
    if kind in ("defocus_waves", "light_drift") and not hasattr(base, "sensor"):
        return None                                              # the noise-free front has no sensor
    return LEVELS[kind](front, level)
