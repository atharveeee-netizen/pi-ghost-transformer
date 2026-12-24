"""Real detectors: amplifier noise from the pattern time, count-rate limits, dead time.

The numbers are those of scripts/v2/detector_check.py: 0.1 pA/sqrt(Hz) amplifier noise, an avalanche gain
of 10 with excess noise factor 5, fabric moving at 1 m/s past 0.5 mm pixels. Replace them with the datasheet
values of the detector that is really used.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

from .optics import amplifier_noise_electrons


@dataclass(frozen=True)
class Web:
    """The moving fabric: how long a tile of `rows` pixels takes to pass."""
    pixel_m: float = 0.5e-3
    speed_m_s: float = 1.0
    rows: int = 64

    @property
    def tile_s(self) -> float:
        return self.rows * self.pixel_m / self.speed_m_s


@dataclass(frozen=True)
class Detector:
    name: str
    i_n: float = 0.0                 # amplifier current noise, A/sqrt(Hz); 0 for a photon counter
    gain: float = 1.0                # avalanche gain, which divides the amplifier noise seen at the input
    excess: float = 1.0              # excess noise factor of the avalanche; 1 for a photon counter
    max_rate: float = math.inf       # highest count rate that still counts one photon at a time, per second

    def sensor_args(self, patterns: int, web: Web) -> dict:
        """Keyword arguments for optics.SinglePixel. Each pattern lasts tile_s / patterns."""
        amp = amplifier_noise_electrons(self.i_n, web.tile_s / patterns) / self.gain if self.i_n else 0.0
        return dict(bucket_noise=amp, excess=self.excess)


# A gated InGaAs photon counter is reported at 650 million counts per second (docs/v2/RESEARCH_REPORT.md,
# "not read in full"). Analogue detectors have no such limit; their limit is the amplifier noise.
COUNTING = Detector("counting", max_rate=650e6)
APD = Detector("apd", i_n=1e-13, gain=10.0, excess=5.0)
PHOTODIODE = Detector("photodiode", i_n=1e-13)
PRESETS = {d.name: d for d in (COUNTING, APD, PHOTODIODE)}


def photoelectron_rate(phi: float, xbar: float, n_pixels: int, web: Web) -> float:
    """Photoelectrons per second reaching the detector: every pixel at mean reflectance xbar, for one tile time."""
    return phi * n_pixels * xbar / web.tile_s


def check_rate(rate: float, detector: Detector) -> bool:
    """Warn and return False if the detector cannot count this fast."""
    if rate > detector.max_rate:
        warnings.warn(f"{detector.name}: {rate:.3g} photoelectrons per second is above its limit of "
                      f"{detector.max_rate:.3g}; counts will be lost", stacklevel=2)
        return False
    return True


def observed_rate(n, tau: float):
    """Non-paralysable dead time: true rate n becomes n / (1 + n tau)."""
    return n / (1 + n * tau)


def lose_counts(counts, window_s: float, tau: float):
    """The same law for counts collected in a window of window_s seconds."""
    return observed_rate(counts / window_s, tau) * window_s
