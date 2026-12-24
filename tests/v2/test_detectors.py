import json
import pathlib
import warnings

import numpy as np
import pytest
import torch

from webspi import detectors as D
from webspi.optics import SinglePixel, amplifier_noise_electrons

SAVED = json.loads((pathlib.Path(__file__).parents[2] / "results" / "v2" / "detector_check.json").read_text())


def test_presets_use_the_values_of_detector_check():
    a = SAVED["args"]
    assert (D.PHOTODIODE.i_n, D.APD.i_n) == (a["i_n"], a["i_n"])
    assert (D.APD.gain, D.APD.excess) == (a["gain"], a["excess"])
    assert D.Web(a["pixel"], a["speed"]).tile_s == pytest.approx(SAVED["tile_s"])


def test_amplifier_noise_equals_the_saved_check_for_every_pattern_count():
    web = D.Web()
    for r in SAVED["results"]:
        got = D.PRESETS[r["detector"]].sensor_args(r["patterns"], web)["bucket_noise"]
        assert got == pytest.approx(r["amplifier_e"], rel=1e-9, abs=1e-12)


def test_photon_counter_has_no_amplifier_and_apd_noise_is_divided_by_its_gain():
    web = D.Web()
    assert D.COUNTING.sensor_args(16, web) == dict(bucket_noise=0.0, excess=1.0)
    amp = amplifier_noise_electrons(1e-13, web.tile_s / 16)
    assert D.PHOTODIODE.sensor_args(16, web)["bucket_noise"] == pytest.approx(amp)
    assert D.APD.sensor_args(16, web) == dict(bucket_noise=pytest.approx(amp / 10), excess=5.0)


def test_amplifier_noise_grows_with_pattern_time():
    web = D.Web()
    assert D.PHOTODIODE.sensor_args(8, web)["bucket_noise"] > D.PHOTODIODE.sensor_args(128, web)["bucket_noise"]


def test_preset_builds_a_sensor_with_those_noise_terms():
    s = SinglePixel(1e4, torch.ones(16, 16), **D.APD.sensor_args(16, D.Web()))
    assert s.excess == 5.0 and s.bucket_noise > 0


def test_count_rate_follows_phi_over_tile_time_and_matches_the_saved_check():
    """The saved rates scale with phi exactly as phi * pixels * mean reflectance / tile time."""
    web, rate = D.Web(), SAVED["photons_per_second"]
    xbar = rate["1000"] * web.tile_s / (1000 * 4096)
    assert 0.2 < xbar < 0.8                                                  # a plausible fabric reflectance
    for phi, saved in rate.items():
        assert D.photoelectron_rate(float(phi), xbar, 4096, web) == pytest.approx(saved)


def test_warning_only_above_the_detector_limit():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert D.check_rate(5.4e7, D.COUNTING) and D.check_rate(1e12, D.PHOTODIODE)
    with pytest.warns(UserWarning, match="counting"):
        assert not D.check_rate(5.4e9, D.COUNTING)


def test_dead_time_law():
    n, tau = 1e8, 1e-9
    assert D.observed_rate(n, tau) == pytest.approx(n / (1 + n * tau))
    assert D.observed_rate(1e15, tau) == pytest.approx(1 / tau, rel=1e-3)           # saturates at 1 / tau
    assert D.observed_rate(1e3, tau) == pytest.approx(1e3, rel=1e-5)                # and is harmless at low rate
    counts, window = np.array([5.0, 500.0, 5e4]), 2e-4
    assert D.lose_counts(counts, window, tau) == pytest.approx(D.observed_rate(counts / window, tau) * window)
