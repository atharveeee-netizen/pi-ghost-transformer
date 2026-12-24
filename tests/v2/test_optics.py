import numpy as np, torch
from webspi.optics import LineScan, SinglePixel, drifted_rows, feasible_patterns, hadamard_matrix

N, SIDE = 256, 16
H = torch.from_numpy(hadamard_matrix(N))
X = torch.rand(3, N, generator=torch.Generator().manual_seed(0)) * 0.6 + 0.2
g = lambda s=0: torch.Generator().manual_seed(s)


def test_ledger_matches_what_is_detected():
    """Counts summed over patterns and arms equal the declared photoelectrons."""
    spi = SinglePixel(phi=500.0, rows=H[:64])
    x = X[:1].repeat(4000, 1)
    _, a, b = spi.measure(x, g(), return_arms=True)
    assert abs((a + b).sum(1).mean() / spi.photoelectrons(X[:1]) - 1) < 1e-3


def test_equal_phi_means_equal_irradiance():
    """A flood-lit line camera reads each row for 1/T of the time SPI watches the tile."""
    cam, spi = LineScan(500.0, 2.0, "flood", SIDE), SinglePixel(500.0, H[:64])
    assert torch.allclose(cam.photoelectrons(X) * SIDE, spi.photoelectrons(X))
    assert torch.allclose(LineScan(500.0, 2.0, "line", SIDE).photoelectrons(X), spi.photoelectrons(X))


def test_photon_level_reaches_the_noise():
    """Regression: the old flux sweep changed an attribute that sampling never read."""
    sd = [SinglePixel(p, H[:64]).measure(X[:1].repeat(2000, 1), g()).std(0).mean() for p in (10.0, 1000.0)]
    assert abs(sd[0] / sd[1] - 10) < 0.5


def test_declared_variance_is_the_sampled_variance():
    x = X[:1].repeat(20000, 1)
    for s in (SinglePixel(50.0, H[:64]), SinglePixel(5000.0, H[:64], bucket_noise=30.0),
              SinglePixel(5000.0, H[:64], excess=3.0)):
        assert abs(s.measure(x, g()).var(0).mean() / s.variance(float(x.mean())) - 1) < 0.05
    for c in (LineScan(500.0, 0.0, "flood", SIDE), LineScan(500.0, 250.0, "line", SIDE)):
        assert abs(c.measure(x, g()).var(0).mean() / c.variance(float(x.mean())) - 1) < 0.05


def test_measurements_are_unbiased():
    s = SinglePixel(2000.0, H[:64])
    y = s.measure(X[:1].repeat(20000, 1), g()).mean(0)
    assert torch.allclose(y, (X[:1] @ H[:64].T)[0], atol=0.15)


def test_zero_drift_is_identity_and_drift_moves_pattern():
    assert torch.allclose(drifted_rows(H[:32], SIDE, 0.0), H[:32])
    assert (drifted_rows(H[:32], SIDE, 2.0) - H[:32]).abs().mean() > 0.01


def test_feasible_patterns():
    assert feasible_patterns(22200, 0.5e-3, 1.0, 64) == 710
