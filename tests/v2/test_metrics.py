import numpy as np
from webspi.metrics import auroc, texture_nmse


def test_flat_image_scores_one():
    x = np.random.default_rng(0).random((4, 256))
    assert np.allclose(texture_nmse(x, np.full_like(x, 0.3)), 1.0)
    assert np.allclose(texture_nmse(x, x + 0.2), 0.0)


def test_auroc_ties_and_direction():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.zeros(4)) == 0.5 and auroc(y, np.array([0, 1, 2, 3.])) == 1.0
