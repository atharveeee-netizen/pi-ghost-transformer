"""Small synthetic fabric shared by the tests: 16 x 16 tiles drawn from a Gaussian texture."""
import numpy as np
import torch

from webspi.bayes import fabric_prior
from webspi.data import Tiles, synth_defect
from webspi.optics import hadamard_matrix, order_by_fabric_variance

SIDE, N = 16, 256
_yy, _xx = np.mgrid[0:SIDE, 0:SIDE]
_D = (_yy.ravel()[:, None] - _yy.ravel()) ** 2 + (_xx.ravel()[:, None] - _xx.ravel()) ** 2
_L = np.linalg.cholesky(0.004 * np.exp(-_D / 6.0) + 1e-6 * np.eye(N))


def draw(n: int, seed: int = 0, level: float = 0.5) -> np.ndarray:
    """(n, N) tiles of reflectance in [0, 1]."""
    rng = np.random.default_rng(seed)
    return np.clip(level + rng.standard_normal((n, N)) @ _L.T, 0, 1).astype(np.float32)


def prior(seed: int = 0, n: int = 6000):
    mu, C, tv = fabric_prior(draw(n, seed))
    return mu, C, tv ** 0.5


def rows(M: int, C: np.ndarray) -> torch.Tensor:
    H = hadamard_matrix(N)
    return torch.from_numpy(H[order_by_fabric_variance(H, C.astype(np.float32))][:M])


def tiles(fabrics=("a", "b"), per_fabric: int = 40, defects: int = 8, seed: int = 0) -> Tiles:
    """Normal tiles plus a few drawn defects on every fabric, each defect on its own source image."""
    rng = np.random.default_rng(seed)
    x, y, fab, img = [], [], [], []
    for j, f in enumerate(fabrics):
        base = draw(per_fabric, seed + 1 + j, level=0.45 + 0.1 * j).reshape(-1, SIDE, SIDE)
        for i, t in enumerate(base):
            x.append(t); y.append(0); fab.append(f); img.append(1000 * j + i // 4)
        for i in range(defects):
            x.append(synth_defect(base[i], rng)); y.append(1); fab.append(f); img.append(1000 * j + 500 + i)
    return Tiles(np.stack(x), np.array(y), np.array(fab), np.array(img))
