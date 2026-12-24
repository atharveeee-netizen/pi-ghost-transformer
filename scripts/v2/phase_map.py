"""When does a single-pixel sensor keep more fabric texture than a line-scan camera?

Closed form: both sensors get the same Gaussian fabric prior and the same phi. No network.
    python scripts/v2/phase_map.py --out results/v2/phase_map.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from webspi import bayes, data, optics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/aitex"); p.add_argument("--out", default="results/v2/phase_map.json")
    p.add_argument("--patterns", type=int, default=512)
    a = p.parse_args()
    T = data.load_aitex(a.data)
    n = T.x[T.y == 0]; n = n[np.random.default_rng(0).permutation(len(n))[:9000]].reshape(-1, 4096)
    xbar = float(n.mean()); ac = n - n.mean(1, keepdims=True)
    C = (ac.T @ ac / len(ac)).astype(np.float64); tv = float((ac ** 2).mean()); N = len(C)
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    H = optics.hadamard_matrix(N)
    W = H[optics.order_by_fabric_variance(H, C.astype(np.float32))[1:a.patterns + 1]]   # skip the level
    CW = C @ W.T.astype(np.float64); K = W @ CW

    def nmse_camera(v): return float((lam * v / (lam + v)).sum() / N / tv)

    def nmse_spi(phi, amp):
        R = K.copy(); R[np.diag_indices(len(R))] += optics.SinglePixel(phi, torch.from_numpy(W), bucket_noise=amp).variance(xbar)
        return float((np.trace(C) - np.einsum("ij,ji->", CW, cho_solve(cho_factor(R, lower=True), CW.T))) / N / tv)

    amp = optics.amplifier_noise_electrons(1e-13, 45e-6)       # 0.1 pA/sqrt(Hz) over one 45 us pattern
    phis = np.logspace(1, 6, 21)
    rows = []
    for phi in phis:
        r = dict(phi=float(phi), spi_counting=nmse_spi(phi, 0.0), spi_amplifier=nmse_spi(phi, amp))
        for s in (2, 30, 250, 1000):
            for light in ("flood", "line"):
                r[f"cam{s}_{light}"] = nmse_camera(optics.LineScan(phi, s, light).variance(xbar))
        rows.append(r)

    def crossing(cam):
        d = np.array([r["spi_counting"] - r[cam] for r in rows]); l = np.log10(phis)
        k = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
        return None if not len(k) else float(10 ** (l[k[-1]] - d[k[-1]] * (l[k[-1] + 1] - l[k[-1]]) / (d[k[-1] + 1] - d[k[-1]])))

    out = dict(patterns=a.patterns, xbar=xbar, texture_std=tv ** 0.5, amplifier_e=amp, rows=rows,
               spi_better_below={k: crossing(k) for k in rows[0] if k.startswith("cam")})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("amplifier e-", round(amp), "| single-pixel is better below phi =", out["spi_better_below"])
    for r in rows: print(" ".join(f"{k}={v:.3g}" for k, v in r.items()))


if __name__ == "__main__":
    main()
