"""Is a short pattern set good because the sensor is good, or because few features are easier to test?

Every sensor gets the same non-learned detector on its own best M features: the single-pixel sensor
measures M task-ordered Hadamard patterns, a camera image is projected onto its M task-ordered patterns.

    python scripts/v2/matched_subspace.py --out results/v2/matched_subspace.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import torch
from webspi import bayes, data, optics
from webspi.metrics import auroc

FABRICS, PHIS, MS = ("00", "01", "02", "03", "04"), (1e3, 1e4, 1e5), (8, 16, 32, 64, 128, 256, 512)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/aitex"); p.add_argument("--out", default="results/v2/matched_subspace.json")
    p.add_argument("--read-noise", type=float, default=250.0); p.add_argument("--noise-seeds", type=int, default=3)
    a = p.parse_args()
    T, H, res = data.load_aitex(a.data), optics.hadamard_matrix(4096), []
    for hold in FABRICS:
        rng = np.random.default_rng(0)
        tr, te = data.leave_one_fabric_out(T, hold)
        n, B = T.x[tr & (T.y == 0)], T[te]
        n = n[rng.permutation(len(n))[:7000]]
        mu, C, _ = bayes.fabric_prior(n.reshape(len(n), -1)); xbar = float(n.mean()); C32 = C.astype(np.float32)
        d = np.stack([data.synth_defect(t, rng) - t for t in n[:3000]]).reshape(-1, 4096)
        Cd = (d.T @ d / len(d)).astype(np.float32)
        x = torch.from_numpy(B.x.reshape(len(B), -1))
        def add(sensor, phi, M, v):
            res.append(dict(fabric=hold, sensor=sensor, phi=phi, features=M, auroc=float(np.mean(v)), defect_tiles=int(B.y.sum())))
        for phi in PHIS:
            for M in MS:
                rows = torch.from_numpy(H[optics.order_by_task(H, C32, Cd, xbar * 4096 / (phi / M))[:M]])
                s = optics.SinglePixel(phi, rows)
                post = bayes.StagePosterior(C, mu, rows, s.variance(xbar), (M,))
                add("spi", phi, M, [auroc(B.y, post.chi2(s.measure(x, torch.Generator().manual_seed(q)), 0).numpy()) for q in range(a.noise_seeds)])
            for light in ("flood", "line"):
                cam = optics.LineScan(phi, a.read_noise, light)
                nv = 4096 * cam.variance(xbar)              # noise of W z when each pixel of z has cam.variance
                rows = torch.from_numpy(H[optics.order_by_task(H, C32, Cd, nv)[:max(MS)]])
                post = bayes.StagePosterior(C, mu, rows, nv, MS)
                y = [cam.measure(x, torch.Generator().manual_seed(q)) @ rows.T for q in range(a.noise_seeds)]
                for k, M in enumerate(MS):
                    add(f"cam_{light}", phi, M, [auroc(B.y, post.chi2(v, k).numpy()) for v in y])
        print(hold, "done", flush=True)
    A = lambda s, g, M: np.array([next(r["auroc"] for r in res if (r["fabric"], r["sensor"], r["phi"], r["features"]) == (f, s, g, M)) for f in FABRICS])
    picked = []
    for s in ("spi", "cam_flood", "cam_line"):
        for g in PHIS:
            t = np.stack([A(s, g, M) for M in MS])          # (features, fabrics)
            choice = [int(np.argmax(np.delete(t, j, 1).mean(1))) for j in range(len(FABRICS))]   # chosen on the other fabrics
            v = [float(t[c, j]) for j, c in enumerate(choice)]
            picked.append(dict(sensor=s, phi=g, features=[MS[c] for c in choice], auroc=v, mean=float(np.mean(v))))
            print(f"{s:9s} phi {g:.0e} | " + " ".join(f"{M}:{m:.3f}" for M, m in zip(MS, t.mean(1))) + f" | chosen on other fabrics {np.mean(v):.3f} {[MS[c] for c in choice]} {np.round(v, 2)}")
    json.dump(dict(read_noise=a.read_noise, results=res, picked=picked), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
