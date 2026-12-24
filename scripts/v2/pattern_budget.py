"""At a fixed amount of light, how many patterns should share it? Non-learned detector, held-out fabrics.

    python scripts/v2/pattern_budget.py --out results/v2/pattern_budget.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import torch
from webspi import bayes, data, optics
from webspi.metrics import auroc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/aitex"); p.add_argument("--out", default="results/v2/pattern_budget.json")
    p.add_argument("--noise-seeds", type=int, default=3)
    a = p.parse_args()
    T, H, res = data.load_aitex(a.data), optics.hadamard_matrix(4096), []
    for hold in ("00", "01", "02", "03", "04"):
        rng = np.random.default_rng(0)
        tr, te = data.leave_one_fabric_out(T, hold)
        n, B = T.x[tr & (T.y == 0)], T[te]
        n = n[rng.permutation(len(n))[:7000]]
        mu, C, _ = bayes.fabric_prior(n.reshape(len(n), -1)); xbar = float(n.mean()); C32 = C.astype(np.float32)
        d = np.stack([data.synth_defect(t, rng) - t for t in n[:3000]]).reshape(-1, 4096)
        Cd = (d.T @ d / len(d)).astype(np.float32)
        x = torch.from_numpy(B.x.reshape(len(B), -1))
        for phi in (1e3, 1e4, 1e5):
            for kind in ("task", "variance", "random"):
                for M in (16, 32, 64, 128, 256, 512):
                    if kind != "task" and M != 128: continue
                    nv = xbar * 4096 / (phi / M)
                    o = {"task": lambda: optics.order_by_task(H, C32, Cd, nv), "variance": lambda: optics.order_by_fabric_variance(H, C32),
                         "random": lambda: np.r_[0, 1 + rng.permutation(4095)]}[kind]()
                    rows = torch.from_numpy(H[o[:M]]); s = optics.SinglePixel(phi, rows)
                    post = bayes.StagePosterior(C, mu, rows, s.variance(xbar), (M,))
                    v = [auroc(B.y, post.chi2(s.measure(x, torch.Generator().manual_seed(q)), 0).numpy()) for q in range(a.noise_seeds)]
                    res.append(dict(fabric=hold, phi=phi, order=kind, patterns=M, auroc=float(np.mean(v)), defect_tiles=int(B.y.sum())))
        print(hold, "done", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for phi in (1e3, 1e4, 1e5):
        for kind in ("task", "variance", "random"):
            for M in (16, 32, 64, 128, 256, 512):
                v = [r["auroc"] for r in res if (r["phi"], r["order"], r["patterns"]) == (phi, kind, M)]
                if v: print(f"phi {phi:.0e} {kind:9s} M {M:4d} mean over fabrics {np.mean(v):.3f}")


if __name__ == "__main__":
    main()
