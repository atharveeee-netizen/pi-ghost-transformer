"""Which real detector can use a short pattern set? Non-learned detector, held-out fabrics.

Counting one photon at a time is only possible up to a certain rate, so this script also prints the
count rate each light level implies. Analogue detectors carry amplifier noise, which grows with the
square root of the pattern time while the signal grows with the pattern time itself.

    python scripts/v2/detector_check.py --out results/v2/detector_check.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import torch
from webspi import bayes, data, optics
from webspi.metrics import auroc

FABRICS, PHIS, MS = ("00", "01", "02", "03", "04"), (1e3, 1e4, 1e5, 1e6), (8, 16, 32, 64, 128, 256, 512)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/aitex"); p.add_argument("--out", default="results/v2/detector_check.json")
    p.add_argument("--i-n", type=float, default=1e-13, help="amplifier current noise, A/sqrt(Hz)")
    p.add_argument("--gain", type=float, default=10.0, help="APD gain"); p.add_argument("--excess", type=float, default=5.0, help="APD excess noise factor")
    p.add_argument("--pixel", type=float, default=0.5e-3); p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--noise-seeds", type=int, default=3)
    a = p.parse_args()
    tile_s = 64 * a.pixel / a.speed
    T, H, res, rate = data.load_aitex(a.data), optics.hadamard_matrix(4096), [], {}
    for hold in FABRICS:
        rng = np.random.default_rng(0)
        tr, te = data.leave_one_fabric_out(T, hold)
        n, B = T.x[tr & (T.y == 0)], T[te]
        n = n[rng.permutation(len(n))[:7000]]
        mu, C, _ = bayes.fabric_prior(n.reshape(len(n), -1)); xbar = float(n.mean()); C32 = C.astype(np.float32)
        d = np.stack([data.synth_defect(t, rng) - t for t in n[:3000]]).reshape(-1, 4096)
        Cd = (d.T @ d / len(d)).astype(np.float32)
        x = torch.from_numpy(B.x.reshape(len(B), -1))
        for phi in PHIS:
            rate[f"{phi:g}"] = phi * 4096 * xbar / tile_s
            for M in MS:
                amp = optics.amplifier_noise_electrons(a.i_n, tile_s / M)
                for name, kw in (("counting", {}), ("photodiode", dict(bucket_noise=amp)),
                                 ("apd", dict(bucket_noise=amp / a.gain, excess=a.excess))):
                    probe = optics.SinglePixel(phi, torch.zeros(M, 4096), **kw)
                    rows = torch.from_numpy(H[optics.order_by_task(H, C32, Cd, probe.variance(xbar))[:M]])
                    s = optics.SinglePixel(phi, rows, **kw)
                    post = bayes.StagePosterior(C, mu, rows, s.variance(xbar), (M,))
                    v = [auroc(B.y, post.chi2(s.measure(x, torch.Generator().manual_seed(q)), 0).numpy()) for q in range(a.noise_seeds)]
                    res.append(dict(fabric=hold, detector=name, phi=phi, patterns=M, auroc=float(np.mean(v)), amplifier_e=float(kw.get("bucket_noise", 0))))
        print(hold, "done", flush=True)
    json.dump(dict(args=vars(a), tile_s=tile_s, photons_per_second=rate, results=res), open(a.out, "w"), indent=1)
    print("photoelectrons per second:", {k: f"{v:.2g}" for k, v in rate.items()})
    for det in ("counting", "photodiode", "apd"):
        for phi in PHIS:
            print(f"{det:10s} phi {phi:.0e} | " + " ".join(
                f"{M}:{np.mean([r['auroc'] for r in res if (r['detector'], r['phi'], r['patterns']) == (det, phi, M)]):.3f}" for M in MS))


if __name__ == "__main__":
    main()
