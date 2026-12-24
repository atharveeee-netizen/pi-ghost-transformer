"""Leave-one-fabric-out comparison of sensors with one prior, one network and one photon ledger.

    python scripts/v2/run_lofo.py --hold 02 --sensor spi --out results/v2
Sensors: spi | cam_flood | cam_line | clean.  Writes one .npz per (fabric, sensor, seed).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import torch
from webspi import bayes, data, engine, metrics, optics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hold", required=True, help="held-out fabric code(s), comma separated")
    p.add_argument("--sensor", required=True, choices=["spi", "cam_flood", "cam_line", "clean"])
    p.add_argument("--phis", default="1e3,1e4,1e5")
    p.add_argument("--read-noise", type=float, default=250.0, help="camera e- rms (SWIR line-scan)")
    p.add_argument("--patterns", type=int, default=32, help="patterns that share the light of one tile")
    p.add_argument("--stages", default="", help="pattern counts at which a decision is possible; default: halvings of --patterns down to 8")
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--lam", type=float, default=0.0, help="weight of the image-correction loss")
    p.add_argument("--max-normal", type=int, default=1200, help="defect-free test tiles kept (all defects are kept)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--data", default="data/aitex")
    p.add_argument("--out", default="results/v2")
    a = p.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    hold, phis = a.hold.split(","), [float(v) for v in a.phis.split(",")]
    stages = [int(v) for v in a.stages.split(",")] if a.stages else [m for m in (8, 16, 32, 64, 128, 256, 512) if m <= a.patterns][-5:]
    t0, rng = time.time(), np.random.default_rng(1000 + a.seed)

    T = data.load_aitex(a.data)
    te = np.isin(T.fabric, hold)
    rest, test = T[~te], T[te]
    drop = rng.permutation(np.flatnonzero(test.y == 0))[a.max_normal:]
    test = test[np.setdiff1d(np.arange(len(test)), drop)]
    fit, cal = data.split_by_image(rest, (0.8, 0.2), seed=a.seed)
    train, cal = rest[fit], rest[cal]

    n = train.x[train.y == 0]
    n = n[rng.permutation(len(n))[:7000]]
    mu, C, tv = bayes.fabric_prior(n.reshape(len(n), -1))
    tex, xbar = tv ** 0.5, float(n.mean())
    if a.sensor == "spi":
        d = np.stack([data.synth_defect(t, rng) - t for t in n[:3000]]).reshape(-1, C.shape[0])
        H = optics.hadamard_matrix(C.shape[0])
        nv = xbar * C.shape[0] / (1e4 / a.patterns)
        order = optics.order_by_task(H, C.astype(np.float32), (d.T @ d / len(d)).astype(np.float32), nv)
        rows = torch.from_numpy(H[order[:a.patterns]])
        fronts = [engine.SpiFront(f, rows, C, mu, xbar, stages) for f in phis]
    elif a.sensor == "clean":
        fronts, phis = [engine.CleanFront(C, mu, np.linalg.eigh(C))], [np.inf]
    else:
        eig = np.linalg.eigh(C)
        fronts = [engine.CameraFront(f, C, mu, xbar, a.read_noise, a.sensor[4:], eig) for f in phis]
    print(f"{a.hold} {a.sensor} setup {time.time() - t0:.0f}s, train {len(train)} tiles", flush=True)
    net = engine.train(fronts, train, tex, a.steps, a.batch, lam=a.lam, seed=a.seed, log_every=200)

    calN, calD = cal.x[cal.y == 0], cal[cal.y == 1]
    pick = rng.permutation(len(calN))
    calS = np.stack([data.synth_defect(t, rng) for t in calN[pick[:600]]])
    calN = calN[pick[600:1800]] if len(calN) > 1200 else calN
    tn = test.x[test.y == 0]
    tn = tn[rng.permutation(len(tn))[:600]]
    teS = np.stack([data.synth_defect(t, rng) for t in tn])
    out, summ = {}, {}
    for f, phi in zip(fronts, phis):
        g = f"{phi:g}"
        S, Q, R = engine.score(net, f, test.x, tex, seed=1, want_rec=True)
        x, ok = test.x.reshape(len(test), -1), test.y == 0
        nm = lambda r: float(np.median(metrics.texture_nmse(x[ok], r[ok])))
        out[f"test_{g}"] = S
        out[f"chi2_{g}"] = Q
        for name, arr in (("calN", calN), ("calS", calS), ("calD", calD.x), ("teS", teS)):
            if len(arr): out[f"{name}_{g}"] = engine.score(net, f, arr, tex, seed=2)[0]
        summ[g] = dict(auroc=[metrics.auroc(test.y, S[:, k]) for k in range(f.K)],
                       chi2=[metrics.auroc(test.y, Q[:, k]) for k in range(f.K)],
                       nmse_prior=nm(R[:, 0]), nmse_refined=nm(R[:, 1]) if a.lam > 0 else None)
        if a.sensor == "spi" and phi == 1e4:
            for sh in (1.0, 2.0, 4.0):
                W = optics.drifted_rows(rows, 64, sh)
                out[f"drift{sh:g}_{g}"] = engine.score(net, f, test.x, tex, seed=1, rows=W)[0]
        print(a.hold, a.sensor, g, json.dumps(summ[g]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    tag = f"spi{a.patterns}" if a.sensor == "spi" else a.sensor
    stem = f"{a.out}/lofo_{a.hold.replace(',', '+')}_{tag}_s{a.seed}"
    np.savez_compressed(stem + ".npz", y=test.y, image=test.image, fabric=test.fabric, calD_image=calD.image,
                        stages=np.array(stages if a.sensor == "spi" else [1]), **out)
    json.dump(dict(args=vars(a), stages=stages if a.sensor == "spi" else None, summary=summ, seconds=time.time() - t0), open(stem + ".json", "w"), indent=1)
    torch.save(net.state_dict(), stem + ".pt")


if __name__ == "__main__":
    main()
