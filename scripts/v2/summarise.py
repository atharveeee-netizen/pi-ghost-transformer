"""Turn the saved scores of run_lofo.py (the older, one-seed runs in results/v2) into the numbers of summary.json.

For several seeds and the runs of scripts/v2/train.py use make_tables.py instead: it averages the metric over seeds
inside every resample of whole images (webspi.analysis.boot) and pairs every comparison on the same test tiles.

    python scripts/v2/summarise.py --dir results/v2 --out results/v2/summary.json
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
from webspi.analysis import boot, macro, rule_table
from webspi.metrics import auroc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/v2"); p.add_argument("--out", default="results/v2/summary.json")
    p.add_argument("--alpha", type=float, default=0.05); p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--splits", type=int, default=200); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    runs = {}
    for f in sorted(glob.glob(f"{a.dir}/lofo_*_s{a.seed}.npz")):
        hold, sensor = os.path.basename(f)[5:-4].rsplit("_s", 1)[0].split("_", 1)
        runs.setdefault(sensor, {})[hold] = dict(np.load(f))
    holds = sorted(set.intersection(*[set(v) for v in runs.values()]))
    cat = lambda sensor, key: np.concatenate([runs[sensor][h][key] for h in holds])
    y, fabric = cat("clean", "y"), cat("clean", "fabric")
    image = cat("clean", "image")
    keep = np.isin(fabric, [f for f in np.unique(fabric) if y[fabric == f].sum() > 0])
    y, fabric, image = y[keep], fabric[keep], image[keep]
    spis = sorted([k for k in runs if k.startswith("spi")], key=lambda k: int(k[3:]))          # one per pattern count
    counts = {t: runs[t][holds[0]]["stages"] if "stages" in runs[t][holds[0]] else np.array([32, 64, 128, 256, 512]) for t in spis}
    phis = sorted({k.split("_")[1] for k in runs[spis[0]][holds[0]] if k.startswith("test_")}, key=float)

    S = {("clean", "net"): cat("clean", "test_inf")[keep, -1], ("clean", "stat"): cat("clean", "chi2_inf")[keep, -1]}
    for sensor in (*spis, "cam_flood", "cam_line"):
        for g in phis:
            S[sensor, "net", g] = cat(sensor, f"test_{g}")[keep, -1]
            S[sensor, "stat", g] = cat(sensor, f"chi2_{g}")[keep, -1]
    b = boot(y, fabric, image, S)
    ci = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]
    res = dict(holds=holds, tiles=int(len(y)), defect_tiles=int(y.sum()), defect_images=int(len(np.unique(image[y == 1]))),
               auroc={"|".join(k): dict(value=macro(y, s, fabric), ci=ci(b[k])) for k, s in S.items()}, diff={}, stage={}, drift={})
    for g in phis:
        pairs = [(t, c) for t in spis for c in ("cam_flood", "cam_line")] + [(spis[0], t) for t in spis[1:]]
        for p1, p2 in pairs:
            for kind in ("net", "stat"):
                d = b[p1, kind, g] - b[p2, kind, g]
                res["diff"][f"{p1}-{p2}|{kind}|{g}"] = dict(value=macro(y, S[p1, kind, g], fabric) - macro(y, S[p2, kind, g], fabric), ci=ci(d))
        for t in spis:
            T, Q = cat(t, f"test_{g}")[keep], cat(t, f"chi2_{g}")[keep]
            res["stage"].setdefault(t, {})[g] = dict(patterns=[int(c) for c in counts[t]],
                                                     net=[macro(y, T[:, k], fabric) for k in range(T.shape[1])],
                                                     stat=[macro(y, Q[:, k], fabric) for k in range(T.shape[1])])
    for t in spis:
        res["drift"][t] = {sh: macro(y, cat(t, f"drift{sh}_10000")[keep, -1], fabric) for sh in ("1", "2", "4")}
    res["per_fabric"] = {f: dict(defect_tiles=int(y[fabric == f].sum()), **{"|".join(k): auroc(y[fabric == f], s[fabric == f]) for k, s in S.items()})
                         for f in np.unique(fabric)}

    # decision rule: exchangeable check on drawn defects, then the held-out fabric
    rng = np.random.default_rng(0)
    rule = lambda t, g, unit: rule_table(runs[t], holds, g, counts[t] / counts[t][-1], a.alpha, a.beta, a.splits, rng, unit)
    res["rule"] = {t: {g: rule(t, g, "tile") for g in phis} for t in spis}          # per tile: the original analysis
    if all("calN_image" in runs[t][h] for t in spis for h in holds):                 # per source image: newer runs only
        res["rule_image"] = {t: {g: rule(t, g, "image") for g in phis} for t in spis}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
