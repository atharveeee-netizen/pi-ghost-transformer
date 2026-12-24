"""Turn the saved scores of run_lofo.py into every number the paper reports.

    python scripts/v2/summarise.py --dir results/v2 --out results/v2/summary.json
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
from webspi.decide import FLAG, REFER, RELEASE, AnyStageRule, PerStageRule, missed, normalise
from webspi.metrics import auroc


def macro(y, s, fabric):
    """Mean over fabrics of the AUROC inside each fabric, so shade differences cannot help."""
    return float(np.nanmean([auroc(y[fabric == f], s[fabric == f]) for f in np.unique(fabric)]))


def boot(y, fabric, image, scores, B=1000, seed=0):
    """Bootstrap whole images inside fabric x has-defect strata. scores: name -> (n,)."""
    rng = np.random.default_rng(seed)
    st = {}
    for g in np.unique(image):
        i = np.flatnonzero(image == g)
        st.setdefault((fabric[i[0]], y[i].max()), []).append(i)
    out = {k: [] for k in scores}
    for _ in range(B):
        idx = np.concatenate([v[j] for v in st.values() for j in rng.integers(0, len(v), len(v))])
        for k, s in scores.items():
            out[k].append(macro(y[idx], s[idx], fabric[idx]))
    return {k: np.array(v) for k, v in out.items()}


def rule_table(runs, holds, g, share, a, rng):
    """share: fraction of the tile's light used at each stage."""
    acc = {n: [] for n in ("path", "stage")}
    shift = {n: [] for n in ("path", "stage")}
    for h in holds:
        r = runs[h]
        N, D = r[f"calN_{g}"], r[f"calS_{g}"]
        for _ in range(a.splits):
            n, d = rng.permutation(len(N)), rng.permutation(len(D))
            ref, cn, tn = np.array_split(N[n], 3)
            cd, td = np.array_split(D[d], 2)
            u = lambda s: normalise(ref, s)
            for name, R in (("path", AnyStageRule), ("stage", PerStageRule)):
                rule = R.fit(u(cd), np.arange(len(cd)), u(cn), alpha=a.alpha, beta=a.beta)
                ad, kd = rule.run(u(td)); an, kn = rule.run(u(tn))
                acc[name].append([missed(ad, np.arange(len(ad))).mean(), (an == FLAG).mean(), (an == RELEASE).mean(),
                                  (an == REFER).mean(), share[kn].mean(), (ad == FLAG).mean()])
        ref, cn = np.array_split(N, 2)
        yt = r["y"]; act_u = normalise(ref, r[f"test_{g}"])
        for name, R in (("path", AnyStageRule), ("stage", PerStageRule)):
            rule = R.fit(normalise(ref, D), np.arange(len(D)), normalise(ref, cn), alpha=a.alpha, beta=a.beta)
            act, k = rule.run(act_u)
            shift[name].append([missed(act[yt == 1], r["image"][yt == 1]).sum(), len(np.unique(r["image"][yt == 1])),
                                (act[yt == 0] == FLAG).sum(), (act[yt == 0] == RELEASE).sum(), (yt == 0).sum(), share[k[yt == 0]].sum()])
    out = {}
    for name in ("path", "stage"):
        m, s = np.mean(acc[name], 0), np.sum(shift[name], 0)
        out[name] = dict(
            same_source=dict(missed=m[0], false_flag=m[1], released=m[2], referred=m[3], light_used=m[4], defects_flagged=m[5]),
            new_fabric=dict(missed_defects=int(s[0]), defects=int(s[1]), false_flag=s[2] / s[4], released=s[3] / s[4], light_used=s[5] / s[4]))
    return out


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
    res["rule"] = {t: {g: rule_table(runs[t], holds, g, counts[t] / counts[t][-1], a, rng) for g in phis} for t in spis}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
