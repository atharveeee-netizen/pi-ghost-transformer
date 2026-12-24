"""Figures of the paper, from saved runs only. A figure without runs is not drawn and the script says "not run".

    python scripts/v2/make_figures.py --runs results/v2/runs --logs runs --out results/v2/figures

operating_map   AUROC of the network against the light level, every sensor (G2, AITEX), interval over images and seeds
stage_curve     AUROC of the single pixel after each stage, one line per light level (G2, AITEX)
training_curve  loss against step for every run that kept a training log (the log folder is git-ignored)
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from webspi import analysis, tables as T

LABELS = {"spi": "single pixel", "cam_line": "line camera, focused light", "cam_flood": "line camera, flood light", "clean": "noise-free pixels"}


def operating_map(res, out, B):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    drawn = 0
    for sensor, label in LABELS.items():
        pts = []
        for phi in (1000, 10000, 100000):
            recs = res.select("G2", "aitex", sensor=sensor, **({"ablation": None} if sensor == "spi" else {}))
            al = T.aligned({sensor: (recs, "test")}, f"{phi:g}") if recs else None
            if al is None:
                continue
            y, fab, img, S, _ = al
            b = analysis.boot(y, fab, img, S, B)[sensor]
            pts.append((phi, float(np.mean([analysis.macro(y, r, fab) for r in S[sensor]])), *T.interval(b)))
        if pts:
            x, v, lo, hi = zip(*pts)
            ax.errorbar(x, v, yerr=[np.array(v) - lo, np.array(hi) - v], marker="o", capsize=3, label=label); drawn += 1
    ax.set_xscale("log"); ax.set_xlabel("light level phi (photoelectrons per pixel per tile time)"); ax.set_ylabel("tile AUROC")
    ax.axhline(0.5, color="grey", lw=0.8, ls=":"); ax.legend(fontsize=7)
    return save(fig, out, "operating_map", drawn)


def stage_curve(res, out, B):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    drawn = 0
    for phi in (1000, 10000, 100000):
        recs = res.select("G2", "aitex", sensor="spi", ablation=None)
        if not recs:
            continue
        z = recs[0].scores()
        if f"stages_{phi:g}" not in z.files:
            continue                                                     # this light level was not run
        stages = z[f"stages_{phi:g}"]
        v = []
        for k in range(len(stages)):
            al = T.aligned({"spi": (recs, "test")}, f"{phi:g}", stage=k)
            y, fab, _, S, _ = al
            v.append(float(np.mean([analysis.macro(y, r, fab) for r in S["spi"]])))
        ax.plot(stages, v, marker="o", label=f"phi = {phi:g}"); drawn += 1
    ax.set_xscale("log", base=2); ax.set_xlabel("patterns shown"); ax.set_ylabel("tile AUROC"); ax.legend(fontsize=7)
    return save(fig, out, "stage_curve", drawn)


def training_curve(logs, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    files, drawn = sorted(glob.glob(os.path.join(logs, "*", "*", "train.jsonl"))), 0
    for f in files:
        rows = [json.loads(l) for l in open(f)]
        if rows:
            ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], lw=0.6, alpha=0.6); drawn += 1
    ax.set_xlabel("step"); ax.set_ylabel("training loss"); ax.set_yscale("log")
    return save(fig, out, "training_curve", drawn)


def save(fig, out, name, drawn):
    if not drawn:
        plt.close(fig)
        print(f"{name}: not run")
        return False
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: written")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/v2/runs"); p.add_argument("--logs", default="runs")
    p.add_argument("--out", default="results/v2/figures"); p.add_argument("--resamples", type=int, default=1000)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = T.Results(a.runs)
    operating_map(res, a.out, a.resamples); stage_curve(res, a.out, a.resamples); training_curve(a.logs, a.out)


if __name__ == "__main__":
    main()
