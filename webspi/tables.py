"""Tables from saved runs. A number only gets into a table through this module, and only from a result file.

`Results` reads results/v2/runs/<group>/<run id>/{meta.json, scores.npz}. Variants of a comparison are paired
on (hold-out group, seed): they must be scored on the same test tiles, and the module checks that. The metric is
the macro AUROC of the last stage, averaged over seeds inside every resample of whole source images
(analysis.boot), so one 95% interval covers the images and the training seed. A table without runs says "not run".
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import numpy as np

from . import analysis
from .decide import normalise  # noqa: F401  (re-exported for table scripts)

NOT_RUN = "not run"


@dataclass
class Rec:
    path: str
    meta: dict

    @property
    def s(self) -> dict:
        return self.meta["settings"]

    def get(self, key):
        r = self.meta["run"]
        return r[key] if key in r else self.s[key]

    def scores(self, file: str = "scores.npz"):
        return np.load(os.path.join(self.path, file))


class Results:
    def __init__(self, root: str = "results/v2/runs"):
        self.recs = [Rec(os.path.dirname(p), json.load(open(p))) for p in sorted(glob.glob(os.path.join(root, "*", "*", "meta.json")))]

    def select(self, group: str, dataset: str | None = None, **where) -> list:
        """Runs of a config whose run fields or settings equal `where` (e.g. sensor="spi", ablation=None)."""
        out = [r for r in self.recs if r.get("group") == group and (dataset is None or r.get("dataset") == dataset)]
        return [r for r in out if all(r.get(k) == v for k, v in where.items())]


def stage_column(a: np.ndarray, stage: int = -1) -> np.ndarray:
    return a[:, stage]


def aligned(variants: dict, g: str, kind: str = "test", stage: int = -1, file: str = "scores.npz"):
    """Pair variants on (hold, seed). variants: name -> list of Rec (or (list, kind) to use another score for that name).

    Returns (y, fabric, image, {name: (seeds, n)}, n_seeds) over the holds and seeds present in every variant, or None.
    """
    spec = {n: (v if isinstance(v, tuple) else (v, kind)) for n, v in variants.items()}
    keyed = {n: {(r.get("hold"), r.get("seed")): r for r in recs} for n, (recs, _) in spec.items()}
    common = set.intersection(*(set(k) for k in keyed.values())) if keyed else set()
    holds = sorted({h for h, _ in common})
    seeds = sorted(s for s in {s for _, s in common} if all((h, s) in common for h in holds))
    if not holds or not seeds:
        return None
    first = next(iter(keyed.values()))
    arrays, y, fabric, image = {}, [], [], []
    for n, (recs, k) in spec.items():
        rows = []
        for sd in seeds:
            parts = []
            for h in holds:
                if not os.path.exists(os.path.join(keyed[n][(h, sd)].path, file)):
                    return None
                z = keyed[n][(h, sd)].scores(file)
                if f"{k}_{g}" not in z.files:
                    return None                       # this light level or score was not run for these runs
                parts.append(stage_column(z[f"{k}_{g}"], stage))
                if n == next(iter(spec)) and sd == seeds[0]:
                    y.append(z["y"]); fabric.append(z["fabric"]); image.append(z["image"])
                elif not np.array_equal(z["y"], first[(h, seeds[0])].scores(file)["y"]):
                    raise ValueError(f"{n}, hold {h}, seed {sd}: the test tiles differ, so the scores cannot be paired")
            rows.append(np.concatenate(parts))
        arrays[n] = np.stack(rows)
    y, fabric, image = np.concatenate(y), np.concatenate(fabric), np.concatenate(image)
    keep = np.isin(fabric, [f for f in np.unique(fabric) if y[fabric == f].sum() > 0])
    return y[keep], fabric[keep], image[keep], {n: a[:, keep] for n, a in arrays.items()}, len(seeds)


def interval(v: np.ndarray):
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def fmt(value, ci=None, digits=3) -> str:
    return f"{value:.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "")


def holm(p: list) -> list:
    """Holm-adjusted p-values, in the original order."""
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def auroc_rows(res: Results, group: str, dataset: str, variants: dict, phis, B: int = 1000) -> list:
    """One row per (variant, light level): macro AUROC with its interval. variants: label -> (filters, score kind)."""
    rows = []
    for label, (where, kind) in variants.items():
        for phi in phis:
            recs = res.select(group, dataset, **where)
            al = aligned({label: (recs, kind)}, f"{phi:g}") if recs else None
            if al is None:
                rows.append([label, f"{phi:g}", NOT_RUN, ""])
                continue
            y, fab, img, S, n = al
            b = analysis.boot(y, fab, img, S, B)[label]
            rows.append([label, f"{phi:g}", fmt(float(np.mean([analysis.macro(y, r, fab) for r in S[label]])), interval(b)), str(n)])
    return rows


def difference_rows(res: Results, comparisons: list, phis, B: int = 1000, adjust: bool = False) -> list:
    """Paired differences. comparisons: (label, group, dataset, filters_a, kind_a, group_b, filters_b, kind_b).

    The interval is over resampled images with the seeds averaged inside each resample; p is the two-sided share of
    resamples on the other side of zero. adjust=True adds Holm-adjusted p over the rows that were run."""
    rows, ps = [], []
    for label, ga, da, wa, ka, gb, wb, kb in comparisons:
        for phi in phis:
            ra, rb = res.select(ga, da, **wa), res.select(gb, da, **wb)
            al = aligned({"a": (ra, ka), "b": (rb, kb)}, f"{phi:g}") if ra and rb else None
            if al is None:
                rows.append([label, f"{phi:g}", NOT_RUN, "", "", ""]); ps.append(None)
                continue
            y, fab, img, S, n = al
            b = analysis.boot(y, fab, img, S, B)
            d = b["a"] - b["b"]
            value = float(np.mean([analysis.macro(y, x, fab) - analysis.macro(y, z, fab) for x, z in zip(S["a"], S["b"])]))
            p = max(2 * min(float((d <= 0).mean()), float((d >= 0).mean())), 1.0 / B)
            rows.append([label, f"{phi:g}", fmt(value, interval(d)), f"{p:.3f}", "", str(n)]); ps.append(p)
    done = [i for i, p in enumerate(ps) if p is not None]
    if adjust and done:
        for i, a in zip(done, holm([ps[i] for i in done])):
            rows[i][4] = f"{a:.3f}"
    return rows


def tuning_rows(res: Results, group: str = "G1", dataset: str = "aitex", phis=(1000, 10000, 100000)) -> list:
    """Per setting: network and statistic AUROC at every light level (mean over the tuning groups), and whether the
    network beat the statistic at every level, which is the gate of G1."""
    settings = sorted({(r.s["width"], r.s["steps"], r.s["lr"]) for r in res.select(group, dataset)})
    rows = []
    for width, steps, lr in settings:
        recs = [r for r in res.select(group, dataset) if (r.s["width"], r.s["steps"], r.s["lr"]) == (width, steps, lr)]
        net, stat = [], []
        for phi in phis:
            al = aligned({"net": (recs, "test"), "stat": (recs, "chi2")}, f"{phi:g}")
            y, fab, _, S, _ = al
            net.append(analysis.macro(y, S["net"][0], fab)); stat.append(analysis.macro(y, S["stat"][0], fab))
        rows.append([f"width {width}, steps {steps}, lr {lr:g}", *[f"{a:.3f} / {b:.3f}" for a, b in zip(net, stat)],
                     "yes" if all(a > b for a, b in zip(net, stat)) else "no"])
    return rows


def rule_rows(res: Results, group: str, dataset: str, sensor: str, phis, alpha: float = 0.05, beta: float = 0.05,
              splits: int = 200, unit: str = "image") -> list:
    """The decision rule per source image (or per tile) for one sensor, averaged over the seeds that have it."""
    recs = res.select(group, dataset, sensor=sensor, ablation=None)
    rows = []
    for phi in phis:
        g = f"{phi:g}"
        holds = {r.get("hold") for r in recs}
        seeds = sorted(sd for sd in {r.get("seed") for r in recs}       # only seeds that every hold-out group has
                       if all(any(r.get("hold") == h and r.get("seed") == sd for r in recs) for h in holds))
        tabs = []
        for sd in seeds:
            mine = {r.get("hold"): r for r in recs if r.get("seed") == sd}
            runs, share = {}, None
            for h, r in mine.items():
                z = dict(r.scores())
                if f"stages_{g}" not in z:
                    break                                          # this light level was not run
                runs[h] = z
                st = z[f"stages_{g}"]
                share = st / st[-1]
            if len(runs) < len(mine):
                continue
            tabs.append(analysis.rule_table(runs, sorted(runs), g, share, alpha, beta, splits, np.random.default_rng(sd), unit))
        if not tabs:
            rows.append([sensor, g, NOT_RUN, "", "", "", "", ""]); continue
        for rule in ("path", "stage"):
            m = {k: float(np.mean([t[rule]["same_source"][k] for t in tabs])) for k in ("missed", "false_flag", "released", "referred", "light_used")}
            rows.append([sensor, g, rule, *(f"{m[k]:.3f}" for k in ("missed", "false_flag", "released", "referred", "light_used")), str(len(tabs))])
        if unit == "image":
            u = tabs[0]["units"]
            rows.append([sensor, g, "units per part", f"{u['cal_defects']:.0f} defect, {u['cal_normals']:.0f} normal (calibration)",
                         f"needs {u['needed_for_alpha']} for alpha={alpha:g}", "", "", "", ""])
    return rows


def render_md(title: str, header: list, rows: list) -> str:
    out = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] or ["| " + " | ".join(NOT_RUN if i == 0 else "" for i in range(len(header))) + " |"]
    return "\n".join(out) + "\n"


def render_tex(title: str, header: list, rows: list) -> str:
    esc = lambda s: str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    body = " \\\\\n".join(" & ".join(esc(c) for c in r) for r in rows) if rows else esc(NOT_RUN) + " " + "&" * (len(header) - 1)
    return (f"% {title}\n\\begin{{tabular}}{{{'l' * len(header)}}}\n\\toprule\n{' & '.join(esc(h) for h in header)} \\\\\n\\midrule\n"
            f"{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n")


def robustness_rows(res: Results, group: str, dataset: str, levels: dict, phis, B: int = 1000, where=None) -> list:
    """AUROC of the single-pixel network (and of the line camera) at every operator level, from robustness.npz."""
    where = where or dict(sensor="spi", ablation=None)
    rows = []
    for kind, values in levels.items():
        for v in values:
            for phi in phis:
                recs = res.select(group, dataset, **where)
                al = aligned({"x": (recs, f"rob_{kind}_{v:g}")}, f"{phi:g}", file="robustness.npz") if recs else None
                if al is None:
                    rows.append([kind, f"{v:g}", f"{phi:g}", NOT_RUN, ""]); continue
                y, fab, img, S, n = al
                b = analysis.boot(y, fab, img, S, B)["x"]
                rows.append([kind, f"{v:g}", f"{phi:g}", fmt(float(np.mean([analysis.macro(y, r, fab) for r in S["x"]])), interval(b)), str(n)])
    return rows

