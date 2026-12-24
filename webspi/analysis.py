"""Numbers the paper reports, computed from saved scores: macro AUROC, image bootstrap, and the decision-rule tables.

Moved here from scripts/v2/summarise.py so they can be tested. `unit="tile"` is the original analysis, kept so
results/v2/summary.json can be reproduced; `unit="image"` calibrates and evaluates per source image.
"""
from __future__ import annotations

import numpy as np

from .decide import (FLAG, REFER, RELEASE, AnyStageRule, PerStageRule, min_units, missed, normalise, one_per_unit,
                     split_units)
from .metrics import auroc


def macro(y, s, fabric):
    """Mean over fabrics of the AUROC inside each fabric, so shade differences cannot help."""
    return float(np.nanmean([auroc(y[fabric == f], s[fabric == f]) for f in np.unique(fabric)]))


def boot(y, fabric, image, scores, B=1000, seed=0):
    """Bootstrap whole images inside fabric x has-defect strata. scores: name -> (n,) or (seeds, n).

    With several seeds the metric is averaged over the seeds inside each resample, so one interval covers both
    the choice of images and the training seed."""
    rng = np.random.default_rng(seed)
    st = {}
    for g in np.unique(image):
        i = np.flatnonzero(image == g)
        st.setdefault((fabric[i[0]], y[i].max()), []).append(i)
    out = {k: [] for k in scores}
    for _ in range(B):
        idx = np.concatenate([v[j] for v in st.values() for j in rng.integers(0, len(v), len(v))])
        for k, s in scores.items():
            out[k].append(np.mean([macro(y[idx], row[idx], fabric[idx]) for row in np.atleast_2d(s)]))
    return {k: np.array(v) for k, v in out.items()}


RULES = (("path", AnyStageRule), ("stage", PerStageRule))


def image_parts(N_img, S_img, rng, parts=3):
    """Split the source images of the calibration tiles into reference / calibration / evaluation, one tile per image.

    N_img, S_img: source image of every calibration normal tile and of every drawn-defect tile. Each image goes to
    exactly one part. Returns index arrays: ref (all normal tiles of the reference images), and for calibration
    (cn, cd) and evaluation (tn, td) ONE randomly chosen tile per image, so every kept tile is an independent unit.
    With parts=2 there is no evaluation part (the evaluation is a held-out fabric): returns ref, cn, cd only.
    """
    groups = split_units(np.concatenate([N_img, S_img]), parts, rng)
    pick = lambda img, ids: (lambda sel: sel[one_per_unit(img[sel], rng)] if len(sel) else sel)(np.flatnonzero(np.isin(img, ids)))
    out = dict(ref=np.flatnonzero(np.isin(N_img, groups[0])), cn=pick(N_img, groups[1]), cd=pick(S_img, groups[1]))
    if parts == 3:
        out.update(tn=pick(N_img, groups[2]), td=pick(S_img, groups[2]))
    return out


def rule_table(runs, holds, g, share, alpha, beta, splits, rng, unit="tile"):
    """Decision-rule results at light level `g` for every held-out group in `holds`.

    share: fraction of the tile's light used at each stage.
    unit="tile": calibration and evaluation halves are cut over tiles (the original analysis; tiles of one image can
                 sit on both sides, so it is optimistic).
    unit="image": cut over source images, one tile per image; also returns how many units each part had, and the
                 number `needed` for the quantile to exist at all. Needs calN_image / calS_image in the runs.
    """
    if unit not in ("tile", "image"):
        raise ValueError(unit)
    acc = {n: [] for n, _ in RULES}
    shift = {n: [] for n, _ in RULES}
    sizes = []
    for h in holds:
        r = runs[h]
        N, D = r[f"calN_{g}"], r[f"calS_{g}"]
        if unit == "image" and not ("calN_image" in r and "calS_image" in r):
            raise KeyError(f"{h}: no calN_image / calS_image in this run, so it cannot be calibrated per image; "
                           "it was made before image ids were saved. Use unit='tile' or rerun it.")
        for _ in range(splits):
            if unit == "image":
                p = image_parts(r["calN_image"], r["calS_image"], rng)
                ref, cn, cd, tn, td = N[p["ref"]], N[p["cn"]], D[p["cd"]], N[p["tn"]], D[p["td"]]
                sizes.append([len(cd), len(cn), len(td), len(tn)])
                if min(map(len, (ref, cn, cd, tn, td))) == 0:
                    continue
            else:
                n, d = rng.permutation(len(N)), rng.permutation(len(D))
                ref, cn, tn = np.array_split(N[n], 3)
                cd, td = np.array_split(D[d], 2)
            u = lambda s: normalise(ref, s)
            for name, R in RULES:
                rule = R.fit(u(cd), np.arange(len(cd)), u(cn), alpha=alpha, beta=beta)
                ad, kd = rule.run(u(td)); an, kn = rule.run(u(tn))
                acc[name].append([missed(ad, np.arange(len(ad))).mean(), (an == FLAG).mean(), (an == RELEASE).mean(),
                                  (an == REFER).mean(), share[kn].mean(), (ad == FLAG).mean()])
        rows = {name: [] for name, _ in RULES}                          # one row per repeat; a hold counts once
        if unit == "image":
            for _ in range(splits):
                p = image_parts(r["calN_image"], r["calS_image"], rng, parts=2)
                ref, cn, cd = N[p["ref"]], N[p["cn"]], D[p["cd"]]
                if min(map(len, (ref, cn, cd))) > 0:
                    shift_rows(rows, ref, cn, cd, r, g, share, alpha, beta, rng, one_normal_per_image=True)
        else:
            ref, cn = np.array_split(N, 2)
            shift_rows(rows, ref, cn, D, r, g, share, alpha, beta, rng, one_normal_per_image=False)
        for name, _ in RULES:
            shift[name].append(np.mean(rows[name], 0))
    out = {}
    for name, _ in RULES:
        m = np.mean(acc[name], 0)
        s = np.sum(shift[name], 0)
        out[name] = dict(
            same_source=dict(missed=m[0], false_flag=m[1], released=m[2], referred=m[3], light_used=m[4], defects_flagged=m[5]),
            new_fabric=dict(missed_defects=float(s[0]) if unit == "image" else int(s[0]), defects=int(s[1]) if unit == "tile" else float(s[1]),
                            false_flag=s[2] / s[4], released=s[3] / s[4], light_used=s[5] / s[4]))
    if unit == "image":
        out["units"] = dict(zip(("cal_defects", "cal_normals", "eval_defects", "eval_normals"), np.mean(sizes, 0).tolist()),
                            needed_for_alpha=min_units(alpha), needed_for_beta=min_units(beta), unit="source image")
    return out


def shift_rows(rows, ref, cn, cd, r, g, share, alpha, beta, rng, one_normal_per_image):
    """Calibrate on `ref`/`cn`/`cd` and run both rules on the held-out fabric; append one row per rule to `rows`."""
    yt, img = r["y"], r["image"]
    u = normalise(ref, r[f"test_{g}"])
    keep = np.ones(len(yt), bool)
    if one_normal_per_image:                    # one normal tile per source image; every defective tile stays
        normals = np.flatnonzero(yt == 0)
        keep[normals] = False
        keep[normals[one_per_unit(img[normals], rng)]] = True
    for name, R in RULES:
        rule = R.fit(normalise(ref, cd), np.arange(len(cd)), normalise(ref, cn), alpha=alpha, beta=beta)
        act, k = rule.run(u)
        ok = keep & (yt == 0)
        rows[name].append([missed(act[yt == 1], img[yt == 1]).sum(), len(np.unique(img[yt == 1])),
                            (act[ok] == FLAG).sum(), (act[ok] == RELEASE).sum(), ok.sum(), share[k[ok]].sum()])
