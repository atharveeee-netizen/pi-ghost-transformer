"""From a config file to one run: the list of runs, and what exactly one run does.

A config names a dataset with the groups to hold out, one full set of settings (no hidden defaults: a missing or an
unknown key is an error), and `axes`, the settings that vary from run to run. The runs are the product of
dataset x hold-out group x axes. `prepare` does everything before training and `run_spec` runs exactly one network.

Nothing in this module lets a test tile choose anything: the prior, the defect covariance, the pattern count and
order, the training batches and the calibration tiles all come from the training and calibration parts of the
split; the test part is only scored at the end. tests/v2/test_experiment.py watches the calls that could leak.
"""
from __future__ import annotations

import itertools
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import yaml

from . import data, detectors, engine, patterns
from .baselines.chi2 import Chi2Statistic
from .baselines.learned import HEADS, Learned
from .baselines.sequential import SequentialTest
from .data import Tiles, synth_defect

SENSORS = ("spi", "cam_flood", "cam_line", "clean", "raw_counts", "pattern_tokens")
ABLATIONS = (None, "no_chi2", "no_std", "no_match", "variance_order", "random_order", "patterns512")
UNTRAINED = ("sequential", "patchcore")
SETTINGS = ("sensor", "ablation", "detector", "web", "phis", "read_noise", "patterns", "candidates", "order", "width",
            "residual", "steps", "lr", "batch", "lam", "amp", "max_normal", "cal_fraction", "untrained", "ckpt_every", "log_every")
FROZEN_KEYS = ("width", "steps", "lr", "patterns")      # may be the word "frozen": taken from the file written after G1/G2
TOP = ("name", "description", "data", "settings", "axes")


def load_config(path: str) -> dict:
    """Read and check a config. Every setting must be written out."""
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    problems = []
    if set(cfg) != set(TOP):
        problems.append(f"top level must have exactly {TOP}, has {sorted(cfg)}")
    s, axes = cfg.get("settings", {}), cfg.get("axes", {})
    if set(s) != set(SETTINGS):
        problems.append(f"settings: missing {sorted(set(SETTINGS) - set(s))}, unknown {sorted(set(s) - set(SETTINGS))}")
    if "seed" not in axes or not axes["seed"]:
        problems.append("axes must list the seeds")
    problems += [f"axes: {k} is not a setting" for k in axes if k != "seed" and k not in SETTINGS]
    for name, d in cfg.get("data", {}).items():
        if set(d) != {"root", "kw", "holds"} or not d["holds"]:
            problems.append(f"data.{name} needs root, kw and a non-empty holds list")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return cfg


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def expand(cfg: dict) -> list:
    """Every run of the config, each a dict with a unique `id`."""
    keys, runs = list(cfg["axes"]), []
    for dataset, d in cfg["data"].items():
        for hold, combo in itertools.product(d["holds"], itertools.product(*cfg["axes"].values())):
            settings = {**cfg["settings"], **{k: v for k, v in zip(keys, combo) if k != "seed"}}
            seed = dict(zip(keys, combo))["seed"]
            varying = [f"{k}-{_fmt(v)}" for k, v in zip(keys, combo) if k not in ("seed", "sensor") and len(cfg["axes"][k]) > 1]
            ident = "__".join([cfg["name"], dataset, str(hold), settings["sensor"], f"s{seed}", *varying])
            runs.append(dict(id=ident, group=cfg["name"], dataset=dataset, root=d["root"], data_kw=d["kw"], hold=str(hold),
                             seed=int(seed), settings=settings))
    ids = [r["id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{cfg['name']}: run ids are not unique")
    return runs


def resolve(run: dict, frozen: dict | None) -> dict:
    """A copy of the run with every "frozen" setting replaced by the value in the frozen file, and the ablation applied."""
    s = dict(run["settings"])
    for k in FROZEN_KEYS:
        if s[k] == "frozen":
            if frozen is None or k not in frozen:
                raise FileNotFoundError(f"{run['id']}: setting {k!r} is 'frozen', but there is no frozen file with it yet "
                                        "(it is written after G1 and G2)")
            s[k] = frozen[k]
    if s["sensor"] not in SENSORS:
        raise ValueError(f"sensor {s['sensor']!r} is not one of {SENSORS}")
    if s["ablation"] not in ABLATIONS:
        raise ValueError(f"ablation {s['ablation']!r} is not one of {ABLATIONS}")
    if any(u not in UNTRAINED for u in s["untrained"]):
        raise ValueError(f"untrained must be a list drawn from {UNTRAINED}")
    if s["ablation"] == "patterns512":
        s["patterns"] = 512
    if s["ablation"] in ("variance_order", "random_order"):
        s["order"] = s["ablation"][:-6]
    return {**run, "settings": s}


def hold_codes(hold: str) -> list:
    if hold in ("TBD", "", None):
        raise ValueError("this config's hold-out group is not set yet: run scripts/v2/check_data.py on the downloaded "
                         "dataset and write the group into the config before starting")
    return hold.split("+")


@dataclass
class Prepared:
    """Everything a run has before training: the three parts of the data, the fitted prior and the front ends."""
    run: dict
    train: Tiles
    cal: Tiles
    test: Tiles
    model: patterns.FabricModel
    fronts: list
    counts: dict            # light level -> number of patterns or camera features
    net_kw: dict
    match: bool


def _count(s, phi, chooser):
    p = s["patterns"]
    if p == "auto":
        return chooser()
    return int(p[phi] if isinstance(p, dict) else p)


def build_fronts(s: dict, m, train: Tiles, seed: int, device: str):
    """One front end per light level for this sensor, each with the pattern count and order chosen for its own level."""
    side = train.x.shape[-1]
    det = detectors.PRESETS[s["detector"]]
    web = detectors.Web(rows=side, **s["web"])
    fronts, counts = [], {}
    if s["sensor"] == "clean":
        return [engine.CleanFront(m.C, m.mu, np.linalg.eigh(m.C), device)], {}
    for phi in map(float, s["phis"]):
        if s["sensor"] in ("spi", "raw_counts", "pattern_tokens"):
            M = _count(s, phi, lambda: patterns.select_pattern_count(train, phi, tuple(s["candidates"]), det, web, seed))
            rows = patterns.ordered_rows(m, phi, M, s["order"], det, web, seed)
            detectors.check_rate(detectors.photoelectron_rate(phi, m.xbar, m.C.shape[0], web), det)
            fronts.append(engine.SpiFront(phi, rows, m.C, m.mu, m.xbar, patterns.halvings(M), device, **det.sensor_args(M, web)))
        else:
            light = s["sensor"][4:]
            M = _count(s, phi, lambda: patterns.select_camera_feature_count(train, phi, s["read_noise"], light, tuple(s["candidates"]), seed))
            rows = patterns.camera_task_rows(m, phi, M, s["read_noise"], light)
            fronts.append(engine.FeatureCameraFront(phi, m.C, m.mu, m.xbar, s["read_noise"], light, rows, side, device))
        counts[f"{phi:g}"] = M
    return fronts, counts


def prepare(run: dict, tiles: Tiles | None = None, device: str = "cpu") -> Prepared:
    """Split the data, fit the prior on the training part, build the front ends. Trains nothing."""
    s = run["settings"]
    T = tiles if tiles is not None else data.load(run["dataset"], run["root"], **run["data_kw"])
    if str(run["hold"]).startswith("images:"):              # no fabric names: hold out a share of the source images, fixed split
        held = data.split_by_image(T, (1 - float(run["hold"][7:]), float(run["hold"][7:])), seed=0)[1]
    else:
        held = np.isin(T.fabric, hold_codes(run["hold"]))
    if not held.any() or held.all():
        raise ValueError(f"hold-out group {run['hold']!r} must select some, but not all, of the tiles")
    rest, test = T[~held], T[held]
    drop = np.random.default_rng(1000).permutation(np.flatnonzero(test.y == 0))[s["max_normal"]:]
    test = test[np.setdiff1d(np.arange(len(test)), drop)]       # same tiles for every seed and sensor, so scores can be paired
    fit, cal = data.split_by_image(rest, (1 - s["cal_fraction"], s["cal_fraction"]), seed=run["seed"])
    train, cal = rest[fit], rest[cal]
    m = patterns.fit_fabric(train, np.random.default_rng(3000 + run["seed"]))     # its own stream: the test part never moves it
    fronts, counts = build_fronts(s, m, train, run["seed"], device)
    return Prepared(run, train, cal, test, m, fronts, counts, net_kw(s), s["ablation"] != "no_match")


def net_kw(s: dict) -> dict:
    return dict(width=int(s["width"]), residual=bool(s["residual"]), use_chi2=s["ablation"] != "no_chi2",
                use_std=s["ablation"] != "no_std")


def calibration_arrays(P: Prepared, rng: np.random.Generator) -> dict:
    """Normal and drawn-defect tiles the decision rule is calibrated on, with the source image of each.

    Real defective calibration tiles (calD) are kept for reporting. Drawn defects are made on normal tiles
    that are not in `calN` when there are enough of them."""
    cal, test = P.cal, P.test
    n_idx, d_idx = np.flatnonzero(cal.y == 0), np.flatnonzero(cal.y == 1)
    pick = rng.permutation(n_idx)
    drawn = pick[:600]
    n_idx = pick[600:1800] if len(pick) > 1200 else pick
    tn = np.flatnonzero(test.y == 0)
    tn = tn[rng.permutation(len(tn))[:600]]
    return dict(calN=cal.x[n_idx], calN_image=cal.image[n_idx],
                calS=np.stack([synth_defect(t, rng) for t in cal.x[drawn]]), calS_image=cal.image[drawn],
                calD=cal.x[d_idx], calD_image=cal.image[d_idx],
                teS=np.stack([synth_defect(t, rng) for t in test.x[tn]]), teS_image=test.image[tn])


def git_state(root: str = ".") -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
    try:
        dirty = run("status", "--porcelain", "--", ".", ":!results", ":!runs")
        return dict(commit=run("rev-parse", "HEAD") or "unknown", dirty=bool(dirty))
    except OSError:
        return dict(commit="unknown", dirty=None)


def environment(device: str) -> dict:
    gpu = torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == "cuda" else None
    import scipy
    return dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), device=device, gpu=gpu, threads=torch.get_num_threads())


def run_spec(run: dict, tiles: Tiles | None = None, device: str = "cpu", frozen: dict | None = None,
             out_dir: str | None = None, results_dir: str | None = None, log=print) -> dict:
    """Run exactly one network (or, for sensors with nothing to learn, none) and save what it scored.

    out_dir (git-ignored): weights, checkpoint, training log. results_dir (committed): scores.npz and meta.json.
    meta.json is written last, so its presence means the run finished. An existing meta.json is never overwritten.
    """
    run = resolve(run, frozen)
    s = run["settings"]
    folder = lambda root: os.path.join(root, run["group"], run["id"]) if root else None
    out, res = folder(out_dir), folder(results_dir)
    if res and os.path.exists(os.path.join(res, "meta.json")):
        raise FileExistsError(f"{run['id']} already has a result; results are never overwritten")
    for d in (out, res):
        if d:
            os.makedirs(d, exist_ok=True)
    t0 = time.time()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    P = prepare(run, tiles, device)
    t_setup = time.time() - t0
    rng = np.random.default_rng(2000 + run["seed"])
    sensor = s["sensor"]
    train_kw = dict(steps=int(s["steps"]), batch=int(s["batch"]), lr=float(s["lr"]), seed=run["seed"], device=device,
                    amp=bool(s["amp"]), log_every=int(s["log_every"]), ckpt_every=int(s["ckpt_every"]),
                    log_path=os.path.join(out, "train.jsonl") if out else None, ckpt=os.path.join(out, "train.ckpt") if out else None)
    t1 = time.time()
    learner = net = None
    if sensor in HEADS:
        learner = Learned(sensor, **train_kw).fit(P.fronts, P.train)
        n_params = sum(p.numel() for p in learner.head.net.parameters())
    else:
        net = engine.train(P.fronts, P.train, P.model.tex, lam=float(s["lam"]), net_kw=P.net_kw, match=P.match, **train_kw)
        n_params = sum(p.numel() for p in net.parameters())
    t_train = time.time() - t1

    t2 = time.time()
    cal = calibration_arrays(P, rng) if net is not None else {}
    out_arrays = dict(y=P.test.y, image=P.test.image, fabric=P.test.fabric,
                      **{k: v for k, v in cal.items() if k.endswith("_image")})
    sequential = SequentialTest(P.model) if "sequential" in s["untrained"] else None
    for f in P.fronts:
        g = f"{f.phi:g}" if f.phi is not None else "clean"
        stages = np.array(getattr(getattr(f, "post", None), "stages", (1,)))
        out_arrays[f"stages_{g}"] = stages
        if learner is not None:
            out_arrays[f"test_{g}"] = learner.scores(f, P.test.x, seed=1)
            out_arrays[f"chi2_{g}"] = Chi2Statistic().scores(f, P.test.x, seed=1)
        else:
            S, Q, _ = engine.score(net, f, P.test.x, P.model.tex, seed=1)
            out_arrays[f"test_{g}"], out_arrays[f"chi2_{g}"] = S, Q
            for name in ("calN", "calS", "calD", "teS"):
                if len(cal[name]):
                    out_arrays[f"{name}_{g}"] = engine.score(net, f, cal[name], P.model.tex, seed=2)[0]
        if sequential and isinstance(f, engine.SpiFront):
            out_arrays[f"sequential_{g}"] = sequential.fit([f], P.train).scores(f, P.test.x, seed=1)
        if "patchcore" in s["untrained"] and sensor.startswith("cam"):
            from .baselines.patchcore import PatchCore
            out_arrays[f"patchcore_{g}"] = PatchCore(seed=run["seed"]).fit([f], P.train).scores(f, P.test.x, seed=1)
    t_score = time.time() - t2

    meta = dict(run={k: v for k, v in run.items() if k != "settings"}, settings=s, counts=P.counts, parameters=n_params,
                tiles=dict(train=len(P.train), cal=len(P.cal), test=len(P.test), test_defects=int(P.test.y.sum())),
                seconds=dict(setup=t_setup, train=t_train, score=t_score, per_step=t_train / max(int(s["steps"]), 1)),
                peak_cuda_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if device.startswith("cuda") else None,
                git=git_state(), environment=environment(device))
    if out:
        torch.save((learner.head.net if learner else net).state_dict(), os.path.join(out, "weights.pt"))
    if res:
        np.savez_compressed(os.path.join(res, "scores.npz"), **out_arrays)
        json.dump(meta, open(os.path.join(res, "meta.json"), "w"), indent=1)
    log(f"{run['id']}: setup {t_setup:.0f}s, train {t_train:.0f}s, score {t_score:.0f}s")
    return dict(meta=meta, scores=out_arrays)


def load_trained(run: dict, results_dir: str, out_dir: str, tiles: Tiles | None = None, device: str = "cpu"):
    """Rebuild a finished run (same split, prior and front ends, same pattern counts) and load its weights.

    The counts are read from the run's meta.json instead of chosen again. Returns (Prepared, network in eval mode)."""
    from .net import StageNet
    meta = json.load(open(os.path.join(results_dir, run["group"], run["id"], "meta.json")))
    settings = dict(meta["settings"])
    if meta["counts"]:
        settings["patterns"] = {float(k): v for k, v in meta["counts"].items()}
    P = prepare({**run, "settings": settings}, tiles, device)
    net = StageNet(**P.net_kw)
    net.load_state_dict(torch.load(os.path.join(out_dir, run["group"], run["id"], "weights.pt"), map_location="cpu", weights_only=True))
    return P, net.to(device).eval()


def robustness_scores(P: Prepared, net, levels: dict, seed: int = 1) -> dict:
    """Score the test tiles of a trained run through every operator at every level (robustness.py). Trains nothing.

    levels: operator -> list of levels, e.g. {"scroll_px": [1, 2, 4]}. Keys of the result are
    rob_<operator>_<level>_<light level> (n, K); operators that do not fit the sensor are left out."""
    from . import robustness
    s, out = P.run["settings"], {}
    web = detectors.Web(rows=P.train.x.shape[-1], **s["web"])
    for f in P.fronts:
        M = P.counts.get(f"{f.phi:g}")
        for kind, values in levels.items():
            for v in values:
                g = robustness.perturb(f, kind, v, web.tile_s / M if M else None)
                if g is not None:
                    out[f"rob_{kind}_{v:g}_{f.phi:g}"] = engine.score(net, g, P.test.x, P.model.tex, seed=seed)[0]
    return out

