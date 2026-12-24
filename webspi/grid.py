"""The list of runs, what is finished, and the guards that stand between `--go` and a real training run."""
from __future__ import annotations

import glob
import os
import subprocess

import yaml

from . import experiment

CONFIG_DIR = "configs/v2"
FROZEN = f"{CONFIG_DIR}/frozen.yaml"
PROTOCOL = "docs/v2/PROTOCOL.md"
TAG = "v2-frozen"
NEEDS_FROZEN = ("G2", "G3", "G4", "G5", "G6")        # settings taken from G1's tuning
NEEDS_TAG = ("G3", "G4", "G5", "G6")                 # after G2, nothing may change
CONFIRMATION = ("G6",)                               # scores RAW-FABRID and Lusitano once: the user must say so


def config_paths(folder: str = CONFIG_DIR) -> list:
    return sorted(p for p in glob.glob(f"{folder}/G*.yaml"))


def load_frozen(path: str = FROZEN):
    return yaml.safe_load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def finished(run: dict, results_dir: str) -> bool:
    return os.path.exists(os.path.join(results_dir, run["group"], run["id"], "meta.json"))


def started(run: dict, out_dir: str) -> bool:
    return os.path.exists(os.path.join(out_dir, run["group"], run["id"], "train.ckpt"))


def listing(paths, results_dir: str = "results/v2/runs", out_dir: str = "runs", seconds_per_step: float | None = None) -> str:
    """One line per config and a total. Reads only the configs: no data, no model."""
    lines, total, done, steps_all, unknown = [], 0, 0, 0, 0
    for p in paths:
        cfg = experiment.load_config(p)
        runs = experiment.expand(cfg)
        fin = sum(finished(r, results_dir) for r in runs)
        res = sum(started(r, out_dir) and not finished(r, results_dir) for r in runs)
        steps = [r["settings"]["steps"] for r in runs]
        known = sum(s for s in steps if isinstance(s, int))
        unk = sum(not isinstance(s, int) for s in steps)
        total, done, steps_all, unknown = total + len(runs), done + fin, steps_all + known, unknown + unk
        lines.append(f"{cfg['name']:3s} {len(runs):4d} runs  {fin:4d} finished  {res:3d} to resume   "
                     f"{known:>9,d} steps" + (f" + {unk} runs with frozen steps" if unk else "") + f"   {cfg['description']}")
    lines.append(f"{'':3s} {total:4d} runs  {done:4d} finished" + f"   {steps_all:>9,d} steps known" + (f", {unknown} runs not yet known" if unknown else ""))
    if seconds_per_step:
        lines.append(f"at {seconds_per_step:g} s per step the known steps take {steps_all * seconds_per_step / 3600:,.1f} hours")
    return "\n".join(lines)


def _git(*a) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def go_problems(cfg: dict, runs: list, frozen, confirm: bool = False) -> list:
    """Reasons `--go` must not start. An empty list means every guard is satisfied."""
    problems, name = [], cfg["name"]
    if experiment.git_state()["dirty"]:
        problems.append("the git tree has uncommitted changes (results/ and runs/ do not count): commit first")
    if not _git("ls-files", PROTOCOL) or _git("status", "--porcelain", "--", PROTOCOL):
        problems.append(f"{PROTOCOL} is not committed: the protocol must be fixed before the first run")
    if name in NEEDS_FROZEN and frozen is None:
        problems.append(f"{FROZEN} does not exist yet: it is written from the tuning results (G1)")
    if name in NEEDS_TAG and not _git("tag", "--list", TAG):
        problems.append(f"git tag {TAG} is missing: after G2 the settings are frozen and tagged")
    if name in CONFIRMATION and not confirm:
        problems.append("this scores the confirmation data once: pass --confirm-once after the user has said yes")
    for r in runs:
        try:
            experiment.resolve(r, frozen)
            experiment.hold_codes(r["hold"])
        except (FileNotFoundError, ValueError) as e:
            problems.append(str(e))
            break
    return problems
