"""Train exactly one network and save what it scored.

    python scripts/v2/train.py --config configs/v2/G0.yaml --run G0__aitex__01__spi__s0 --device cuda

Writes scores.npz and meta.json (seed, settings, git commit, library versions, GPU, seconds) under results/v2/runs,
and the weights, the checkpoint and the training log under runs/ (git ignores it). A run with a checkpoint
resumes from it; a finished run is never overwritten. Use scripts/v2/run_grid.py to list the run ids and to run many.
"""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from webspi import experiment, grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--run", required=True, help="run id, see run_grid.py")
    p.add_argument("--device", default="cuda"); p.add_argument("--frozen", default=grid.FROZEN)
    p.add_argument("--out", default="runs"); p.add_argument("--results", default="results/v2/runs")
    a = p.parse_args()
    runs = {r["id"]: r for r in experiment.expand(experiment.load_config(a.config))}
    if a.run not in runs:
        sys.exit(f"no run {a.run!r} in {a.config}; the first ids are:\n  " + "\n  ".join(list(runs)[:5]))
    experiment.run_spec(runs[a.run], device=a.device, frozen=grid.load_frozen(a.frozen), out_dir=a.out, results_dir=a.results)


if __name__ == "__main__":
    main()
