"""Score a trained run through the robustness operators. Trains nothing.

    python scripts/v2/robustness.py --config configs/v2/G2.yaml --run G2__aitex__01__spi__s0 --device cuda

Needs the run's weights (runs/) and meta.json (results/v2/runs). Writes robustness.npz next to the run's scores,
with the same test tiles, and never overwrites an existing one. Levels: configs/v2/robustness.yaml.
"""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import yaml
from webspi import experiment, grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--run", required=True)
    p.add_argument("--levels", default=os.path.join(grid.CONFIG_DIR, "robustness.yaml"))
    p.add_argument("--device", default="cuda"); p.add_argument("--out", default="runs"); p.add_argument("--results", default="results/v2/runs")
    a = p.parse_args()
    runs = {r["id"]: r for r in experiment.expand(experiment.load_config(a.config))}
    if a.run not in runs:
        sys.exit(f"no run {a.run!r} in {a.config}")
    target = os.path.join(a.results, runs[a.run]["group"], a.run, "robustness.npz")
    if os.path.exists(target):
        sys.exit(f"{target} exists; results are never overwritten")
    P, net = experiment.load_trained(runs[a.run], a.results, a.out, device=a.device)
    scores = experiment.robustness_scores(P, net, yaml.safe_load(open(a.levels, encoding="utf-8")))
    np.savez_compressed(target, y=P.test.y, image=P.test.image, fabric=P.test.fabric, **scores)
    print(f"{a.run}: {len(scores)} score arrays written to {target}")


if __name__ == "__main__":
    main()
