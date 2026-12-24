"""List the runs of a config, or start them.

    python scripts/v2/run_grid.py --all                          # every config, the run counts and the grand total
    python scripts/v2/run_grid.py --config configs/v2/G2.yaml    # the runs of one config and which are finished
    python scripts/v2/run_grid.py --all --seconds-per-step 0.5   # plus an estimate from a measured speed

Without --go this trains nothing and reads no data. --go starts the unfinished runs of ONE config, one after the other,
resumes a broken run from its checkpoint, and refuses to start while any guard in webspi/grid.py is not met.
"""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from webspi import experiment, grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config"); p.add_argument("--all", action="store_true")
    p.add_argument("--results", default="results/v2/runs"); p.add_argument("--out", default="runs")
    p.add_argument("--seconds-per-step", type=float)
    p.add_argument("--go", action="store_true", help="really train the unfinished runs of --config")
    p.add_argument("--device", default="cuda"); p.add_argument("--only", default="", help="run only ids containing this text")
    p.add_argument("--confirm-once", action="store_true", help="G6 only: the user agreed to score the confirmation data once")
    a = p.parse_args()
    if a.all == bool(a.config):
        p.error("give exactly one of --all and --config")
    paths = grid.config_paths() if a.all else [a.config]
    if not a.go:
        print(grid.listing(paths, a.results, a.out, a.seconds_per_step))
        if a.config:
            for r in experiment.expand(experiment.load_config(a.config)):
                state = "finished" if grid.finished(r, a.results) else "resumable" if grid.started(r, a.out) else "to do"
                print(f"  {state:9s} {r['id']}")
        return
    if a.all:
        p.error("--go works on one config at a time")
    cfg = experiment.load_config(a.config)
    runs = [r for r in experiment.expand(cfg) if a.only in r["id"]]
    frozen = grid.load_frozen()
    problems = grid.go_problems(cfg, runs, frozen, a.confirm_once)
    if problems:
        sys.exit("not starting:\n  " + "\n  ".join(problems))
    todo = [r for r in runs if not grid.finished(r, a.results)]
    print(f"{cfg['name']}: {len(todo)} of {len(runs)} runs to do on {a.device}", flush=True)
    for i, r in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}]", flush=True)
        experiment.run_spec(r, device=a.device, frozen=frozen, out_dir=a.out, results_dir=a.results)


if __name__ == "__main__":
    main()
