# webspi: single-pixel web inspection with a controlled miss rate

Working title: *How few photons does a fabric defect need? Single-pixel web inspection with a controlled miss rate.*

**Status: the codebase is ready and tested. No network has been trained on the final design.** Training is a separate step
that runs on a GPU (see [docs/v2/TRAINING_PLAN.md](docs/v2/TRAINING_PLAN.md)). Every result below is simulated light on
AITEX, one training seed, and comes from a file under [results/v2](results/v2).

## The question

At what light level can one detector decide that moving fabric is sound, while the chance of releasing a defect stays
below a chosen limit? The system makes a decision. It does not try to produce a picture.

## How it works

1. A 64 x 64 fabric tile meets M binary Hadamard patterns that scroll with the fabric. Both mirror directions are
   detected, and `y = (arm+ - arm-) / dose`. M is 8 to 128 (default 32), chosen on training fabrics only.
2. Patterns are ordered by defect variance divided by (fabric variance + noise), from training fabrics only, separately for
   each light level.
3. A closed-form Gaussian posterior after k patterns gives a mean image, a real uncertainty and `chi2`, the distance from
   normal fabric. It needs no training and is the detector that any network must beat.
4. `StageNet`, one small network for all stages and light levels, turns these into a defect score. `4 log chi2` also enters
   its last layer.
5. A path-wise conformal rule decides RELEASE, CONTINUE, FLAG or REFER, so that the missed-defect limit holds over all
   stages together.

The one light unit is `phi`: the photoelectrons that one pixel of reflectance 1 would give if lit and detected for the whole
time its tile takes to pass. Equal `phi` means equal light for every sensor. Cameras get the same prior and the same
number of task-ordered features as the single pixel, so the comparison is fair.

Specification: [docs/v2/ARCHITECTURE.md](docs/v2/ARCHITECTURE.md). Research and evidence: [docs/v2/RESEARCH_REPORT.md](docs/v2/RESEARCH_REPORT.md).

## What the saved results show (simulated, AITEX, no network)

Mean AUROC of the `chi2` statistic over the five fabrics that have defects, each held out in turn, three noise seeds.
Source: [results/v2/matched_subspace.json](results/v2/matched_subspace.json).

| Sensor (250 electrons read noise for cameras) | `phi` 1e3, 16 patterns | `phi` 1e4, 16 patterns | `phi` 1e5, 16 patterns |
|---|---|---|---|
| Single pixel, ideal photon counting | 0.822 | 0.864 | 0.856 |
| Camera, focused light | 0.715 | 0.855 | 0.853 |
| Camera, flood light | 0.509 | 0.583 | 0.749 |

- At `phi` = 1e3 the short single-pixel sets lead both cameras on every fabric. From 1e4 up, the focused-light camera ties.
- The lead needs photon counting. With real detectors at `phi` = 1e3 and 16 patterns the statistic falls to 0.644 for an
  avalanche photodiode and 0.501 for a plain photodiode ([results/v2/detector_check.json](results/v2/detector_check.json)).
- The pattern count was chosen by looking at these same fabrics. Choosing it on the other four fabrics each time gives
  0.805, 0.859 and 0.812 for the single pixel ([results/v2/matched_subspace.json](results/v2/matched_subspace.json), field `picked`).
- Pattern order matters ([results/v2/pattern_budget.json](results/v2/pattern_budget.json)).
- Networks trained on the older 512-pattern design are in `results/v2/lofo_*_spi512_s0.*`. They are a starting point, not a
  result of this paper, and at low light they scored below the statistic they were given.

Not claimed: that single-pixel sensing beats cameras in general; that the network reconstructs unseen fabric; that the
guarantee carries over to a new fabric. There are no real measurements yet; a bench test is the largest open gap.

## Install and test

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests/v2                             # CPU, trains nothing
```

The tests take optimiser steps only on random made-up tiles (at most five). Two tests need a GPU and skip without one.
One older test, `test_measurement_consistency_under_clean_and_defocused` in `tests/test_selective_inspection.py`, fails on
a clean clone of the earlier version too, because the trained pattern file it needs is not in the repository.

## Data

| Dataset | Role | Where |
|---|---|---|
| AITEX | development | `data/aitex` (in the repository) |
| RAW-FABRID | confirmation, scored once | download from <https://data.mendeley.com/datasets/db6g85xsyg/1> (CC BY 4.0) into `data/raw_fabrid/` |
| Lusitano | confirmation, scored once | download from <https://kailashhambarde.github.io/Lusitano/> into `data/lusitano/` |

Check the layout with `python scripts/v2/check_data.py`. Datasets, weights and run folders are never committed.

## Running the experiments

Everything is defined by config files in [configs/v2](configs/v2). The runner lists by default and trains only with `--go`.
The order to follow, with the pass condition of each step, is in [docs/v2/RUN_ORDER.md](docs/v2/RUN_ORDER.md).

```bash
python scripts/v2/run_grid.py --all                      # list every run (301 in all), trains nothing
python scripts/v2/train.py --config configs/v2/G0.yaml --run <id> --device cuda   # one run
python scripts/v2/run_grid.py --config configs/v2/G1.yaml --go --device cuda      # a whole set
python scripts/v2/make_tables.py                         # tables from finished runs, "not run" where none
python scripts/v2/make_figures.py                        # figures from finished runs
```

| Set | Runs | Purpose |
|---|---|---|
| G0 | 1 | timing and reproduction check |
| G1 | 24 | tuning |
| G2 | 80 | main runs on AITEX |
| G3 | 72 | ablations |
| G4 | 40 | learned baselines |
| G5 | 24 | real detectors |
| G6 | 60 | confirmation on RAW-FABRID and Lusitano |

`--go` refuses to start unless the protocol is committed, the settings are frozen where required, and, for G6, the user
confirms with `--confirm-once`. The protocol is in [docs/v2/PROTOCOL.md](docs/v2/PROTOCOL.md).

## Repository layout

| Path | Contents |
|---|---|
| `webspi/` | optics, Bayes posterior, network, engine, decision rule, data loaders, baselines, experiment runner, tables |
| `scripts/v2/` | command line entry points |
| `configs/v2/` | one file per run set, plus robustness levels |
| `tests/v2/` | tests for the package |
| `results/v2/` | saved scores and summaries behind every number above |
| `docs/v2/` | research report, architecture, build and training plans, protocol, paper outline |
| `docs/research/`, `benchmarks/`, `physics/`, `training/`, `utils/` | the earlier version, kept for the record |

## Earlier version (IC-PINOT)

The first version (IC-PINOT, also PI-GhostFormer) reconstructed images from ghost-imaging measurements with a transformer.
Its results are superseded, because the encoder could not tell which pattern gave which measurement, the photon budget
was off by a factor of about 960, a flat grey image beat it on PSNR on two datasets, and its uncertainty head was constant.
The full list with evidence is in [docs/v2/RESEARCH_REPORT.md](docs/v2/RESEARCH_REPORT.md). Its README is kept in
[docs/research/README_IC-PINOT.md](docs/research/README_IC-PINOT.md). Nothing was deleted.

## License

[MIT](LICENSE)
