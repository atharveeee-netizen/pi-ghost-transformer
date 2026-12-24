# Stage 1: prepare the whole codebase (no training)

Goal: a complete, tested, pushed codebase in which every later GPU run is one command. Read `ARCHITECTURE.md` first.

**No training in this stage.** Optimiser steps are allowed only inside unit tests: random tiles, at most 5 steps, result thrown
away. Do not start `run_lofo.py`, `train.py` or any grid, on any dataset, not even "to check that it learns".

Work through the phases in order. Each phase ends with its tests passing and one commit.

## What already exists (tested)

| Path | State |
|---|---|
| `webspi/optics.py`, `bayes.py`, `net.py`, `decide.py`, `data.py`, `engine.py`, `metrics.py` | Working on CPU, 17 tests |
| `scripts/v2/run_lofo.py` | One held-out fabric, one sensor. Default now 32 patterns, stages 8/16/32 |
| `scripts/v2/phase_map.py`, `pattern_budget.py`, `matched_subspace.py`, `detector_check.py` | Finished analyses that train nothing |
| `scripts/v2/summarise.py` | Turns saved scores into every reported number, with intervals over whole images |
| `results/v2/*.json`, `*.npz` | Results of 23 and 24 December 2026. The `spi512` files are the OLD 512-pattern design |

## Phase 0. Set up

1. Record `git status`, the current commit and the Python, PyTorch and CUDA versions. Stop if there are uncommitted changes.
2. Create branch `v2-webspi` from `main`.
3. Copy the package in, and apply `v2_fixes.patch` with `git apply --check` first. It corrects three old files:
   - `benchmarks/sanity_checks.py`: the photon sweep set a value that sampling never reads.
   - `scripts/run_shift_benchmark.py` and `tests/test_selective_inspection.py`: "defocus" used index 4, which is astigmatism.
   If the check fails only because of line endings, add `--ignore-whitespace`. Do not commit the patch file itself.
4. Run `python -m pytest -q tests/v2`. Expect 17 passed. Commit.
5. Run the old tests and record what fails. `test_measurement_consistency_under_clean_and_defocused` failed on a clean clone
   before any change, because the trained pattern file is not in the repository. Report it. Do not edit it to pass.

## Phase 1. Finish the core

| Task | File | Done when |
|---|---|---|
| Run on GPU or CPU with one `device` argument. Cholesky factors in float64, network in float32 | `bayes.py`, `engine.py`, `optics.py` | CPU and GPU posterior agree to 1e-4 on the same input. GPU test skips cleanly without a GPU |
| Cache the 4096 x 4096 pattern projections, which `order_by_task` recomputes at every call | `patterns.py` (new; move the three ordering functions here and keep the old import names) | Same order as before on a fixed seed |
| `select_pattern_count(train_tiles, phi, candidates=(8,16,32,64,128))`: leave one TRAINING fabric out in turn, score the statistic, return the best count | `patterns.py` | A test proves that changing the held-out fabric's tiles cannot change the choice |
| Different pattern count per light level in one network | `engine.py` | Unit test with two fronts of different length |
| Detector presets: `counting`, `apd`, `photodiode`, with amplifier noise computed from the pattern time | `detectors.py` (new) | Values match `scripts/v2/detector_check.py` |
| Count-rate check: photoelectrons per second for a given `phi`, a warning above the detector's limit, and dead-time loss `m = n / (1 + n tau)` | `detectors.py` | Test against the formula |
| Fixed number of steps, last weights used, no choice of epoch by test score | `engine.py` | No test-set argument reaches `train()` |
| Checkpoint every N steps and exact resume (weights, optimiser, schedule, random states) | `engine.py` | 5 steps straight equal 3 + 2 steps after resume, on CPU |
| One JSON line per logged step: loss, learning rate, light level, stage | `engine.py` | File parses |

## Phase 2. Data

1. Keep `webspi/data.py` for AITEX. Add `webspi/raw_fabrid.py` and `webspi/lusitano.py`, both returning the same `Tiles` object,
   and `load(name, root)` as the single entry point.
2. RAW-FABRID (CC BY 4.0): 709 images of 1792 x 1024, 204 masks, metadata in `RAW_FABRID_HighRes_Metadata.csv`. Use the
   full-resolution images and masks, not the ready-made 256 x 256 patches, whose train and test patches may share an image.
   Read the metadata before deciding the split. If it names the fabric or the maker, split by it. If not, split by source image
   and say so everywhere the result appears.
3. Lusitano: 32,000 defect-free training images, image-level labels only, no fabric names found. Its paper gives two different
   test-set sizes, so count the files. Score an image by its highest tile.
4. `scripts/v2/check_data.py`: print images, tiles, defective tiles and images per fabric, and the tile size in mm where known.
   For AITEX it must print 11,634 tiles, 228 defective, from 60 defect images.
5. Do not download the two new datasets by yourself and do not commit them. Print the download page and the expected folder.
   Loader tests use small synthetic folders with the same layout.

## Phase 3. Baselines

All in `webspi/baselines/`, all returning `(n, K)` scores through the same interface, all given the same light, the same training
tiles and the same matched sampling.

| Baseline | Trained? | Purpose |
|---|---|---|
| `chi2` statistic (exists) | No | What the network must beat |
| Sequential test: log-likelihood ratio of normal against defective, using the drawn-defect covariance | No | The classical answer to "when to stop" |
| PatchCore on the camera image, ImageNet features, memory bank from defect-free training tiles | No | Strong camera-side method |
| Raw-count network: a small MLP on the measurements in fixed pattern order | Yes | Tests whether the posterior is needed at all |
| Pattern-token transformer: each token joins the pattern with its measurement | Yes | Closest to recent ghost-imaging transformers |

Test for each: output shape, a changed pattern order changes the input it sees, and a 3-step run on random tiles.

## Phase 4. Experiment runner

1. `configs/v2/*.yaml`: one file per run set of `TRAINING_PLAN.md` (G0 to G6). No hidden defaults: every value is written out.
2. `scripts/v2/train.py --config … --run …`: exactly one network. Saves scores, config, git commit, library versions, GPU name,
   seconds, and the weights to a folder that git ignores.
3. `scripts/v2/run_grid.py --config …`:
   - with no other flag it only LISTS the runs, how many there are and which are finished;
   - `--go` starts them, skips finished ones and resumes broken ones;
   - `--go` refuses to start while the git tree has uncommitted changes, or before `PROTOCOL.md` is committed.
4. `scripts/v2/make_tables.py` and `make_figures.py`: LaTeX, Markdown and figures from result files only. Missing runs print as
   "not run". No number is ever typed by hand.
5. Update `summarise.py` for several seeds: average the metric over seeds inside each image resample.
6. Robustness operators for later evaluation, each with a test: scroll error (exists), defocus with Noll index 4 at array index 3
   and a kernel that keeps at least 99% of its energy, light drift of +-20%, dark counts, dead time.

## Phase 5. Repository

1. Rewrite `README.md`: what the project now does, status ("codebase ready, training not started"), install, tests, one command
   per run set. Only numbers that exist in `results/v2`, each with its file name, and labelled simulated and one seed.
2. Add a short "Earlier version (IC-PINOT)" section that says its results are superseded and why, linking to
   `docs/v2/RESEARCH_REPORT.md`. Keep the old code and results. Delete nothing.
3. `docs/v2/PROTOCOL.md`: copy the protocol section of `TRAINING_PLAN.md`. This is what is fixed before training.
4. `docs/v2/PAPER_DRAFT.md`: the outline from the research report, with `TODO(result: <file>)` wherever a number belongs.
5. Correct the seven references listed in the research report in `docs/research/PAPER_DRAFT.md` and
   `docs/research/LITERATURE_REVIEW.md`. Open each DOI yourself before writing it. If one cannot be confirmed, remove it and say so.
6. `requirements.txt`: add what was used (`pyyaml`, `pytest`), with lower bounds that were really tested.
7. `.github/workflows/tests.yml`: `tests/v2` on CPU. `.gitignore`: weights, run folders and the two new datasets.

## Phase 6. Final check and push

1. Fresh clone of the branch into a temporary folder, install, run `tests/v2`, `check_data.py`, and `run_grid.py` in listing mode
   for every config. Fix what breaks.
2. Confirm that no training happened: no new weights, no new scores in `results/v2`.
3. Check the diff for secrets, datasets, weights and files above 5 MB.
4. Push `v2-webspi` and open a pull request to `main`. Do not merge, do not force-push, do not rewrite history.
5. Report: what was built, test counts, what failed or was skipped, the run list with its total, and what the user must do before
   Stage 2 (download data, check GPU). Then stop.
