# What to follow after what

The order of work from here to a submitted paper. Tick a box only when its pass condition is met. Nothing has been trained
yet; the code is on the branch `v2-webspi` (pull request 1). The reasons behind each gate are in
[TRAINING_PLAN.md](TRAINING_PLAN.md), the fixed settings are in [PROTOCOL.md](PROTOCOL.md), and the evidence so far is in
[HANDOFF.md](HANDOFF.md).

## The order in one list

- [ ] **A1** Decide the calibration share (section A).
- [ ] **A2** Download RAW-FABRID and Lusitano, then run `check_data.py` (section A).
- [ ] **A3** Review pull request 1 and decide where the lab machine gets the code from (section A).
- [ ] **B1** Set up the lab machine and pass the checks (section B).
- [ ] **G0a** Reproduce the statistic table within 0.02.
- [ ] **G0b** Train one network, record its time, wait for the owner's yes.
- [ ] **G1** Tuning, 24 networks. Gate: the network beats the statistic at every light level.
- [ ] **F** Write `configs/v2/frozen.yaml`, commit.
- [ ] **G2** Main AITEX runs, 80 networks. Then tag `v2-frozen`.
- [ ] **R** Robustness on the G2 weights (trains nothing).
- [ ] **G3** Ablations, 72 networks.
- [ ] **G4** Learned baselines, 40 networks.
- [ ] **G5** Real detectors, 24 networks.
- [ ] **G6** Confirmation on RAW-FABRID and Lusitano, 60 networks, scored once, only after the owner says so.
- [ ] **P** Tables, figures, paper, bench measurement, submission (section D).

Total planned: 1 + 24 + 80 + 72 + 40 + 24 + 60 = 301 networks. If RAW-FABRID can be split by fabric, G6 grows; say the new
total before starting.

After every step: run `make_tables.py` and `make_figures.py` (never type a number), look at the training curves and at 20 of
the worst mistakes, commit the score files and tables (not weights, nothing above 5 MB), push to `v2-webspi`, and tell the
owner the result of the gate in plain words, with intervals and with what failed.

## A. Before the lab (can be done now, on any machine)

**A1. Calibration share.** The per-image decision rule needs at least 19 calibration images per part at 5% limits, and AITEX
gives about 37 to 42 per held-out group with the current share of 20%. Two options: (a) keep `cal_fraction: 0.2` in the
configs and report the unit counts, or (b) raise it to about 0.4. Recommendation: (b), because with (a) the rule will refer
almost everything. Either way, decide before G1: changing it later changes what the tuning saw.

**A2. Data.**
- RAW-FABRID: <https://data.mendeley.com/datasets/db6g85xsyg/1> (CC BY 4.0) into `data/raw_fabrid/`.
- Lusitano: <https://kailashhambarde.github.io/Lusitano/> (`nondefects.7z` and `test.zip`, about 12.5 GB) into `data/lusitano/`.
- Then `python scripts/v2/check_data.py`. It prints group, tile and defect counts for each dataset. Read it: it tells you
  whether RAW-FABRID names its fabrics (then hold out fabric codes) or not (then hold out a fraction of images, and every
  table says "new images", not "new fabric"). Count the Lusitano test files yourself; its paper gives two sizes.
- Do not look at any score from these two datasets before G6.

**A3. The code.** Review pull request 1. The lab machine can clone the branch directly
(`git clone -b v2-webspi https://github.com/atharveeee-netizen/pi-ghost-transformer.git`) or, after you merge, `main`.
Merging is your decision.

## B. Lab machine

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # the CUDA build that matches the lab driver
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q tests/v2           # with a GPU, the 2 skipped tests run too: expect 154 passed
python scripts/v2/check_data.py
python scripts/v2/run_grid.py --all    # lists 301 runs, 0 finished, trains nothing
```

Pass: CUDA is available, 154 passed, three datasets found, 301 listed. If a test fails on the GPU, stop and show the
output; do not edit the test.

## C. Training, in this order

Every `--go` run trains. Each starts only on the owner's word for that step. Runs are resumable: if a job dies, run the same
command again.

**G0a. Reproduce the statistic.** Write to a new file, never over the saved one:

```bash
python scripts/v2/matched_subspace.py --out results/v2/matched_subspace_rerun.json
```

Pass: the means over the five fabrics at 16 patterns or features are within 0.02 of this table (the table is
`results/v2/matched_subspace.json`):

| | 1e3 | 1e4 | 1e5 |
|---|---|---|---|
| Single pixel, counting | 0.822 | 0.864 | 0.856 |
| Line camera, focused light | 0.715 | 0.855 | 0.853 |
| Line camera, flood light | 0.509 | 0.583 | 0.749 |

```python
import json, collections
acc = collections.defaultdict(list)
for r in json.load(open("results/v2/matched_subspace_rerun.json"))["results"]:
    if r["features"] == 16: acc[(r["sensor"], r["phi"])].append(r["auroc"])
for k in sorted(acc): print(k, round(sum(acc[k]) / len(acc[k]), 3))
```

If it fails, stop: something differs in the environment or the code, and nothing downstream can be trusted.

**G0b. One network, and the time.**

```bash
python scripts/v2/train.py --config configs/v2/G0.yaml --run G0__aitex__01__spi__s0 --device cuda
```

Read `results/v2/runs/G0/G0__aitex__01__spi__s0/meta.json`: `seconds.per_step`, `seconds.setup`, `seconds.score`,
`peak_cuda_mb`. Then:

```bash
python scripts/v2/run_grid.py --all --seconds-per-step <seconds.per_step>
```

That prints the known training hours (G1 alone is 156,000 steps). Steps at width 32 and 48 cost more than at width 16, so
treat it as a floor. Tell the owner the estimate and the training curve (`python scripts/v2/make_figures.py`), then wait
for a yes.

**G1. Does learning help?** 24 networks on held-out groups 01 and 03, one seed.

```bash
python scripts/v2/run_grid.py --config configs/v2/G1.yaml --go --device cuda
python scripts/v2/make_tables.py        # writes results/v2/tables/g1_tuning.md
```

Pass: for the chosen setting, the network AUROC beats the `chi2` statistic at every light level (1e3, 1e4, 1e5), averaged
over the two groups. The table has a column for exactly this.

If it fails at some level, try these in order, one change at a time, and log each in a new file `docs/v2/TRAINING_LOG.md`
(write the question and the pass condition first, then the result, failures included):
1. the residual head (the network learns a correction added to `4 log chi2`, already implemented). Copy `configs/v2/G1.yaml`
   to `configs/v2/G1b.yaml`, change `name: G1` to `name: G1b` and `residual: false` to `residual: true`, then run it with
   `--config configs/v2/G1b.yaml --go`. Use a new name, never edit G1 in place: a run whose id already has a result counts
   as finished and is skipped. `run_grid.py --all` then lists the extra runs, so say the new total;
2. more drawn defect types (not built: choosing the types changes the science, so ask the owner first);
3. one network per light level (copy G1 again as `G1c.yaml` with `name: G1c` and a single value in `phis`, once per level).

If it still fails at a level, the statistic is the detector there, and the paper says so. Choose the setting on the tuning
groups only. Never choose on a test group.

**F. Freeze the settings.** Copy `configs/v2/frozen.example.yaml` to `configs/v2/frozen.yaml` and write the chosen `width`,
`steps` and `lr`. Leave `patterns:` as in the template for now (it is only read by G6). Commit it. G2 to G6 refuse to start
without this file, and refuse a dirty git tree (results and run folders are ignored by that check).

**G2. Main AITEX runs, 80 networks.**

```bash
python scripts/v2/run_grid.py --config configs/v2/G2.yaml --go --device cuda
```

Then fill `patterns:` in `frozen.yaml` with the counts G2 chose per light level (they are in each run's `meta.json`, key
`counts`, and were chosen on training fabrics only), commit, and tag. G3 to G6 refuse to start without the tag:

```bash
git add configs/v2/frozen.yaml && git commit -m "freeze settings" && git tag v2-frozen && git push origin v2-frozen
```

From this tag on, nothing about the method changes. A bug fix needs a dated note that says what was already known.

**R. Robustness (trains nothing).** One call per single-pixel G2 run:

```bash
for id in $(python scripts/v2/run_grid.py --config configs/v2/G2.yaml | grep -o "G2__[^ ]*__spi__[^ ]*"); do
  python scripts/v2/robustness.py --config configs/v2/G2.yaml --run "$id" --device cuda
done
```

The levels are in `configs/v2/robustness.yaml`; they are ours, not measurements of a machine, and the paper must say so.

**G3, G4, G5.** Same pattern, one config each, in this order:

```bash
python scripts/v2/run_grid.py --config configs/v2/G3.yaml --go --device cuda    # 72 ablations
python scripts/v2/run_grid.py --config configs/v2/G4.yaml --go --device cuda    # 40 learned baselines
python scripts/v2/run_grid.py --config configs/v2/G5.yaml --go --device cuda    # 24 real detectors
python scripts/v2/make_tables.py && python scripts/v2/make_figures.py
```

PatchCore (scored beside G2 and G6) downloads ImageNet weights on first use, so the lab machine needs network access then.

**G6. Confirmation, once.** Only after the owner says so, because RAW-FABRID and Lusitano are scored one time.
1. Set the RAW-FABRID hold in `configs/v2/G6.yaml` from `TBD` to fabric codes or `images:0.3`. This is a choice about the
   science: put the two options to the owner, with a recommendation, and commit the choice before running.
2. Run:

```bash
python scripts/v2/run_grid.py --config configs/v2/G6.yaml --go --device cuda --confirm-once
python scripts/v2/make_tables.py && python scripts/v2/make_figures.py
```

The primary comparison is fixed already: RAW-FABRID, `phi` = 1,000, photon-counting single pixel against the camera with
focused light. A bug found afterwards may be fixed, but the first result stays in the repository and a note says what changed.

## D. After training

1. `make_tables.py` and `make_figures.py` produce everything under `results/v2/tables` and `results/v2/figures`. Fill every
   `TODO(result: ...)` in [PAPER_DRAFT.md](PAPER_DRAFT.md) from those files, and nothing else.
2. Read the outcome table at the end of [TRAINING_PLAN.md](TRAINING_PLAN.md) (single pixel better / no clear difference /
   camera better) and shape the claim to the result. A negative result is reported as it is.
3. State in the paper: the matched sampling and the `chi2` input were added after seeing fabric 02's development scores;
   the pattern count was chosen on AITEX; the robustness levels are ours.
4. The bench measurement (one detector, moving fabric, a fixed mask or a DMD, measured variance against the model) is the
   largest open gap and cannot be done by code. Without it the paper says "simulated" in the abstract.
5. Search the literature again before submission and write "to our knowledge". Open every paper marked "not read in full"
   before describing it, and check every DOI.
6. Target journal: IEEE Transactions on Instrumentation and Measurement. Alternatives: IEEE Transactions on Computational
   Imaging, Optics and Lasers in Engineering.

## Rules that hold throughout

- Never start a training step without the owner's yes for that step. Never pass `--go` to a config out of order.
- Test data never chooses anything: no epoch, seed, setting, threshold, pattern count or fabric.
- Every number in a table or the paper comes from a result file. Missing results say "not run".
- Never weaken, skip or delete a test to make it pass. Never overwrite a saved result; reruns go to new files.
- Cameras and baselines get everything the single pixel gets (prior, feature selection, tuning, training tiles).
- No force-push, no history rewriting, no merge into `main` without the owner's yes. Plain hyphens only in published text.
- If a result looks too good, look for a leak before reporting it.
