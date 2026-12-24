# Protocol

This file is what is fixed before any network is trained. `scripts/v2/run_grid.py --go` refuses to start unless this
file is committed. It is copied from `docs/v2/TRAINING_PLAN.md` (the sections Protocol, Common settings, Runs, Gates and
What each outcome means) and extended at the end with the choices that were made while the code was written.
Changing anything here after G2 needs a dated note that says what was already known.

The run list in `configs/v2/G0.yaml` to `G6.yaml` reproduces the table of runs below (1, 24, 80, 72, 40, 24 and 60 runs,
301 in all); `python scripts/v2/run_grid.py --all` prints it. Nothing has been trained when this file is written.

## Protocol

- **Question.** At what light level can a single detector decide that fabric is sound, with missed defects limited to 5%?
- **Development data:** AITEX. Its test scores have already shaped the design (tile sampling after seeing fabric 02, pattern count
  after seeing all five fabrics with defects), so AITEX results are reported as development results.
- **Confirmation data:** RAW-FABRID (primary) and Lusitano (secondary). Nobody looks at their test scores before step G6.
- **Primary comparison:** RAW-FABRID, `phi` = 1,000. Single pixel with photon counting, pattern count chosen on AITEX, against the
  line-scan camera with focused light and 250 e- read noise. Measure: difference in tile AUROC, mean of five seeds, 95% interval
  over 2,000 resamples of whole images. The claim holds if the lower end is above zero.
- **Secondary comparisons** (Holm correction): the same at `phi` = 10,000 and 100,000; against the flood-lit camera; against the
  statistic; image-level AUROC on Lusitano.
- **Decision rule:** alpha = beta = 5%. Report released defects, false flags, referrals and light used, on the same source and on
  the unseen source, for the path-wise rule and for per-stage calibration.
- **Never:** choose an epoch, seed, setting or fabric by a test score; drop a failed or bad run without listing it; change this
  section after G2 without a dated note that says what was already known.

## Common settings

| Setting | Value | Why |
|---|---|---|
| Light levels | `phi` = 1e3, 1e4, 1e5, one network for all three | One model for changing light |
| Patterns | Chosen per light level from 8, 16, 32, 64, 128 on training fabrics | Short sets win at low light |
| Stages | Halvings of the pattern count, down to 8 | Early decisions |
| Optimiser | AdamW, weight decay 1e-2, OneCycle, gradient clip 1.0 | Same as the tested core |
| Batch | 256, half defective, matched by fabric | The match stops the network from learning which fabric has most defects |
| Defects | Half real training defects, half drawn | AITEX has 228 defective tiles in total |
| Weights used | Last step, plus none other | No selection on test data |
| Precision | Posterior in float64 to build and float32 to apply; mixed precision for the network only | Avoids unstable Cholesky factors |
| Seeds | 0 to 4 (0 to 2 for ablations) | Seed sets data split, drawing, noise and weights |
| Loss | Binary cross-entropy, `lam = 0` | The image correction is not needed for the decision |

AITEX groups held out in turn: `00+04`, `01`, `02`, `03`. Fabrics 05 and 06 have almost no defects, so they are only trained on.

## Runs, in order

| Step | What runs | Networks |
|---|---|---|
| G0 | Reproduce the statistic, then time one network | 1 |
| G1 | Tuning on AITEX: width 16, 32, 48 x steps 3,000, 10,000 x learning rate 1e-3, 3e-3, on held-out groups 01 and 03, one seed | 24 |
| G2 | Main AITEX runs: single pixel, flood camera, line camera, noise-free x 4 groups x 5 seeds | 80 |
| G3 | Ablations of the single pixel: no `chi2` input, no uncertainty input, no fabric match, variance order, random order, 512 patterns x 4 groups x 3 seeds | 72 |
| G4 | Learned baselines: raw-count network, pattern-token transformer x 4 groups x 5 seeds | 40 |
| G5 | Real detectors: avalanche photodiode, plain photodiode x 4 groups x 3 seeds | 24 |
| G6 | Confirmation: 4 sensors and 2 learned baselines x 5 seeds, on RAW-FABRID and on Lusitano | 60 |
| | **Total** | **301** |

The untrained baselines (statistic, sequential test, PatchCore) are scored beside G2, G5 and G6. Robustness (scroll error, defocus,
light drift, dark counts, dead time) reuses the G2 weights and trains nothing.

If RAW-FABRID can be split by fabric, G6 grows by the number of held-out groups. Say the new total before starting.

## Gates

**G0, reproduction.** `matched_subspace.py` must give these means over the five AITEX fabrics, each within 0.02:

| Statistic, 16 patterns or features | `phi` = 1e3 | 1e4 | 1e5 |
|---|---|---|---|
| Single pixel, counting | 0.822 | 0.864 | 0.856 |
| Line camera, focused light | 0.715 | 0.855 | 0.853 |
| Line camera, flood light | 0.509 | 0.583 | 0.749 |

Then train one network, record its time and peak memory, print `301 x time` as the estimate for the whole plan, and wait for the
user's yes. For scale only: one 700-step network of width 16 took 373 to 441 seconds, with setup and scoring, on one of two CPU cores.

**G1, does learning help?** The network must beat the statistic at every light level, averaged over the two tuning groups. The old
512-pattern network did not: 0.54 against 0.62 at `phi` = 1e3 and 0.55 against 0.70 at 1e4. If it fails again, try in this order,
one change at a time, and log each: (1) the network predicts a correction added to `log chi2`, starting at zero; (2) more drawn
defect types; (3) one network per light level. If it still fails at a level, the statistic is the detector there, and the paper says so.

**G2, freeze.** Write the chosen settings into `configs/v2/frozen.yaml`, commit, and tag `v2-frozen`. Nothing changes after this tag.

**G6, once.** Score RAW-FABRID and Lusitano one time with the frozen settings. A bug found afterwards may be fixed, but the first
result stays in the repository and the note says what changed.

## What each outcome means for the paper

| Result of the primary comparison | Paper |
|---|---|
| Single pixel better, interval above zero | Main claim as planned, limited to photon counting at low light |
| No clear difference | Operating map and decision rule lead. The claim becomes "matches a focused line camera with one detector" |
| Camera better | Report it. The map then shows where single-pixel sensing does not pay, and the decision rule is the main contribution |

## Choices made while building the code

These were not fixed by the plan above. Each is written into a config file, and each can be changed before G2 with a note.

| Choice | Value | Where |
|---|---|---|
| Hold-out group for the timing run G0 | AITEX group 01, seed 0, width 16, 700 steps, batch 256 | `configs/v2/G0.yaml` |
| Estimate of the whole plan | optimiser steps are listed per config, and `run_grid.py --seconds-per-step` scales them; the plan's "301 x time of one network" understates it, because G1 alone trains 156,000 steps | `scripts/v2/run_grid.py` |
| Settings that wait for tuning | width, steps and learning rate of G2 to G6 read `configs/v2/frozen.yaml`, written after G1 (a template is `frozen.example.yaml`); G3 to G6 also need the git tag `v2-frozen` | `webspi/grid.py` |
| Light levels of G5 | the same three as the other runs (1e3, 1e4, 1e5), although `detector_check.py` also looked at 1e6 | `configs/v2/G5.yaml` |
| Pixel size of the web | 0.5 mm and 1 m/s for every dataset, so a tile passes in 32 ms. For RAW-FABRID this is what the dataset gives at half resolution; for AITEX and Lusitano it is assumed | configs |
| Camera input | each camera reads its image through its own task-ordered features, as many as the single pixel has patterns, chosen the same way on training fabrics (`FeatureCameraFront`). The whole-image camera of the older runs is kept as `CameraFront` | `webspi/engine.py` |
| Calibration images | 40% of the images outside the test group, split by source image; the decision rule is calibrated and evaluated per image. Counted on AITEX with `data.split_by_image`, one held-out group at a time (00+04, 01, 02, 03): 75, 84, 75 and 78 calibration images, of which 20, 20, 17 and 15 show a defect. The rule cuts them into 3 parts, so 25 to 28 images per part, above the 19 that alpha = 5% needs. At the earlier share of 20% there were 37 to 42 images, about 12 to 14 per part, and the rule would have referred everything. The price is that the network and the prior train on 60% of the outside images instead of 80%. Chosen on 24 Dec 2026 from these counts only, before any training. The tables print the number of units and the number needed | `cal_fraction` in the configs, `webspi/analysis.py` |
| Test tiles | the defect-free test tiles are subsampled once (to `max_normal`), the same tiles for every seed and sensor, so that results can be paired. The subsample is drawn without looking at any score | `webspi/experiment.py` |
| RAW-FABRID hold-out | decided after `check_data.py` shows how the images group into fabrics: fabric codes if the metadata names them, otherwise a fixed 30% of the images, and then every table says "new images" | `configs/v2/G6.yaml` |
| Lusitano caps | 500 of the 6,000 training images (16 tiles each) and 100 + 100 test images with all their tiles, at half resolution; scored per image by the highest tile | `configs/v2/G6.yaml` |
| Lusitano training set | the dataset page offers 6,000 defect-free training images in version 2, not the 32,000 the paper mentions | dataset page |
| PatchCore | wide_resnet50_2 ImageNet weights, layers 2 and 3, tiles enlarged to 112 pixels, a bank of 500 tiles, a coreset of 10%, image clipped to [0, 1] | `webspi/baselines/patchcore.py` |
| Learned baselines | an MLP (about 174k weights at 32 patterns) and a transformer (about 237k), against about 237k for the main network; the transformer's tokens carry the Walsh index of the pattern | `webspi/baselines/learned.py` |
| Robustness levels | scroll 1, 2, 4 rows; defocus 0, 0.5, 1, 2 waves; light drift of -20, -10, 10, 20%; 10, 100, 1000 dark counts; dead time 1, 5, 20 ns. These are ours, not measurements of a machine | `configs/v2/robustness.yaml` |
| Noise stream | the photon rates of the single pixel are computed in float64 and then rounded to float32, so the same seed gives the same Poisson draws on any CPU or thread count (a float32 product differs in its last bits between machines, and that moves the whole stream). The saved scores in `results/v2` are not affected; re-running an older script gives statistically equivalent, not bit-identical, noise | `webspi/optics.py` |
| Photon counter | the limit of 650 million counts per second comes from a paper the research report marks "not read in full"; the code only warns | `webspi/detectors.py` |
| Fallbacks of G1 | the residual head (fix 1) and one network per light level (fix 3, by running G1 with a single light level) are available; more drawn defect types (fix 2) is not built, because which types to add is a decision about the science | `webspi/net.py` |
