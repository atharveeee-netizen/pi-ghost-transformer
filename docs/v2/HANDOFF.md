# Handoff: single-pixel fabric inspection (state on 24 December 2026)

This file carries the goal, findings, numbers, decisions, mistakes and open risks of the research phase, so that a later
reader or session starts with the same knowledge. It was written from the research hand-over after that hand-over turned
out to be missing from the code package. If this file and the code disagree, the code and the result files win; say so.

Where each number lives: every AUROC below comes from a file in [results/v2](../../results/v2), named in the text. A few
numbers in the hand-over (paired intervals, the decision-rule table, the texture-error crossovers) could not be recomputed
from the saved files; they are marked "from the hand-over".

## 1. Goal

- Turn this repository into the architecture and codebase of a Q1 journal paper, with the research done first.
- Prepare the entire codebase first and train afterwards on a GPU, as a separate step.
- The research is done. The codebase has a tested core. No network has been trained on the final design.

## 2. Where things stand

- The old model is called IC-PINOT (also PI-GhostFormer). It reconstructs 64 x 64 images from ghost-imaging measurements
  with a transformer.
- The new package is `webspi`: `optics`, `bayes`, `net`, `engine`, `decide`, `data`, `metrics`, and since the build phase
  also `patterns`, `detectors`, `experiment`, `grid`, `baselines`, `robustness`, `tables`, `analysis`.
- AITEX is in the repository under `data/aitex`. RAW-FABRID and Lusitano are not and must be downloaded.
- Run times on two CPU cores, for scale: `matched_subspace.py` 304 s, `pattern_budget.py` 164 s, `detector_check.py` 731 s
  (shared with another job), `summarise.py` 38 s, `phase_map.py` 21 s, one 700-step network 373 to 441 s with setup and scoring.

## 3. Why the old version cannot be published

| Problem | Evidence |
|---|---|
| The encoder does not know which pattern gave which measurement | No position or pattern embedding in `Encoder1D`. Relabelling all patterns changes its output by 0.4%, and the linear backprojection by 132% |
| The photon budget is wrong | About 4.9 million photoelectrons per frame on AITEX, against the 5,120 stated: 960 times too many |
| A flat grey image beats it on PSNR | DAGM: 21.3 dB flat against 18.5 dB. Carpet: 17.4 against 17.0 |
| The "learned" patterns cannot be traced | The master script draws a new matrix per seed, leaves it out of the optimiser and does not save it. An older `training/train.py` can train patterns, so do not write that they were "never" trained |
| The uncertainty head is constant | 0.000966070 on every input. Correlation with error is -0.004 |
| The accept/refer policy runs backwards | It refers 0% of the 14.2 dB images and 70% of the 24.3 dB images |
| Defects vanish in preprocessing | Squashing 4096 x 256 to 64 x 64 shrinks the median AITEX defect to 0.37 px. A quarter of the image width is table, not fabric |
| README and result files disagree | TILDA: 19.73 dB, SSIM 0.352 against 19.22 dB, SSIM 0.686. The "ReconNet" baseline is marked untrained only in the results file |
| Selection on test data | The best epoch is chosen on the test set. TILDA patches are split at random, so one cloth can be on both sides |
| Two sweeps test nothing | The photon sweep in `benchmarks/sanity_checks.py` sets a value that sampling never reads. The "defocus" sweep in `scripts/run_shift_benchmark.py` uses array index 4, which is astigmatism (defocus is 3). `v2_fixes.patch` corrected both, and the same index in `tests/test_selective_inspection.py` |

One old test, `test_measurement_consistency_under_clean_and_defocused`, fails on a clean clone with or without the patch,
because the trained pattern file is not in the repository. The pattern file and the 51 checkpoints named in the old README
are missing too.

## 4. The new system

**Question.** At what light level can one detector decide that moving fabric is sound, while the chance of releasing a
defect stays below a chosen limit? It is a decision system. It does not try to produce a picture.

**Working title.** How few photons does a fabric defect need? Single-pixel web inspection with a controlled miss rate.

**Pipeline**

1. A 64 x 64 fabric tile meets M binary Hadamard patterns, scrolled with the fabric. Both mirror directions are detected.
   `y = (arm+ - arm-) / dose`.
2. Patterns are ordered by defect variance divided by (fabric variance + noise), from training fabrics only.
3. A closed-form Gaussian posterior after k patterns gives a mean image, a real uncertainty and `chi2`, the distance from
   normal fabric. This needs no training, and `chi2` is the detector that any network must beat.
4. `StageNet`, one small FiLM-conditioned CNN for all stages and light levels, turns these into a defect score. `4 log chi2`
   also enters its last layer.
5. A path-wise conformal rule decides RELEASE, CONTINUE, FLAG or REFER, with the missed-defect limit holding over all
   stages together.

**Light unit.** `phi` = photoelectrons that one pixel of reflectance 1 would give if lit and detected for the whole time its
tile takes to pass. It is the only light unit. Equal `phi` means equal irradiance and time for every sensor.

**Contributions to claim:** an operating map at equal light with the same prior for both sensors; a staged detector; a
path-wise decision rule; a bench measurement (still to be made).

**Never claim:** that single-pixel sensing beats cameras in general; that the network reconstructs unseen fabric; that the
guarantee carries over to a new fabric; that the guarantee is a new theorem (it is standard split conformal reasoning on a
path statistic).

**Decisions already taken, with reasons**

| Decision | Reason |
|---|---|
| Few patterns (8 to 128, default 32), not 512 | The light is shared by all patterns, so a short set gives each one more light. The most important design finding |
| Main claim at `phi` = 1,000 with a photon-counting detector | The only regime where the single pixel clearly leads (section 5) |
| Real Hadamard patterns, not learned ones | Binary, feasible on hardware, and the task order already beats variance and random order |
| Same Gaussian prior for cameras and single pixel | Otherwise the prior, not the sensor, would decide the comparison |
| Batches matched by fabric | Without it the network learns which fabric has most defects |
| Splits by fabric, intervals over whole images | Tiles of one image are not independent |
| AITEX = development data, RAW-FABRID = confirmation | AITEX scores have already shaped the design |
| Target journal: IEEE Trans. Instrumentation and Measurement | The decision rule and the photon ledger are measurement contributions. Alternatives: IEEE Trans. Computational Imaging, Optics and Lasers in Engineering. All three are Q1 in SCImago for 2025 |

## 5. Evidence so far

All results are simulated light on AITEX with one training seed. After tiling, AITEX has 11,634 tiles, 228 defective, from
60 defect images. Defective tiles / images per fabric: 00 7/4, 01 52/9, 02 32/18, 03 127/23, 04 9/5, 05 0/0, 06 1/1. The
camera read noise is 250 electrons.

**A. Statistic only (`chi2`, no training).** AUROC, mean of the five fabrics with defects, each held out in turn, three
noise seeds, by number of patterns or camera features. The full table (8 to 512 features, three sensors, three light levels)
is in [results/v2/matched_subspace.json](../../results/v2/matched_subspace.json). The columns used most:

| Sensor | `phi` | 16 | 32 |
|---|---|---|---|
| Single pixel, counting | 1e+03 | 0.822 | 0.815 |
| Single pixel, counting | 1e+04 | 0.864 | 0.870 |
| Single pixel, counting | 1e+05 | 0.856 | 0.869 |
| Camera, focused light | 1e+03 | 0.715 | 0.701 |
| Camera, focused light | 1e+04 | 0.855 | 0.865 |
| Camera, focused light | 1e+05 | 0.853 | 0.868 |
| Camera, flood light | 1e+03 | 0.509 | 0.497 |
| Camera, flood light | 1e+04 | 0.583 | 0.596 |
| Camera, flood light | 1e+05 | 0.749 | 0.765 |

Single pixel minus camera, paired, 95% interval from 1,000 resamples of whole images (from the hand-over; the saved file
has per-fabric scores only, so these intervals cannot be recomputed from it):

| `phi` | Patterns | Against focused light | Focused light, fabric by fabric (00, 01, 02, 03, 04) | Against flood light |
|---|---|---|---|---|
| 1e+03 | 16 | +0.106 [+0.053, +0.151] | +0.19, +0.02, +0.07, +0.09, +0.15 | +0.313 [+0.182, +0.365] |
| 1e+04 | 16 | +0.009 [-0.001, +0.026] | -0.01, +0.01, -0.00, +0.01, +0.05 | +0.281 [+0.186, +0.384] |
| 1e+05 | 16 | +0.002 [-0.001, +0.006] | +0.00, -0.00, -0.00, +0.01, +0.00 | +0.106 [+0.036, +0.175] |
| 1e+03 | 32 | +0.114 [+0.062, +0.155] | +0.15, +0.03, +0.07, +0.09, +0.22 | +0.318 [+0.192, +0.363] |
| 1e+04 | 32 | +0.005 [-0.010, +0.022] | -0.01, -0.00, -0.01, -0.01, +0.05 | +0.274 [+0.183, +0.368] |
| 1e+05 | 32 | +0.001 [-0.013, +0.006] | +0.02, -0.01, -0.00, +0.01, -0.02 | +0.105 [+0.049, +0.170] |

- At `phi` = 1e3 the short single-pixel sets lead both cameras, on every fabric. From 1e4 upward the focused camera ties.
- These intervals do not cover the choice of the pattern count, which was made on the same fabrics. Choosing it on the other
  four fabrics each time gives 0.805 at 1e+03, 0.859 at 1e+04, 0.812 at 1e+05 for the single pixel and 0.685, 0.831, 0.828
  for the focused camera (field `picked` of `matched_subspace.json`).
- Pattern order matters. With 128 patterns: `phi` 1e+03: task 0.707, random 0.572, variance 0.502; 1e+04: task 0.846, random
  0.601, variance 0.548; 1e+05: task 0.868, random 0.683, variance 0.582. File: `pattern_budget.json`.

**B. Real detectors, statistic only.** File: `detector_check.json`. Assumed: 0.1 pA/sqrt(Hz) amplifier noise, avalanche gain
10, excess noise factor 5, fabric at 1 m/s, 0.5 mm pixels, so 32 ms per tile. At 16 patterns, `phi` 1e+03 / 1e+04 / 1e+05:
avalanche photodiode 0.644 / 0.819 / 0.855; plain photodiode 0.501 / 0.620 / 0.831; ideal counting 0.822 / 0.864 / 0.856.

- Photoelectrons per second on one detector: 1e+03: 5.4e+07, 1e+04: 5.4e+08, 1e+05: 5.4e+09. Counting single photons is
  realistic at 1e3, at the limit at 1e4, and impossible at 1e5.
- So the low-light lead needs photon counting. With an ordinary photodiode it is gone.

**C. Networks on the OLD 512-pattern design.** A starting point, not the paper's result. Files: `lofo_*.npz`, `summary.json`.

| AUROC [95% interval] | 1e3 | 1e4 | 1e5 |
|---|---|---|---|
| Single pixel, 512 patterns, network | 0.542 [0.457, 0.583] | 0.555 [0.423, 0.626] | 0.897 [0.800, 0.937] |
| Single pixel, 512 patterns, statistic | 0.624 [0.487, 0.679] | 0.700 [0.565, 0.750] | 0.782 [0.654, 0.842] |
| Camera, flood light, network | 0.519 [0.445, 0.570] | 0.458 [0.373, 0.520] | 0.810 [0.713, 0.853] |
| Camera, flood light, statistic | 0.504 [0.448, 0.567] | 0.502 [0.423, 0.563] | 0.783 [0.668, 0.832] |
| Camera, focused light, network | 0.664 [0.565, 0.723] | 0.901 [0.793, 0.953] | 0.920 [0.829, 0.970] |
| Camera, focused light, statistic | 0.726 [0.598, 0.786] | 0.813 [0.683, 0.851] | 0.772 [0.681, 0.817] |

Noise-free images: network 0.942 [0.860, 0.982], statistic 0.773 [0.681, 0.818].

- At low light the 512-pattern network scored BELOW the statistic it was given. Whether a network helps on the short design
  is unknown. Training step G1 tests it.
- The scroll-error scores saved in these files come from a network near chance at `phi` = 1e4. Do not use them as
  evidence of robustness.

**D. Decision rule on the same 512-pattern scores (from the hand-over)**

| `phi` | Rule, 5% limits | Drawn defects released | Sound tiles flagged | Sound tiles released | Sound tiles referred | Light used | New fabric: real defects released | New fabric: sound tiles flagged |
|---|---|---|---|---|---|---|---|---|
| 1e+03 | path-wise | 4.8% | 5.0% | 4% | 91% | 94% | 2 of 59 | 3.4% |
| 1e+03 | each stage alone | 11.5% | 11.8% | 11% | 77% | 82% | 3 of 59 | 8.1% |
| 1e+04 | path-wise | 4.3% | 4.9% | 4% | 91% | 93% | 3 of 59 | 5.5% |
| 1e+04 | each stage alone | 10.9% | 9.9% | 21% | 69% | 73% | 6 of 59 | 9.5% |
| 1e+05 | path-wise | 4.8% | 4.9% | 40% | 55% | 64% | 3 of 59 | 8.2% |
| 1e+05 | each stage alone | 9.4% | 8.5% | 72% | 19% | 30% | 10 of 59 | 11.5% |

The path-wise rule keeps its 5% limit where calibrating each stage alone does not. The price is many referrals.

**E. Texture error with 512 patterns, photon counting (from the hand-over; file `phase_map.json`).** The single pixel gives
the better image below about `phi` = 9,600 against a 30-electron flood-lit camera, 185,000 against a 250-electron one and
885,000 against a 1,000-electron one. Against focused light: about 210 (250 electrons) and 2,900 (1,000 electrons). The
hand-over said there is no useful region against a 2-electron visible camera; the saved file shows a crossover of about 61
photoelectrons for `cam2_flood`. Check which is meant before quoting either.

## 6. Mistakes made and corrected, so that nobody repeats them

- **Shortcut learning.** The first network scored AUROC 0.18 to 0.22 on held-out fabric 02, probably because most real
  defects come from fabric 03. Fixed by matching each defective tile with a normal tile of the same fabric, and by feeding
  `chi2` to the network. This was done AFTER seeing fabric 02's test scores. The paper must say so.
- **512 patterns.** The first design used as many patterns as time allowed. At low light that was the wrong choice.
- **Unfair comparison.** Fewer features are easier to test, for any sensor. `matched_subspace.py` gives the cameras the same
  number of features. Keep it that way.
- **Ideal detector.** The first maps assumed perfect photon counting at any rate. `detector_check.py` shows where that breaks.
- **Reconstruction.** The closed-form image beat a flat image on only one of four held-out groups (texture error 0.95 and 0.74
  for fabric 03 at 1e4 and 1e5, where a flat image scores 1.0). Do not sell reconstruction.
- **Lusitano.** Its paper gives two different test-set sizes. Count the files.

## 7. Gaps found in the tested core, and their state

1. Camera statistic: the camera now gets its own task-ordered features (`FeatureCameraFront`). Closed in the build phase.
2. Pattern order: now per light level. Closed.
3. Calibration unit: the rule is now calibrated and reported per source image as well as per tile. Closed in code; the number
   of calibration images per held-out group is small, so the share was raised from 20% to 40% (75 to 84 images), see
   [PROTOCOL.md](PROTOCOL.md).
4. Hardware and scale: GPU support, resume, config files and a multi-seed bootstrap now exist.
5. Built since: automatic pattern count, detector presets, RAW-FABRID and Lusitano loaders, five baselines (chi2 statistic,
   sequential test, PatchCore, raw-count network, pattern-token transformer), robustness operators, table and figure scripts,
   CI, README.

## 8. Literature

About 20 searches on 23 December 2026 found no paper that joins photon-level single-pixel sensing, a defect decision and a
controlled miss rate. Each ingredient exists alone. Write "to our knowledge", and search again before submission.

The reading status of every cited paper, with DOIs and arXiv numbers, is in the "What the literature covers" section of
[RESEARCH_REPORT.md](RESEARCH_REPORT.md). Papers marked "not read in full" were seen only as an abstract or record: open them
before describing their content. Hardware figures: 250 electrons read noise is quoted for a SWIR line-scan camera in Laser
Focus World; 650 million counts per second is reported for a gated InGaAs detector by Sanzaro 2015 (not read in full). A
figure of about 1,000 electrons came from datasheets whose links were lost, so find a source again before citing it.

Seven references in the old `PAPER_DRAFT.md` and `LITERATURE_REVIEW.md` were wrong. They were corrected or removed in the
build phase, each checked against its DOI record (see the note in `docs/research/PAPER_DRAFT.md`).

## 9. Open risks a reviewer will raise

- **No real measurements.** Everything is simulated. A bench test with one detector and moving fabric is the largest gap,
  and code cannot fill it.
- **Detector.** The claim needs single-photon counting at about 54 million counts per second.
- **Width.** One channel covers a 32 mm strip under the stated assumptions. A 1.5 m roll needs 47.
- **TDI cameras.** In this model, a 64-stage TDI camera under flood light collects as much per pixel as the focused-light
  camera. The focused-light case therefore has to stay in every comparison.
- **Scrolling.** With 16 patterns the fabric moves 4 pixels during each pattern, so the pattern must follow it accurately.
- **Ground truth.** AITEX images are 8-bit camera pictures treated as true reflectance.
- **Few defects.** AITEX has 60 usable defect images, so its intervals are wide.
- **Unknown fabric names.** RAW-FABRID may not name the fabric, and Lusitano does not seem to. Then the test is "new
  images", not "new fabric", and the paper must say so.

## Rules for any further work

- Training starts only on the owner's instruction. Before that, optimiser steps happen only inside unit tests, on random
  tiles, at most five.
- No number goes into a README, table or paper unless it comes from a result file that is named. Missing results say "not run".
- Test data never chooses anything: no epoch, seed, setting, threshold, pattern count or fabric.
- A test is never weakened, skipped or deleted to make it pass.
- The comparison stays fair: whatever the single pixel gets (prior, feature selection, tuning, training tiles), the cameras
  and baselines get too.
- The physics and maths in `optics.py`, `bayes.py` and `decide.py` change only for a gap listed above or an error proved by a test.
- Claims stay within section 5, and say "simulated" where it applies.
- Old code, results and history are kept and labelled superseded. Nothing is deleted.
- Datasets, weights, secrets and files above 5 MB are not committed.
- A decision that would change the science (a split, a metric, a noise model, the protocol) is put to the owner first, with two
  options and a recommendation.
- A result that looks too good is checked for a leak before it is reported.
