# Stage 2: GPU training plan

Start only after Stage 1 is pushed and the user says to train.

## Protocol (fixed before the first run)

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

## After every step

1. Run `summarise.py`, `make_tables.py` and `make_figures.py`. Never type a number.
2. Look at training curves and at 20 of the worst mistakes before trusting an average.
3. Commit score files and tables, not weights. Push to `v2-webspi`.
4. Tell the user the result of the gate in plain words, with intervals and with what failed.
