# Single-pixel fabric inspection: research review and Q1 paper plan

24 December 2026. Copy of the research document, for use inside the repository.

The current IC-PINOT results cannot support a Q1 paper, because the network never learns which pattern produced which measurement and the photon budget is about 960 times larger than stated. A strong paper is still available from the same idea: decide whether fabric is defective from as few photons as possible, in short-wave infrared, with a controlled rate of missed defects. In simulation at the lowest light tested, a photon-counting detector with 16 patterns reaches AUROC 0.82, against 0.72 for a line-scan camera with focused light.

## What blocks the current version

Each row is a point a reviewer could check from the repository alone. The first three are enough for rejection.

| Problem | Evidence | Fix |
| --- | --- | --- |
| The encoder is blind to pattern identity | No position or pattern embedding in `Encoder1D`. Relabelling all patterns by 200 places changes the decoder output by 0.4%, and the linear backprojection by 132%. `physical_stress_matrix.json` gives 19.1343 dB at 1 photon and at 1,000 photons. | Use the operator itself: a closed-form posterior built from the shown patterns |
| The equal-photon comparison is not equal | The forward model detects about 4.9 million photoelectrons per frame on AITEX, 960 times the stated 5,120. The overnight audit found 1,260 times on TILDA, but the draft still says 5,120. | One photon ledger shared by every sensor, checked by a test |
| A flat grey image wins on PSNR | DAGM 21.3 dB flat against 18.5 dB. Carpet 17.4 against 17.0. | Report texture error, where a flat image scores exactly 1.0 |
| The “learned” patterns cannot be traced | The master training script draws a new matrix for each seed, leaves it out of the optimiser and does not save it. The co-design analysis reports a freshly initialised matrix as “Learned Co-Designed”. At initialisation the signal between patterns is 7.6 counts against 98 counts of shot noise. | Binary Hadamard patterns on both mirror arms, ordered for the task |
| The uncertainty head is constant | Aleatoric output is 0.000966070 on TILDA and on out-of-domain tile images. Correlation with error is -0.004. | Posterior variance, which shrinks with photons and patterns |
| The accept/refer policy runs backwards | It refers 0% of the 14.2 dB images and 70% of the 24.3 dB images. At matched coverage it stays within 0.05 dB of random rejection. | A path-wise conformal rule on the defect score |
| Two sweeps do not test what they claim | The photon sweep in `sanity_checks.py` sets a value that sampling never reads, so its output is identical at 100 photons and 1. The “defocus” sweep in `run_shift_benchmark.py` sets index 4, which is astigmatism. | Regression tests for both |
| Resizing destroys the AITEX defects | Squashing 4096 × 256 to 64 × 64 shrinks the median defect to 0.37 of a pixel. A quarter of the image width is table, not fabric. | Native-detail tiles, fabric only |
| Results and README disagree | TILDA is 19.73 dB, SSIM 0.352 in the README and 19.22 dB, SSIM 0.686 in the results file. The “Deep SPI (ReconNet)” baseline is marked untrained in the results file only. | Tables generated from result files |

Three further points need fixing before any new run. The best epoch is chosen on the test set. TILDA patches are split at random, so one cloth can appear in both train and test. The in-context module was never trained, and going from 0 to 5 reference pairs changes PSNR by at most 0.03 dB.

## When single-pixel sensing beats a line-scan camera

A single-pixel sensor wins when light is scarce and a few well-chosen patterns share it.

![AUROC by number of patterns at three light levels](figures/auroc_by_pattern_count.png)

Mean of five held-out fabrics, simulated light on AITEX. Data: `results/v2/matched_subspace.json`.

φ is the number of photoelectrons one white pixel would give in the time its tile takes to pass. The cameras get the same fabric prior and the same number of features, with a read noise of 250 e⁻, as [quoted for a SWIR line-scan camera](https://laserfocusworld.com/detectors-imaging/article/14200432/swir-line-scan-array-cameras-feature-embedded-nonuniformity-correction).

From φ = 10,000 upward, a line light focused on the exposed row gives the camera the same score. The main claim therefore has to be about the lowest light.

That claim also needs a detector that counts single photons. With 16 patterns and an ordinary detector, amplifier noise removes the lead:

| Light level φ | Photoelectrons per second | Can they be counted? | AUROC, avalanche photodiode | AUROC, plain photodiode |
| --- | --- | --- | --- | --- |
| 1,000 | 54 million | Yes: a gated InGaAs detector is reported at [650 million per second](https://re.public.polimi.it/bitstream/11311/971985/1/2015%20-%20Sanzaro%20-%20InGaAs-InP%20single-photon%20detector%20with%20low%20noise%2c%20low%20timing%20jitter%20and%20high%20count%20rate.pdf) (not read in full) | 0.64 | 0.50 |
| 10,000 | 540 million | At the limit | 0.82 | 0.62 |
| 100,000 | 5.4 billion | No | 0.85 | 0.83 |

These figures assume 0.1 pA/√Hz amplifier noise, an avalanche gain of 10 with excess noise factor 5, fabric at 1 m/s and 0.5 mm pixels. Replace them with the datasheet values of the detector you will use.

Three consequences for the paper:

- **No fast mirror device is needed.** Sixteen patterns in 32 ms is 500 patterns per second, not 22,200. Each pattern must scroll with the fabric, which moves 4 pixels while it is shown.
- **One detector covers a strip 32 mm wide.** A 1.5 m roll needs 47 channels, and a reviewer will ask about it.
- **The pattern count still needs a clean test.** It was found by looking at these same fabrics. Choosing it on the other fabrics each time gives 0.80 at φ = 1,000.

## What the literature covers, and what is open

Every ingredient already exists on its own. In about 20 searches on 23 December 2026, no paper turned up that joins photon-level single-pixel sensing, a defect decision and a controlled rate of missed defects.

| Closest work | What it establishes | What it leaves open |
| --- | --- | --- |
| [Scotté 2023](https://doi.org/10.1088/2515-7647/acc70b) | With photon noise alone, multiplexing beats point scanning only on pixels brighter than about 1 to 2 times the mean | Read noise, a fabric prior, a line-scan camera |
| [Yoshiki 2026](https://doi.org/10.1364/oe.590317) (not read in full) | One fixed metal mask images objects that move past it; the mask also works in SWIR | Any decision about defects |
| [Kataoka 2025](https://doi.org/10.1364/ao.557787) (not read in full) | Deep ghost imaging locates micro-defects over large areas | A photon budget and error control |
| [DynGhost 2026](https://arxiv.org/abs/2605.10185) | A ghost-imaging transformer whose tokens join each pattern to its measurement, under Poisson noise | Detection; the main test is Moving MNIST |
| [Ma 2026](https://arxiv.org/abs/2603.23974) | 73% accuracy on FashionMNIST from 4.9 detected photons, on a real bench | Stopping early, guarantees, inspection |
| [Moodley 2021](https://doi.org/10.1038/s41598-021-88197-5) | Ghost imaging stopped at 75% classifier confidence takes about a fifth of the time | The threshold carries no error guarantee |
| [Wen 2024](https://arxiv.org/abs/2405.18527) | MRI acquisition stops once a conformal interval is narrow enough | Each round is calibrated alone; [Wen 2025](https://arxiv.org/abs/2511.13533) (not read in full) adds a guarantee across rounds, again for MRI |
| [CoRAS 2026](https://arxiv.org/abs/2607.26887) | A conformal stopping time for reconstruction error | Photon noise and detection tasks |
| [COINS 2026](https://arxiv.org/abs/2609.07112) (not read in full) | Prediction sets valid at every stage at once | Any imaging system |
| [Kinalioglu 2026](https://doi.org/10.28979/jarnas.1957308) (not read in full) | Pass, review or reject for camera-based inspection, with a 4.2% missed-defect rate | Finite-sample guarantees, photon limits |

Single-pixel sensing is not photon-efficient by itself. Hadamard multiplexing reduces additive detector noise but gives no average gain against photon noise ([Streeter 2009](https://doi.org/10.1364/ao.48.002078), not read in full). That is why the sensor regime decides whether the paper has a case.

The evidential head is a weak foundation. [Meinert 2023](https://doi.org/10.1609/aaai.v37i8.26096) (not read in full) calls deep evidential regression a heuristic rather than an exact uncertainty, and the constant output in this repository agrees.

Accept, re-measure or refer is not new as an idea: Wen, CoRAS and Kinalioglu each cover part of it. Another transformer for ghost imaging would also enter a crowded field, starting with [Ghost Translation 2022](https://doi.org/10.1364/oe.478695) (not read in full). The open ground is the combination, tested at stated photon levels on fabrics the system has not seen.

## The paper

Working title: **How few photons does a fabric defect need? Single-pixel web inspection with a controlled miss rate.**

The paper asks one question. At what light level can a single detector decide that a moving piece of fabric is sound, while the chance of releasing a defect stays below a chosen limit?

It makes four contributions:

1. **An operating map.** It shows where single-pixel sensing beats a line-scan camera at equal light, with the same fabric prior given to both sensors.
2. **A staged detector.** One model gives a valid score after any number of patterns, because the physics is solved in closed form and only the residual is learned.
3. **A path-wise decision rule.** It bounds the chance that a defect is ever released, at whatever stage inspection stops.
4. **A bench measurement.** Real photon counts from a moving fabric confirm the noise model and the detection rates.

Claims to leave out:

- That single-pixel sensing beats cameras in general. In visible light with a 2 e⁻ sensor it does not.
- That the network reconstructs unseen fabric. With 512 patterns, the reconstruction beat a flat image on only one of four held-out fabric groups.
- That the guarantee carries over to a new fabric. It holds only when calibration and test defects come from the same source, so the loss under a fabric change has to be measured.
- That the decision guarantee is a new theorem. It is standard conformal reasoning applied to a new system.

## Architecture

![Architecture](figures/architecture.png)

The physics does the work that the old encoder could not. Because the posterior is computed from the patterns actually shown, the model accepts any number of them and any order.

The light of one tile is shared by 8 to 128 patterns. The number is chosen for each light level on training fabrics only, and 32 is the default until then.

| IC-PINOT part | Replacement | Reason |
| --- | --- | --- |
| Conv1D and transformer over bucket values | Closed-form Gaussian posterior after each stage | Pattern identity enters through the operator |
| Evidential head | Posterior standard deviation | Predicted error matches actual error in the unit tests |
| In-context prompt encoder | Fabric covariance from a few defect-free tiles of the new roll | No training needed, and it can be measured |
| 70/30 fusion with the backprojection | Learned correction added only where the patterns carry no information | Measured content cannot be overwritten |
| Accept, re-measure, refer by quantiles | Path-wise conformal rule on the defect score | The limit is on missed defects, not on image quality |

## First results on AITEX

These networks used 512 patterns, before the short set was found, so they are a starting point and not the paper’s result. At the two lower light levels the network scored below the statistic it was given, which is the first thing training has to fix.

| Detector, AUROC \[95% interval\] | φ = 1,000 | φ = 10,000 | φ = 100,000 |
| --- | --- | --- | --- |
| Single pixel, statistic only | 0.62 \[0.49, 0.68\] | 0.70 \[0.57, 0.75\] | 0.78 \[0.65, 0.84\] |
| Single pixel, network | 0.54 \[0.46, 0.58\] | 0.55 \[0.42, 0.63\] | 0.90 \[0.80, 0.94\] |
| Flood-lit camera, network | 0.52 \[0.45, 0.57\] | 0.46 \[0.37, 0.52\] | 0.81 \[0.71, 0.85\] |
| Focused line camera, network | 0.66 \[0.57, 0.72\] | 0.90 \[0.79, 0.95\] | 0.92 \[0.83, 0.97\] |

With noise-free images the same network reaches 0.94 \[0.86, 0.98\], the ceiling for this tile size and label set. All runs use one seed and simulated light, with 227 defective tiles from 59 images. The way training tiles are drawn was changed after seeing the scores on fabric 02, so that fabric is not a clean test.

The path-wise rule does what it should. With a 5% limit it released 4.3% to 4.8% of drawn defects, while calibrating each stage alone released 9.4% to 11.5%. The price is referrals: 55% of sound tiles at φ = 100,000 and 91% at the two lower levels.

On fabrics it had not seen, the path-wise rule released 2 or 3 of 59 real defects at each light level. Calibrating each stage alone released 3 to 10.

## Experiments still needed for submission

The largest gap is real measured data. A simulation-only version is likely to be sent back by an instrumentation or optics journal.

- [ ] **Bench data.** Move printed or real fabric past a fixed mask or a DMD, record one detector, and check the measured variance against the model.

  A fixed mask avoids buying a DMD: [Yoshiki 2026](https://doi.org/10.1364/oe.590317) (not read in full) images moving objects through a metal plate with microholes.
- [ ] **Two larger fabric datasets.** AITEX has only 60 usable defect images.

  [Lusitano](https://doi.org/10.3390/app14125298) has 32,000 defect-free training images but only image-level labels. Its paper gives two different test-set sizes, so count the files. [RAW-FABRID](https://data.mendeley.com/datasets/db6g85xsyg/1) has 709 line-scan images at 4 pixels per mm with masks.
- [ ] **Strong baselines at the same light level.** Run PatchCore on the camera images and an image-free network on the raw counts.

  Add a transformer with pattern tokens in the style of DynGhost, [EM-Net](https://doi.org/10.1109/tci.2022.3200841) with a detector on top, and a sequential probability ratio test after [Chen 2017](https://doi.org/10.1109/cvpr.2017.771).
- [ ] **Ablations.** Pattern order, network against the statistic alone, fabric-matched sampling, number of stages, and number of defect-free tiles from the new roll.
- [ ] **Robustness.** Scroll error, defocus with the correct index and a wide enough kernel, light drift of ±20%, and detector dead time.
- [ ] **Five seeds and intervals over whole images.** Fix the miss limit and the primary comparison before running.

Three journals fit, and SCImago lists all of them as Q1 for 2025.

| Journal | Best fit when |
| --- | --- |
| [IEEE Trans. Instrumentation and Measurement](https://www.scimagojr.com/journalsearch.php?q=15361&tip=sid) | The bench works and the paper centres on measurement and decisions |
| [IEEE Trans. Computational Imaging](https://www.scimagojr.com/journalsearch.php?q=21100854164&tip=sid) | The operating map and the staged detector lead, with a small bench check |
| [Optics and Lasers in Engineering](https://www.scimagojr.com/journalsearch.php?q=12348&tip=sid) | The optical setup is the strongest part |

My pick is Instrumentation and Measurement, because the decision rule and the photon ledger are measurement contributions. If your department counts JCR quartiles instead of SCImago, check those separately.

## Order of work: codebase first, GPU training second

Nothing is trained until the codebase is finished, tested and pushed. The code package holds the full versions of both plans, `docs/v2/BUILD_PLAN.md` and `docs/v2/TRAINING_PLAN.md`.

Stage 1 prepares the codebase, with no training:

1. Put the tested core on a new branch and confirm that its 17 tests pass.
2. Add GPU support, detector presets, and the choice of pattern count on training fabrics.
3. Add loaders for RAW-FABRID and Lusitano.
4. Add the baselines behind the same interface as the main model.
5. Add the run grid, with a listing mode, resume, and tables made from result files.
6. Rewrite the README, correct the references, commit the protocol and push.

Stage 2 runs on the GPU, in this order:

| Step | What runs | Networks | Go on only if |
| --- | --- | --- | --- |
| G0 Check | Statistic on AITEX, then one timed network | 1 | Each mean is within 0.02 of the saved result |
| G1 Tune | 12 settings on 2 AITEX fabrics | 24 | The network beats the statistic at every light level |
| G2 Main | 4 sensors, 4 fabric groups, 5 seeds | 80 | All runs finish; settings are then frozen and tagged |
| G3 Ablations | 6 variants, 4 groups, 3 seeds | 72 |  |
| G4 Learned baselines | 2 models, 4 groups, 5 seeds | 40 |  |
| G5 Real detectors | 2 detectors, 4 groups, 3 seeds | 24 |  |
| G6 Confirm | 6 methods, 5 seeds, on RAW-FABRID and Lusitano | 60 | Scored once, with frozen settings |

AITEX is the development set, because its scores have already shaped the design. The paper’s claim rests on RAW-FABRID: single pixel with photon counting against the focused line camera at φ = 1,000.

If the network fails the G1 test at a light level, use the statistic there and say so. The operating map and the decision rule still stand without it.

## References to correct in the draft

Seven references in `PAPER_DRAFT.md` and `LITERATURE_REVIEW.md` do not match their records. A reviewer who follows one of these links will doubt the rest.

| Reference in the draft | What the record shows | Action |
| --- | --- | --- |
| Zheng 2025, “Robust deep compressive sensing”, 10.1016/j.patcog.2025.112555 | The DOI is [Liang 2026](https://doi.org/10.1016/j.patcog.2025.112555), on adversarial robustness of single-pixel imaging | Remove, or cite Liang for what it says |
| Silvestre-Blanes 2019 in *Textile Research Journal* 89(18) | It is in *Autex Research Journal* 19(4), 363-374: [10.2478/aut-2019-0035](https://doi.org/10.2478/aut-2019-0035) | Correct. The DOI in the literature review leads to a paper on Tencel fabric comfort. |
| Carrilho 2025, “LUSITANOv2”, 10.3390/electronics14194403 | Crossref has no record of this DOI | Confirm on the publisher’s page. The original dataset paper is [Carrilho 2024](https://doi.org/10.3390/app14125298). |
| Gnanasambandam 2020, 10.1109/TPAMI.2020.3040336 | Crossref has no record of this DOI | Remove unless you can open the paper |
| Shang 2023, article 103, first author “J.” | First author is Ruibo Shang, article 53: [10.1038/s44172-023-00103-1](https://doi.org/10.1038/s44172-023-00103-1) | Correct |
| Liu 2020, pages 8145-8155; Li 2025, 50(2), 245 | Liu starts at [page 8132](https://doi.org/10.1364/OE.381785). Li is [50(23), 7400](https://doi.org/10.1364/OL.580593). | Correct both |

## Sources

Papers are linked where they are used. Except where marked “(not read in full)”, they were read as automatic summaries or extracted text of the full paper, so check an exact number against the paper before reusing it.

- **Repository:** [pi-ghost-transformer](https://github.com/atharveeee-netizen/pi-ghost-transformer) at commit `e337eab`. Every AUROC here comes from the files in `results/v2` of the code package.
- **Data:** [AITEX](https://doi.org/10.2478/aut-2019-0035), [Lusitano](https://doi.org/10.3390/app14125298), [RAW-FABRID](https://data.mendeley.com/datasets/db6g85xsyg/1) (licence CC BY 4.0).
- **Background for the introduction, none read in full:** [Cossairt 2013](https://doi.org/10.1109/tip.2012.2216538) and [Wuttig 2005](https://doi.org/10.1364/ao.44.002710) on when multiplexing helps, [Kingston 2021](https://doi.org/10.1103/physreva.103.033503) on ghost imaging and dose, [Ashok 2008](https://doi.org/10.1364/ao.47.004457) on task-specific sensing.
