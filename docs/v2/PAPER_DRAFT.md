# Paper outline

Working title: **How few photons does a fabric defect need? Single-pixel web inspection with a controlled miss rate.**

Target: IEEE Transactions on Instrumentation and Measurement. Alternatives: IEEE Transactions on Computational Imaging,
Optics and Lasers in Engineering.

This is an outline, not a draft. A number goes in only when a result file exists, and every such place is marked
`TODO(result: <file>)`. Tables and figures come from `scripts/v2/make_tables.py` and `scripts/v2/make_figures.py`, never
from hand. Say "simulated" wherever it applies, and "to our knowledge" for novelty, after searching again before submission.

Status when this file was written: the code is ready, nothing is trained, and there is no bench measurement.

## Abstract

TODO(result: results/v2/tables/g6_raw_fabrid.md, results/v2/tables/g2_decision_rule.md). One sentence on the question, one on
the method, the primary comparison and its interval, the decision-rule result, the bench result if it exists, and the main
limit.

## 1. Introduction

- Fabric on a loom or inspection frame moves past the sensor. Light is limited. Question: at what light level can one
  detector decide that the fabric is sound while the chance of releasing a defect stays below a chosen limit?
- Contributions, in this order: an operating map at equal light with the same prior for both sensors; a staged detector;
  a path-wise decision rule; a bench measurement (only if it is made).
- What is not claimed: that single-pixel sensing beats cameras in general; that the network reconstructs unseen fabric;
  that the guarantee carries over to a new fabric; that the guarantee is a new theorem.

## 2. Related work

Write each paragraph from the paper itself. The research report marks which papers were read and which were seen only as
an abstract: open the second kind before describing what is in it ([docs/v2/RESEARCH_REPORT.md](RESEARCH_REPORT.md), section
"What the literature covers, and what is open").

- When multiplexing helps and when it does not (Scotte 2023 and the background papers).
- Single-pixel and ghost imaging of moving or defective objects.
- Learned ghost imaging (DynGhost, EM-Net and others), used here as baselines.
- Deciding early, and conformal stopping rules.
- Fabric defect data and methods (AITEX, RAW-FABRID, Lusitano, PatchCore).

## 3. Method

1. Light unit `phi` and the photon ledger for each sensor and detector. Source: `webspi/optics.py`, `webspi/detectors.py`.
2. Patterns: binary Hadamard rows, scrolled with the fabric, both mirror arms, task order per light level, pattern count
   chosen on training fabrics. Source: `webspi/patterns.py`.
3. Closed-form posterior and `chi2`. Source: `webspi/bayes.py`.
4. Cameras with the same prior and the same number of task-ordered features. Source: `webspi/engine.py` (`FeatureCameraFront`).
5. `StageNet`, fabric-matched batches, `4 log chi2` into the last layer. Source: `webspi/net.py`, `webspi/engine.py`.
   State plainly that the matched sampling and the `chi2` input were added after seeing the scores of held-out fabric 02 in
   development, because the first network scored below chance there.
6. Path-wise decision rule, calibrated and reported per source image. Source: `webspi/decide.py`, `webspi/analysis.py`.
   State that it is standard split conformal reasoning on a path statistic.

## 4. Protocol

Copy from [PROTOCOL.md](PROTOCOL.md): datasets and splits by fabric, intervals over whole images, five seeds, settings fixed
before the confirmation data are scored, AITEX as development and RAW-FABRID and Lusitano as confirmation scored once, the
primary comparison (RAW-FABRID, `phi` = 1,000, photon-counting single pixel against the focused-light camera).

## 5. Results

| Item | Table or figure | Source |
|---|---|---|
| Operating map: statistic only, by number of patterns | TODO(result: results/v2/matched_subspace.json) | exists, simulated, AITEX, 3 noise seeds |
| Pattern order | TODO(result: results/v2/pattern_budget.json) | exists |
| Real detectors, statistic only | TODO(result: results/v2/detector_check.json) | exists |
| Where the single pixel gives the better texture error | TODO(result: results/v2/phase_map.json) | exists |
| Tuning: network against the statistic | TODO(result: results/v2/tables/g1_tuning.md) | not run |
| Main comparison on AITEX | TODO(result: results/v2/tables/g2_aitex.md) | not run |
| Confirmation on RAW-FABRID | TODO(result: results/v2/tables/g6_raw_fabrid.md) | not run |
| Confirmation on Lusitano | TODO(result: results/v2/tables/g6_lusitano.md) | not run |
| Ablations | TODO(result: results/v2/tables/g3_ablations.md) | not run |
| Learned baselines | TODO(result: results/v2/tables/g4_learned_baselines.md) | not run |
| Real detectors, networks | TODO(result: results/v2/tables/g5_detectors.md) | not run |
| Decision rule | TODO(result: results/v2/tables/g2_decision_rule.md) | not run |
| Robustness | TODO(result: results/v2/tables/g2_robustness.md) | not run |
| Stage curve and training curves | TODO(result: results/v2/figures) | not run |

What each outcome means for the paper is listed in [PROTOCOL.md](PROTOCOL.md), last section but one. Report a negative
result as it is.

## 6. Bench measurement

TODO(result: none yet). Not made. One detector, a moving fabric or printed sample, a fixed mask or a DMD; check the
measured variance against the model and the detection rates against the simulation. Without it, the paper says
"simulated" in the title block and in the abstract.

## 7. Limitations

- No real measurements, unless section 6 is done.
- Counting single photons at the rates of the main claim (about 54 million counts per second at `phi` = 1,000) needs a
  fast detector; with an ordinary photodiode the low-light lead is gone.
- One channel covers a 32 mm strip under the stated assumptions; a 1.5 m roll needs 47.
- In this model a 64-stage TDI camera under flood light collects as much per pixel as the focused-light camera, so the
  focused-light case stays in every comparison.
- With 16 patterns the fabric moves 4 pixels during each pattern, so the pattern must follow it accurately.
- AITEX images are 8-bit camera pictures treated as true reflectance, and AITEX has 60 usable defect images.
- RAW-FABRID may not name the fabric, and Lusitano does not seem to; then the test is "new images", not "new fabric".

## 8. Conclusion

TODO(result: all of the above). Written last, from the tables only.

## References

Use [docs/research/LITERATURE_REVIEW.md](../research/LITERATURE_REVIEW.md) after its corrections (see the note at its end),
and check every DOI before submission.
