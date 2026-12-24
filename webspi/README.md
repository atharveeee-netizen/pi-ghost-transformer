# webspi

Photon-accounted single-pixel inspection of moving fabric. Four ideas, one file each.

| File | What it holds |
|---|---|
| `optics.py` | Sensor models that share one photon ledger: single-pixel (both DMD arms) and line-scan camera |
| `bayes.py` | Closed-form Gaussian posterior after any number of patterns; the same prior for cameras |
| `net.py` | One small network for every stage and light level, fed by the posterior |
| `decide.py` | Release / keep measuring / flag / refer, with missed defects limited over all stages together |
| `data.py` | AITEX at native detail, fabric only, split by fabric and by source image |
| `engine.py` | Training and scoring shared by all sensors |
| `metrics.py` | Texture error (flat image = 1.0), AUROC, intervals over whole images |

## Units

`phi` is the number of photoelectrons one pixel of reflectance 1 would give if it were lit and detected for the whole
time the tile takes to pass. Two sensors given the same `phi` are compared at the same irradiance and the same time.

## Run

```bash
python -m pytest -q tests/v2                 # physics, posterior, decision rule, metrics

# analyses that train nothing
python scripts/v2/matched_subspace.py        # single pixel against cameras, same number of features
python scripts/v2/pattern_budget.py          # how many patterns should share the light
python scripts/v2/detector_check.py          # photon counter, avalanche photodiode, plain photodiode
python scripts/v2/phase_map.py               # texture error of a 512-pattern sensor against cameras
python scripts/v2/summarise.py               # every reported number from the saved scores

# trains one network (stage 2, see docs/v2/TRAINING_PLAN.md)
python scripts/v2/run_lofo.py --hold 02 --sensor spi --patterns 32
```

Sensors: `spi`, `cam_flood` (same irradiance), `cam_line` (same optical power on one line), `clean` (no noise).
The saved `spi512` scores belong to the first design with 512 patterns. The current default is 32.

## What the tests protect

- The declared photon count equals the sampled one, for every sensor.
- Changing the photon level changes the noise (the old sweep in `benchmarks/sanity_checks.py` did not).
- The predicted standard deviation equals the actual error on data from the prior.
- The path rule keeps missed defects at the chosen limit; calibrating each stage alone does not.
