# WebSPI architecture

The system decides whether a moving piece of fabric is sound, from as few detected photons as possible, while the chance of
releasing a defect stays below a chosen limit. It does not try to produce a picture.

```
fabric tile (64 x 64) ──> M task-ordered +-1 patterns, both mirror arms ──> y = (arm+ - arm-) / dose
                                                                                 │
              fabric prior  N(mu, C)  from defect-free tiles ──> closed-form posterior after k patterns
                                                                                 │
                                       ┌─ chi2: distance from normal fabric (no training)
                                       ├─ posterior mean, posterior std
                                       └─ share of patterns shown
                                                                                 │
                                                 StageNet (one small network for all stages and light levels)
                                                                                 │
                                     path-wise conformal rule ──> RELEASE / CONTINUE / FLAG / REFER
```

## 1. Light unit

`phi` = photoelectrons that ONE pixel of reflectance 1 would give if it were lit and detected for the whole time the tile takes
to pass. It is the only light unit in the package. Two sensors with the same `phi` are compared at the same irradiance and time.

| Sensor | Electrons per pixel read at reflectance 1 | Noise variance of the unbiased estimate |
|---|---|---|
| Line-scan camera, flood light, 64 rows | `phi / 64` | `xbar / gain + (read_noise / gain)^2` |
| Line-scan camera, same optical power focused on the exposed row | `phi` | same formula |
| Single pixel, M patterns, dose `phi / M` | all 4096 pixels share one detector | `[F (dose N xbar + 2 dark) + 2 sigma_b^2] / dose^2` |

`F` is the excess noise factor of an avalanche photodiode (1 for photon counting) and `sigma_b` the amplifier noise per bucket.

## 2. Patterns

- Rows of the 4096 x 4096 separable Walsh-Hadamard matrix, entries +-1. The all-open row is always first.
- Order (`order_by_task`): each row's defect variance divided by its fabric variance plus noise, largest first.
  Defect variance comes from drawn defects on training fabrics, never from test fabrics.
- **M is a design variable.** The light of one tile is shared by M patterns, so a short set gives each pattern more light.
  M is picked from {8, 16, 32, 64, 128} for each light level, using training fabrics only.
  Default until that selection is built: M = 32.

## 3. Closed-form posterior

Prior `x ~ N(mu, C)`, measurement `y = W x + n`, `var(n) = r` for every pattern. After the first k patterns:

```
G    = C W' (W C W' + r I)^-1
mean = mu + G (y - W mu)
cov  = (I - G W) C
chi2 = | L^-1 (y - W mu) |^2 / (k - 1),   L L' = W C W' + r I,   first coefficient (tile level) skipped
```

- Works for any number of patterns and needs no training.
- The posterior standard deviation is a real uncertainty: it depends on the light and on the patterns shown.
- `chi2` is the non-learned detector and the baseline that the network must beat.
- A camera image goes through the same prior (`CameraPosterior`), so the prior never favours one sensor.

## 4. StageNet

- Input image channels: `(mean - tile level) / texture std` and `posterior std / texture std`.
- Conditioning (3 values per tile, FiLM): mean posterior std, share of patterns shown, `4 log chi2`.
- Two strided convolutions, three residual blocks, average and maximum pooling, one logit.
  `4 log chi2` also enters the last layer directly, so the network can fall back on the statistic.
- One set of weights for all stages and all light levels.
- Loss: binary cross-entropy. Batches are half defective: real training defects and drawn ones in equal parts, each matched by
  a normal tile of the same fabric. Without that match the network learns which fabric has most defects.
- Optional image correction `mean + (I - G W) f` changes only what the patterns did not measure. Off by default (`lam = 0`).

## 5. Decision rule

- Scores become their rank among defect-free reference tiles, stage by stage, so stages share a scale.
- For each calibration defect take the largest value over its tiles of the smallest value over stages. The release threshold is
  the `floor(alpha (n + 1))`-th smallest of these. Released defects are then at most `alpha`, at whatever stage inspection stops.
- The same argument on normal tiles limits false flags to `beta`.
- What remains undecided after the last stage is REFER.
- The limit holds only if calibration and test defects come from the same source. On a new fabric the loss is measured and reported.

## 6. Data

- AITEX at native detail: each image halved by area averaging and cut into 64 x 64 tiles, fabric only, labels from masks.
- Splits by fabric (leave one fabric out) and by source image. Tiles of one image never sit on both sides of a split.
- Intervals resample whole source images, because tiles of one image are not independent.
