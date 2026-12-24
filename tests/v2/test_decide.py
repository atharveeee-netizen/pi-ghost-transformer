import numpy as np
from webspi.decide import AnyStageRule, PerStageRule, RELEASE, lower_quantile, missed, normalise

K = 5


def paths(rng, n, shift):
    """Noisy score that becomes informative as stages pass (random walk of evidence)."""
    t = np.arange(1, K + 1)
    return shift * t / K + np.cumsum(rng.standard_normal((n, K)), 1) / np.sqrt(t) * 0.8


def trial(rule, rng, alpha):
    ref, nor, dc, dt = paths(rng, 400, 0), paths(rng, 200, 0), paths(rng, 60, 2.0), paths(rng, 400, 2.0)
    r = rule.fit(normalise(ref, dc), np.arange(60), normalise(ref, nor), alpha=alpha, beta=0.05)
    act, _ = r.run(normalise(ref, dt))
    return missed(act, np.arange(400)).mean()


def test_any_stage_rule_controls_misses_and_per_stage_does_not():
    rng = np.random.default_rng(0)
    a = np.mean([trial(AnyStageRule, rng, 0.1) for _ in range(200)])
    p = np.mean([trial(PerStageRule, rng, 0.1) for _ in range(200)])
    assert a <= 0.105
    assert p > 0.13


def test_too_few_defects_gives_no_release():
    assert lower_quantile(np.arange(5.0), 0.1) == -np.inf


def test_missed_needs_all_tiles_released():
    act = np.array([RELEASE, 2, RELEASE, RELEASE])
    assert missed(act, np.array([0, 0, 1, 1])).tolist() == [False, True]
