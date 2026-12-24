import numpy as np
import pytest

from webspi import analysis, decide

K, SHARE = 3, np.array([0.25, 0.5, 1.0])


def test_units_are_never_split_between_parts():
    units = np.repeat(np.arange(20), 7)                                   # 20 images of 7 tiles
    parts = decide.split_units(units, 3, np.random.default_rng(0))
    assert sorted(np.concatenate(parts)) == list(range(20))               # every image in exactly one part
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_one_tile_per_image_and_it_belongs_to_the_image():
    units = np.array([5, 5, 5, 2, 2, 9])
    idx = decide.one_per_unit(units, np.random.default_rng(0))
    assert units[idx].tolist() == [2, 5, 9]
    assert np.array_equal(idx, decide.one_per_unit(units, np.random.default_rng(0)))


def test_min_units_is_where_the_quantile_starts_to_exist():
    for alpha in (0.05, 0.1, 0.2):
        n = decide.min_units(alpha)
        assert np.isfinite(decide.lower_quantile(np.arange(n, dtype=float), alpha))
        assert decide.lower_quantile(np.arange(n - 1, dtype=float), alpha) == -np.inf
    assert decide.min_units(0.05) == 19


def test_reference_calibration_and_evaluation_share_no_image():
    N_img, S_img = np.repeat(np.arange(30), 10), np.repeat(np.arange(30), 4)
    p = analysis.image_parts(N_img, S_img, np.random.default_rng(1))
    images = lambda arr, *keys: set(np.concatenate([arr[p[k]] for k in keys]))
    ref, cal, ev = images(N_img, "ref"), images(N_img, "cn") | images(S_img, "cd"), images(N_img, "tn") | images(S_img, "td")
    assert ref and cal and ev and not (ref & cal) and not (ref & ev) and not (cal & ev)
    for k, arr in (("cn", N_img), ("cd", S_img), ("tn", N_img), ("td", S_img)):
        assert len(set(arr[p[k]])) == len(p[k])                           # one tile per image: independent units
    two = analysis.image_parts(N_img, S_img, np.random.default_rng(1), parts=2)
    assert set(two) == {"ref", "cn", "cd"}


def fake_runs(images=60, tiles=8, with_ids=True):
    """Scores of strongly correlated tiles: each image has its own level, defects sit 4 above it."""
    rng = np.random.default_rng(0)
    level = rng.normal(0, 1, images)
    Ni, Si = np.repeat(np.arange(images), tiles), np.repeat(np.arange(images), 2)
    noise = lambda n: rng.normal(0, 0.1, (n, K))
    y = np.r_[np.zeros(30), np.ones(6)].astype(int)
    r = dict(calN_1000=level[Ni][:, None] + noise(len(Ni)), calS_1000=level[Si][:, None] + 4 + noise(len(Si)),
             y=y, image=np.r_[np.repeat(np.arange(5), 6), np.repeat([5, 6], 3)],
             test_1000=np.where(y[:, None] == 1, 5.0, 0.0) + noise(len(y)))
    if with_ids:
        r.update(calN_image=Ni, calS_image=Si)
    return {"h": r}


def table(runs, unit, alpha=0.1, beta=0.1):
    return analysis.rule_table(runs, ["h"], "1000", SHARE, alpha, beta, 10, np.random.default_rng(0), unit)


def test_per_image_table_reports_how_many_units_each_part_had():
    t = table(fake_runs(), "image")
    assert t["units"] == dict(cal_defects=20.0, cal_normals=20.0, eval_defects=20.0, eval_normals=20.0,
                              needed_for_alpha=9, needed_for_beta=9, unit="source image")
    for name in ("path", "stage"):
        assert set(t[name]) == {"same_source", "new_fabric"}
        assert t[name]["new_fabric"]["defects"] == 2.0                    # the held-out fabric's two defect images


def test_too_few_images_means_the_rule_refers_everything_and_says_so():
    t = table(fake_runs(images=12), "image", alpha=0.05, beta=0.05)
    assert t["units"]["cal_defects"] < t["units"]["needed_for_alpha"]
    assert t["path"]["same_source"]["referred"] == 1.0 and t["path"]["same_source"]["released"] == 0.0


def test_per_tile_analysis_still_works_and_needs_no_image_ids():
    t = table(fake_runs(with_ids=False), "tile")
    assert "units" not in t and t["path"]["new_fabric"]["defects"] == 2


def test_per_image_analysis_refuses_runs_without_image_ids():
    with pytest.raises(KeyError, match="calN_image"):
        table(fake_runs(with_ids=False), "image")
    with pytest.raises(ValueError):
        table(fake_runs(), "tiles")
