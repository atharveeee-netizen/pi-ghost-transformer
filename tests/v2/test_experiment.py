import json
import os

import numpy as np
import pytest
import yaml

import v2_fixtures as fx
from webspi import engine, experiment, patterns
from webspi.data import Tiles


def settings(**over):
    s = dict(sensor="spi", ablation=None, detector="counting", web=dict(pixel_m=0.0005, speed_m_s=1.0), phis=[1000.0],
             read_noise=30.0, patterns=16, candidates=[8, 16], order="task", width=16, residual=False, steps=2, lr=0.002,
             batch=8, lam=0.0, amp=False, max_normal=1000, cal_fraction=0.3, untrained=[], ckpt_every=0, log_every=0)
    return {**s, **over}


def run_of(**over):
    return dict(id="T__fx__c__spi__s0", group="T", dataset="fx", root="-", data_kw={}, hold="c", seed=0, settings=settings(**over))


def tiles3(seed=0):
    return fx.tiles(("a", "b", "c"), per_fabric=40, defects=8, seed=seed)


def config(**over):
    return dict(name="T", description="x", data={"fx": dict(root="-", kw={}, holds=["a", "b+c"])}, settings=settings(),
                axes=dict(seed=[0, 1], sensor=["spi", "cam_flood"], width=[16, 32]), **over)


def test_expand_is_the_product_of_groups_and_axes_with_unique_ids():
    runs = experiment.expand(config())
    assert len(runs) == 2 * 2 * 2 * 2
    assert len({r["id"] for r in runs}) == 16
    assert runs[0]["id"] == "T__fx__a__spi__s0__width-16" and runs[0]["settings"]["width"] == 16 and runs[0]["hold"] == "a"
    assert {r["settings"]["sensor"] for r in runs} == {"spi", "cam_flood"}


def write(tmp_path, cfg):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_a_config_must_write_out_every_setting(tmp_path):
    ok = config()
    assert experiment.load_config(write(tmp_path, ok))["name"] == "T"
    missing = {**ok, "settings": {k: v for k, v in ok["settings"].items() if k != "lr"}}
    with pytest.raises(ValueError, match="missing.*lr"):
        experiment.load_config(write(tmp_path, missing))
    extra = {**ok, "settings": {**ok["settings"], "colour": "red"}}
    with pytest.raises(ValueError, match="unknown.*colour"):
        experiment.load_config(write(tmp_path, extra))
    with pytest.raises(ValueError, match="seeds"):
        experiment.load_config(write(tmp_path, {**ok, "axes": dict(width=[16])}))
    with pytest.raises(ValueError, match="not a setting"):
        experiment.load_config(write(tmp_path, {**ok, "axes": dict(seed=[0], colour=[1])}))


def test_frozen_settings_come_from_the_frozen_file_and_the_ablation_is_applied():
    r = run_of(width="frozen", steps="frozen", lr="frozen", patterns="frozen")
    with pytest.raises(FileNotFoundError, match="frozen"):
        experiment.resolve(r, None)
    got = experiment.resolve(r, dict(width=24, steps=10, lr=0.01, patterns={1000.0: 32}))["settings"]
    assert (got["width"], got["steps"], got["lr"], got["patterns"]) == (24, 10, 0.01, {1000.0: 32})
    assert experiment.resolve(run_of(ablation="patterns512"), None)["settings"]["patterns"] == 512
    assert experiment.resolve(run_of(ablation="random_order"), None)["settings"]["order"] == "random"
    assert experiment.net_kw(experiment.resolve(run_of(ablation="no_chi2"), None)["settings"])["use_chi2"] is False
    with pytest.raises(ValueError):
        experiment.resolve(run_of(ablation="more_data"), None)
    with pytest.raises(ValueError):
        experiment.resolve(run_of(sensor="lidar"), None)


def test_an_unset_holdout_group_stops_the_run():
    with pytest.raises(ValueError, match="check_data"):
        experiment.prepare(dict(run_of(), hold="TBD"), tiles3())


def test_training_tiles_calibration_tiles_and_test_tiles_never_share_an_image():
    P = experiment.prepare(run_of(), tiles3())
    imgs = [set(t.image) for t in (P.train, P.cal, P.test)]
    assert all(imgs) and not (imgs[0] & imgs[1]) and not (imgs[0] & imgs[2]) and not (imgs[1] & imgs[2])
    assert set(P.test.fabric) == {"c"} and "c" not in set(P.train.fabric) | set(P.cal.fabric)


def test_the_held_out_fabric_cannot_change_anything_built_before_scoring():
    """Everything fitted or chosen before the test is scored is identical if the held-out tiles are replaced."""
    for auto in (False, True):
        over = dict(patterns="auto", candidates=[8, 16, 32]) if auto else {}
        a = tiles3()
        b = tiles3()
        b.x[b.fabric == "c"] = np.random.default_rng(0).random(b.x[b.fabric == "c"].shape)
        b.y[b.fabric == "c"] = 1 - b.y[b.fabric == "c"]
        Pa, Pb = experiment.prepare(run_of(**over), a), experiment.prepare(run_of(**over), b)
        assert np.array_equal(Pa.model.C, Pb.model.C) and np.array_equal(Pa.model.C_defect, Pb.model.C_defect)
        assert Pa.counts == Pb.counts
        assert all(np.array_equal(f.post.rows.numpy(), g.post.rows.numpy()) for f, g in zip(Pa.fronts, Pb.fronts))


def test_training_is_given_training_tiles_only(monkeypatch):
    seen = []
    real = engine.train
    monkeypatch.setattr(engine, "train", lambda fronts, tiles, *a, **k: seen.append(set(tiles.image)) or real(fronts, tiles, *a, **k))
    P = experiment.prepare(run_of(), tiles3())
    experiment.run_spec(run_of(), tiles3())
    assert len(seen) == 1 and seen[0] == set(P.train.image) and not (seen[0] & set(P.test.image))


@pytest.mark.parametrize("sensor", experiment.SENSORS)
def test_every_sensor_runs_two_steps_and_saves_scores(sensor, tmp_path):
    r = run_of(sensor=sensor, untrained=["sequential"] if sensor == "spi" else [])
    out = experiment.run_spec(r, tiles3(), out_dir=str(tmp_path / "out"), results_dir=str(tmp_path / "res"), log=lambda *_: None)
    g = "clean" if sensor == "clean" else "1000"
    sc, test = out["scores"], experiment.prepare(r, tiles3()).test
    K = {"spi": 2, "raw_counts": 2, "pattern_tokens": 2}.get(sensor, 1)      # 16 patterns: stages 8 and 16
    assert sc[f"test_{g}"].shape == (len(test), K) and sc[f"chi2_{g}"].shape == (len(test), K)
    assert np.array_equal(sc["y"], test.y)
    if sensor == "spi":
        assert sc["sequential_1000"].shape == (len(test), 2)
    if sensor in ("spi", "cam_flood", "cam_line", "clean"):          # nets are also scored on the calibration tiles
        for k in ("calN", "calS", "teS"):
            assert len(sc[f"{k}_{g}"]) == len(sc[f"{k}_image"]) > 0
    folder = tmp_path / "res" / "T" / r["id"]
    assert json.load(open(folder / "meta.json"))["settings"]["sensor"] == sensor
    assert set(np.load(folder / "scores.npz").files) == set(sc)
    assert os.path.exists(tmp_path / "out" / "T" / r["id"] / "weights.pt")


def test_a_finished_run_is_never_overwritten(tmp_path):
    kw = dict(out_dir=str(tmp_path / "out"), results_dir=str(tmp_path / "res"), log=lambda *_: None)
    experiment.run_spec(run_of(), tiles3(), **kw)
    with pytest.raises(FileExistsError):
        experiment.run_spec(run_of(), tiles3(), **kw)


def test_meta_records_what_is_needed_to_repeat_and_time_the_run(tmp_path):
    experiment.run_spec(run_of(), tiles3(), results_dir=str(tmp_path), log=lambda *_: None)
    meta = json.load(open(tmp_path / "T" / "T__fx__c__spi__s0" / "meta.json"))
    assert set(meta) >= {"settings", "counts", "parameters", "tiles", "seconds", "git", "environment"}
    assert set(meta["seconds"]) == {"setup", "train", "score", "per_step"} and meta["counts"] == {"1000": 16}
    assert set(meta["git"]) == {"commit", "dirty"} and meta["environment"]["torch"]


@pytest.mark.parametrize("ablation", ["no_chi2", "no_std", "no_match", "variance_order", "random_order"])
def test_ablated_runs_work(ablation):
    out = experiment.run_spec(run_of(ablation=ablation), tiles3(), log=lambda *_: None)
    assert out["scores"]["test_1000"].shape[1] == 2


def test_one_network_serves_all_light_levels_each_with_its_own_pattern_order():
    P = experiment.prepare(run_of(phis=[1.0, 1e8], patterns=16), tiles3())
    assert [f.phi for f in P.fronts] == [1.0, 1e8] and set(P.counts) == {"1", "1e+08"}
    assert not np.array_equal(P.fronts[0].post.rows.numpy(), P.fronts[1].post.rows.numpy())


def test_a_finished_run_can_be_rebuilt_and_pushed_through_every_operator(tmp_path):
    kw = dict(out_dir=str(tmp_path / "out"), results_dir=str(tmp_path / "res"))
    r = run_of(phis=[1000.0, 10000.0], patterns="auto", candidates=[8, 16], untrained=[])
    first = experiment.run_spec(r, tiles3(), log=lambda *_: None, **kw)
    P, net = experiment.load_trained(r, kw["results_dir"], kw["out_dir"], tiles3())
    assert P.counts == first["meta"]["counts"]
    again = engine.score(net, P.fronts[0], P.test.x, P.model.tex, seed=1)[0]
    assert np.allclose(again, first["scores"]["test_1000"], atol=1e-5)                 # the same network, the same scores
    levels = dict(scroll_px=[1], defocus_waves=[0.0, 1.0], light_drift=[0.2], dark_counts=[10], dead_time_s=[1e-8])
    sc = experiment.robustness_scores(P, net, levels)
    assert set(sc) == {f"rob_{k}_{v:g}_{phi:g}" for k, vs in levels.items() for v in vs for phi in (1000, 10000)}
    assert all(len(a) == len(again) for a in sc.values())             # every test tile scored; stages follow each level's own count
    assert not np.allclose(sc["rob_light_drift_0.2_1000"], again)


def test_robustness_runs_for_a_camera_but_only_with_the_operators_that_fit(tmp_path):
    kw = dict(out_dir=str(tmp_path / "out"), results_dir=str(tmp_path / "res"))
    r = run_of(sensor="cam_line", patterns=16)
    experiment.run_spec(r, tiles3(), log=lambda *_: None, **kw)
    P, net = experiment.load_trained(r, kw["results_dir"], kw["out_dir"], tiles3())
    sc = experiment.robustness_scores(P, net, dict(scroll_px=[1], defocus_waves=[1.0], light_drift=[0.1], dark_counts=[10], dead_time_s=[1e-8]))
    assert set(sc) == {"rob_defocus_waves_1_1000", "rob_light_drift_0.1_1000"}
