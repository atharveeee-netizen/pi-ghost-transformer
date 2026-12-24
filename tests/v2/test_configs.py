import os
import re
import subprocess
import sys

import pytest
import yaml

from webspi import experiment, grid

PLAN = {"G0": 1, "G1": 24, "G2": 80, "G3": 72, "G4": 40, "G5": 24, "G6": 60}      # docs/v2/TRAINING_PLAN.md
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def configs():
    return {os.path.basename(p)[:-5]: experiment.load_config(os.path.join(ROOT, p)) for p in grid.config_paths(os.path.join(ROOT, grid.CONFIG_DIR))}


def test_the_configs_list_exactly_the_runs_of_the_training_plan():
    runs = {k: experiment.expand(c) for k, c in configs().items()}
    assert {k: len(v) for k, v in runs.items()} == PLAN
    assert sum(PLAN.values()) == 301 == sum(len(v) for v in runs.values())
    ids = [r["id"] for v in runs.values() for r in v]
    assert len(set(ids)) == 301


def test_every_config_writes_out_every_setting_and_names_a_known_sensor_and_ablation():
    for name, c in configs().items():
        for r in experiment.expand(c):
            s = r["settings"]
            assert set(s) == set(experiment.SETTINGS)
            assert s["sensor"] in experiment.SENSORS and s["ablation"] in experiment.ABLATIONS
            assert s["detector"] in ("counting", "apd", "photodiode")


def test_the_common_settings_are_those_of_the_plan():
    for name, c in configs().items():
        s = c["settings"]
        assert s["batch"] == 256 and s["lam"] == 0.0 and s["phis"] == [1000, 10000, 100000] and s["read_noise"] == 250.0
        assert s["candidates"] == [8, 16, 32, 64, 128] and s["order"] == "task" and s["residual"] is False
    assert configs()["G1"]["axes"] == dict(seed=[0], width=[16, 32, 48], steps=[3000, 10000], lr=[0.001, 0.003])
    assert configs()["G1"]["data"]["aitex"]["holds"] == ["01", "03"]
    assert configs()["G2"]["data"]["aitex"]["holds"] == ["00+04", "01", "02", "03"]
    assert configs()["G2"]["axes"]["seed"] == [0, 1, 2, 3, 4] and configs()["G3"]["axes"]["seed"] == [0, 1, 2]


def test_settings_that_come_from_tuning_are_marked_frozen_not_guessed():
    for name in ("G2", "G3", "G4", "G5", "G6"):
        s = configs()[name]["settings"]
        assert (s["width"], s["steps"], s["lr"]) == ("frozen",) * 3
    assert configs()["G6"]["settings"]["patterns"] == "frozen"
    example = yaml.safe_load(open(os.path.join(ROOT, grid.CONFIG_DIR, "frozen.example.yaml")))
    run = experiment.expand(configs()["G2"])[0]
    got = experiment.resolve(run, example)["settings"]
    assert (got["width"], got["steps"], got["lr"]) == (example["width"], example["steps"], example["lr"])
    with pytest.raises(FileNotFoundError):
        experiment.resolve(run, None)


def test_each_config_samples_only_the_axes_it_should():
    c = configs()
    assert {r["settings"]["sensor"] for r in experiment.expand(c["G2"])} == {"spi", "cam_flood", "cam_line", "clean"}
    assert {r["settings"]["ablation"] for r in experiment.expand(c["G3"])} == set(experiment.ABLATIONS[1:])
    assert {r["settings"]["sensor"] for r in experiment.expand(c["G3"])} == {"spi"}
    assert {r["settings"]["sensor"] for r in experiment.expand(c["G4"])} == {"raw_counts", "pattern_tokens"}
    assert {r["settings"]["detector"] for r in experiment.expand(c["G5"])} == {"apd", "photodiode"}
    assert {r["dataset"] for r in experiment.expand(c["G6"])} == {"raw_fabrid", "lusitano"}


def test_the_confirmation_data_cannot_be_scored_before_the_user_says_so_and_the_group_is_known(monkeypatch):
    monkeypatch.setattr(experiment, "git_state", lambda root=".": dict(commit="x", dirty=False))
    monkeypatch.setattr(grid, "_git", lambda *a: "ok" if a[0] == "ls-files" or a[0] == "tag" else "")
    cfg = configs()["G6"]
    runs = experiment.expand(cfg)
    frozen = yaml.safe_load(open(os.path.join(ROOT, grid.CONFIG_DIR, "frozen.example.yaml")))
    problems = grid.go_problems(cfg, runs, frozen, confirm=False)
    assert any("once" in p for p in problems) and any("check_data" in p for p in problems)
    assert not any("once" in p for p in grid.go_problems(cfg, runs, frozen, confirm=True))


def test_go_is_refused_without_a_clean_tree_a_committed_protocol_frozen_settings_and_the_tag(monkeypatch):
    cfg = configs()["G3"]
    runs = experiment.expand(cfg)
    monkeypatch.setattr(experiment, "git_state", lambda root=".": dict(commit="x", dirty=True))
    monkeypatch.setattr(grid, "_git", lambda *a: "")
    text = " | ".join(grid.go_problems(cfg, runs, None))
    for word in ("uncommitted", "PROTOCOL.md", "frozen.yaml", "v2-frozen"):
        assert word in text
    monkeypatch.setattr(experiment, "git_state", lambda root=".": dict(commit="x", dirty=False))
    monkeypatch.setattr(grid, "_git", lambda *a: "ok" if a[0] in ("ls-files", "tag") else "")
    frozen = dict(width=16, steps=10, lr=0.1, patterns=32)
    assert grid.go_problems(cfg, runs, frozen) == []
    assert "uncommitted" not in " ".join(grid.go_problems(configs()["G1"], experiment.expand(configs()["G1"]), None))


def test_the_listing_trains_nothing_and_shows_the_total():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "v2", "run_grid.py"), "--all", "--results", "none", "--out", "none"],
                         capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert out.returncode == 0, out.stderr
    assert re.search(r"^\s+301 runs", out.stdout, re.M) and re.search(r"^G6\s+60 runs", out.stdout, re.M)
    assert not os.path.exists(os.path.join(ROOT, "none"))
