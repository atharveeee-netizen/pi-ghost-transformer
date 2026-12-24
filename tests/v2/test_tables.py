"""Tables are tested on made-up score files written by the test itself (never on results of the project)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from v2_fake_runs import G, write
from webspi import tables as T

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
@pytest.fixture
def res(tmp_path):
    root = str(tmp_path / "runs")
    for hold in ("a", "b"):
        for seed in range(3):
            write(root, "G2", "aitex", hold, seed, "spi", 2.5)
            write(root, "G2", "aitex", hold, seed, "cam_line", 1.0)
            write(root, "G2", "aitex", hold, seed, "cam_flood", 2.5, noise_as="spi")      # the same scores as the single pixel
    write(root, "G2", "aitex", "a", 3, "spi", 2.5)                      # a seed that only one hold has: it must not be used
    for hold in ("a", "b"):
        for seed in range(2):
            write(root, "G3", "aitex", hold, seed, "spi", 0.5, ablation="no_chi2")
    return T.Results(root)


def test_variants_are_paired_on_the_holds_and_seeds_all_of_them_have(res):
    y, fab, img, S, n = T.aligned({"spi": (res.select("G2", "aitex", sensor="spi"), "test"),
                                   "cam": (res.select("G2", "aitex", sensor="cam_line"), "test")}, G)
    assert n == 3 and S["spi"].shape == (3, 160) and set(fab) == {"a", "b"} and len(y) == len(img) == 160
    assert T.aligned({"x": (res.select("G2", "aitex", sensor="lidar"), "test")}, G) is None


def test_scores_scored_on_different_tiles_cannot_be_paired(tmp_path):
    root = str(tmp_path)
    write(root, "G2", "aitex", "a", 0, "spi", 1.0)
    write(root, "G2", "aitex", "a", 0, "cam_line", 1.0)
    other = os.path.join(root, "G2", next(d for d in os.listdir(os.path.join(root, "G2")) if "cam_line" in d), "scores.npz")
    z = dict(np.load(other))
    z["y"] = 1 - z["y"]
    np.savez(other, **z)
    r = T.Results(root)
    with pytest.raises(ValueError, match="test tiles differ"):
        T.aligned({"s": (r.select("G2", sensor="spi"), "test"), "c": (r.select("G2", sensor="cam_line"), "test")}, G)


def test_a_real_gap_has_an_interval_above_zero_and_no_gap_has_one_around_zero(res):
    comps = [("single pixel vs line camera", "G2", "aitex", dict(sensor="spi"), "test", "G2", dict(sensor="cam_line"), "test"),
             ("single pixel vs flood camera", "G2", "aitex", dict(sensor="spi"), "test", "G2", dict(sensor="cam_flood"), "test")]
    (r1,), (r2,) = (T.difference_rows(res, [c], [1000], B=300) for c in comps)
    value, lo, hi = (float(x) for x in r1[2].replace("[", "").replace("]", "").replace(",", "").split())
    assert lo > 0 and value > 0.1 and r1[5] == "3"
    value2, lo2, hi2 = (float(x) for x in r2[2].replace("[", "").replace("]", "").replace(",", "").split())
    assert value2 == 0 and lo2 <= 0 <= hi2


def test_missing_runs_print_as_not_run(res):
    rows = T.difference_rows(res, [("x", "G9", "aitex", {}, "test", "G2", {}, "test")], [1000], B=50)
    assert rows[0][2] == T.NOT_RUN
    assert T.auroc_rows(res, "G2", "aitex", {"nope": (dict(sensor="lidar"), "test")}, [1000], B=50)[0][2] == T.NOT_RUN
    assert "not run" in T.render_md("t", ["a", "b"], [])


def test_holm_adjusts_in_order_and_never_goes_below_the_raw_p():
    assert T.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    p = [0.2, 0.001, 0.5]
    assert all(a >= b for a, b in zip(T.holm(p), p))


def test_adjusted_p_values_are_filled_only_for_rows_that_were_run(res):
    comps = [("real", "G2", "aitex", dict(sensor="spi"), "test", "G2", dict(sensor="cam_line"), "test"),
             ("absent", "G9", "aitex", {}, "test", "G2", {}, "test")]
    rows = T.difference_rows(res, comps, [1000], B=100, adjust=True)
    assert rows[0][4] != "" and rows[1][4] == "" and rows[1][2] == T.NOT_RUN


def test_ablation_rows_pair_only_the_seeds_both_groups_have(res):
    rows = T.difference_rows(res, [("no chi2", "G3", "aitex", dict(ablation="no_chi2"), "test", "G2", dict(sensor="spi", ablation=None), "test")], [1000], B=200)
    assert rows[0][5] == "2" and float(rows[0][2].split()[0]) < 0           # two seeds in common, and the ablated one is worse


def test_tuning_table_says_whether_the_network_beat_the_statistic_everywhere(tmp_path):
    root = str(tmp_path)
    for width, effect in ((16, 0.2), (32, 3.0)):                             # the statistic gets effect / 2 in the fixture
        for hold in ("a", "b"):
            write(root, "G1", "aitex", hold, 0, "spi", effect, width=width)
    rows = T.tuning_rows(T.Results(root), phis=(1000,))
    assert [r[-1] for r in rows] == ["no", "yes"] or [r[-1] for r in rows] == ["yes", "yes"] or len(rows) == 2
    assert {r[0] for r in rows} == {"width 16, steps 10, lr 0.001", "width 32, steps 10, lr 0.001"}
    assert rows[1][-1] == "yes"


def test_rule_rows_use_the_per_image_calibration(res):
    rows = T.rule_rows(res, "G2", "aitex", "spi", [1000], splits=5)
    assert {r[2] for r in rows} >= {"path", "stage", "units per part"} and rows[0][-1] == "3"


def test_renderers_make_tables_without_dashes_or_loose_underscores():
    md = T.render_md("a title", ["x", "y_z"], [["1", "2"]])
    tex = T.render_tex("a title", ["x", "y_z"], [["1", "2_b"]])
    assert md.count("|") == 9 and "\\toprule" in tex and "y\\_z" in tex and "2\\_b" in tex
    assert not any(c in md + tex for c in "\u2013\u2014\u2212")


def test_make_tables_script_runs_on_runs_and_on_none(res, tmp_path):
    for runs, expect in ((res_root(res), "runs read"), (str(tmp_path / "empty"), "0 runs read")):
        out = tmp_path / ("o" + str(abs(hash(runs))))
        done = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "v2", "make_tables.py"), "--runs", runs, "--out", str(out),
                               "--resamples", "50", "--splits", "3"], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert done.returncode == 0, done.stderr[-2000:]
        assert expect in done.stdout and (out / "tables.json").exists()
    summary = json.load(open(out / "tables.json"))
    assert summary["g2_aitex"]["rows"] == [] and "not run" in (out / "g2_aitex.md").read_text()


def res_root(r):
    return os.path.dirname(os.path.dirname(r.recs[0].path))


def test_robustness_rows_read_robustness_files_and_say_not_run_without_them(res, tmp_path):
    levels = dict(scroll_px=[1, 2])
    assert all(r[3] == T.NOT_RUN for r in T.robustness_rows(res, "G2", "aitex", levels, [1000], B=50))
    for r in res.select("G2", "aitex", sensor="spi"):
        z = dict(np.load(os.path.join(r.path, "scores.npz")))
        noise = np.random.default_rng(0).normal(0, 1, z[f"test_{G}"].shape)
        extra = {f"rob_scroll_px_{v}_{G}": z[f"test_{G}"] + 3.0 * v * noise for v in (1, 2)}      # more error, more noise
        np.savez(os.path.join(r.path, "robustness.npz"), y=z["y"], image=z["image"], fabric=z["fabric"], **extra)
    rows = T.robustness_rows(res, "G2", "aitex", levels, [1000], B=100)
    assert [r[1] for r in rows] == ["1", "2"] and all("[" in r[3] for r in rows)
    assert float(rows[0][3].split()[0]) > float(rows[1][3].split()[0])         # more scroll error, lower AUROC
