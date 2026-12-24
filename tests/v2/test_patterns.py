import numpy as np
import pytest
import torch

import v2_fixtures as fx
from webspi import optics, patterns


def psd(seed, n=fx.N):
    a = np.random.default_rng(seed).standard_normal((n, n)).astype(np.float32)
    return a @ a.T / n


def test_order_is_what_the_uncached_code_gave():
    """The cache changes the cost, not the order. Reference: the formulas as they were written before."""
    H, Cn, Cd = patterns.hadamard_matrix(fx.N), psd(1), psd(2)
    vn, vd = np.einsum("ij,ij->i", H @ Cn, H), np.einsum("ij,ij->i", H @ Cd, H)
    for nv in (0.0, 0.3, 50.0):
        o = np.argsort(-(vd / (vn + nv)))
        assert (patterns.order_by_task(H, Cn, Cd, nv) == np.r_[0, o[o != 0]]).all()
    o = np.argsort(-vn)
    assert (patterns.order_by_fabric_variance(H, Cn) == np.r_[0, o[o != 0]]).all()


def test_old_import_names_still_work():
    assert optics.hadamard_matrix is patterns.hadamard_matrix
    assert optics.order_by_task is patterns.order_by_task
    assert optics.order_by_fabric_variance is patterns.order_by_fabric_variance


def test_projections_are_kept_and_follow_the_covariance():
    H, C = patterns.hadamard_matrix(fx.N), psd(3)
    assert patterns.pattern_variance(H, C) is patterns.pattern_variance(H, C)
    assert not np.allclose(patterns.pattern_variance(H, C), patterns.pattern_variance(H, psd(4)))


def test_all_open_pattern_comes_first_and_every_row_once():
    H = patterns.hadamard_matrix(fx.N)
    o = patterns.order_by_task(H, psd(5), psd(6), 1.0)
    assert o[0] == 0 and sorted(o) == list(range(fx.N))


def test_hadamard_copies_do_not_share_memory():
    a = patterns.hadamard_matrix(16); a[0, 0] = 99
    assert patterns.hadamard_matrix(16)[0, 0] == 1


def test_stages_are_halvings_down_to_eight():
    assert patterns.halvings(32) == (8, 16, 32) and patterns.halvings(8) == (8,)
    assert patterns.halvings(512) == (32, 64, 128, 256, 512)


def test_task_rows_are_pm1_with_the_open_pattern_first():
    m = patterns.fit_fabric(fx.tiles(), np.random.default_rng(0))
    rows = patterns.task_rows(m, 1e3, 16)
    assert rows.shape == (16, fx.N) and set(rows.unique().tolist()) == {-1.0, 1.0} and (rows[0] == 1).all()


def three_fabrics():
    t = fx.tiles(("a", "b", "c"))
    return t, t[t.fabric != "c"]


def test_pattern_count_is_chosen_from_the_candidates():
    _, train = three_fabrics()
    assert patterns.select_pattern_count(train, 1e3, candidates=(8, 16, 32)) in (8, 16, 32)


def test_held_out_fabric_cannot_change_the_choice():
    """Fabric 'c' plays the test fabric. Whatever happens to its tiles, the choice stays."""
    full, train = three_fabrics()
    before = patterns.select_pattern_count(train, 1e3, candidates=(8, 16, 32))
    full.x[full.fabric == "c"] = np.random.default_rng(0).random(full.x[full.fabric == "c"].shape)
    full.y[full.fabric == "c"] = 1 - full.y[full.fabric == "c"]
    after = patterns.select_pattern_count(full[full.fabric != "c"], 1e3, candidates=(8, 16, 32))
    assert before == after


def test_each_fold_is_fitted_without_the_fabric_it_is_scored_on(monkeypatch):
    seen, real = [], patterns.fit_fabric
    monkeypatch.setattr(patterns, "fit_fabric", lambda t, *a, **k: (seen.append(set(t.fabric)), real(t, *a, **k))[1])
    _, train = three_fabrics()
    patterns.select_pattern_count(train, 1e3, candidates=(8, 16))
    assert seen == [{"b"}, {"a"}]


def test_selection_needs_defects_and_two_fabrics():
    t = fx.tiles(("a",))
    with pytest.raises(ValueError):
        patterns.select_pattern_count(t, 1e3)
    t = fx.tiles(("a", "b"), defects=0)
    with pytest.raises(ValueError):
        patterns.select_pattern_count(t, 1e3)
