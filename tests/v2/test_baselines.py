import inspect

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import v2_fixtures as fx
from webspi import baselines, engine
from webspi.baselines import learned
from webspi.baselines.chi2 import Chi2Statistic
from webspi.baselines.learned import HEADS, Learned, PatternTokenNet, RawCountNet, hadamard_index
from webspi.baselines.patchcore import PatchCore, greedy_coreset
from webspi.baselines.sequential import SequentialTest
from webspi.data import Tiles, synth_defect
from webspi.metrics import auroc
from webspi.net import StageNet
from webspi.optics import hadamard_matrix
from webspi.patterns import FabricModel

STAGES = (8, 16, 32)


def model() -> FabricModel:
    mu, C, tex = fx.prior()
    rng = np.random.default_rng(5)
    base = fx.draw(1500, 9).reshape(-1, fx.SIDE, fx.SIDE)
    d = np.stack([synth_defect(t, rng) - t for t in base]).reshape(-1, fx.N)
    return FabricModel(mu, C, tex, 0.5, (d.T @ d / len(d)).astype(np.float32))


def spi(m, phi=1e4, M=32, perm=None):
    rows = fx.rows(M, m.C)
    return engine.SpiFront(phi, rows if perm is None else rows[perm], m.C, m.mu, m.xbar, STAGES)


def camera(m, phi=1e4):
    return engine.CameraFront(phi, m.C, m.mu, m.xbar, 20.0, "line", np.linalg.eigh(m.C), side=fx.SIDE)


class Toy(nn.Module):
    """Stand-in backbone: two feature maps at strides 2 and 4, fixed random weights."""

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.a, self.b = nn.Conv2d(3, 6, 3, 2, 1), nn.Conv2d(6, 8, 3, 2, 1)

    def forward(self, x):
        a = F.gelu(self.a(x))
        return [a, F.gelu(self.b(a))]


def patchcore(**kw):
    return PatchCore(backbone=Toy(), image_size=fx.SIDE, **{"bank_tiles": 20, "coreset": 0.25, **kw})


# --- the interface -----------------------------------------------------------------------------------------------

def test_make_builds_every_name_and_refuses_others():
    m = model()
    kw = {"sequential": dict(model=m), "patchcore": dict(backbone=Toy())}
    assert [baselines.make(n, **kw.get(n, {})).name for n in baselines.NAMES] == list(baselines.NAMES)
    with pytest.raises(ValueError):
        baselines.make("resnet")


def test_no_baseline_can_be_fitted_on_a_test_tile():
    m = model()
    for b in (Chi2Statistic(), SequentialTest(m), patchcore(), Learned("raw_counts"), Learned("pattern_tokens")):
        assert list(inspect.signature(b.fit).parameters) == ["fronts", "tiles"], b.name


def test_every_baseline_gives_one_column_per_stage():
    m, t = model(), fx.tiles()
    f, cam = spi(m), camera(m)
    x = t.x[:6]
    assert Chi2Statistic().fit([f], t).scores(f, x).shape == (6, 3)
    assert Chi2Statistic().fit([cam], t).scores(cam, x).shape == (6, 1)
    assert SequentialTest(m).fit([f], t).scores(f, x).shape == (6, 3)
    assert patchcore().fit([cam], t).scores(cam, x).shape == (6, 1)
    for kind in HEADS:
        assert Learned(kind, steps=3, batch=8).fit([f], t).scores(f, x).shape == (6, 3)


def test_chi2_is_the_statistic_the_engine_scores():
    m, t = model(), fx.tiles()
    f = spi(m)
    ours = Chi2Statistic().scores(f, t.x, seed=4)
    theirs = engine.score(StageNet(), f, t.x, m.tex, seed=4)[1]
    assert np.array_equal(ours, theirs)


# --- sequential test ---------------------------------------------------------------------------------------------

def test_sequential_equals_a_dense_calculation():
    m, t = model(), fx.tiles()
    f = spi(m)
    obs = next(engine.observations(f, t.x[:5], 2, 256))[1]
    got = SequentialTest(m).llr(f, obs).numpy()
    W, C, Cd = f.post.rows.double().numpy(), m.C, m.C_defect.astype(np.float64)
    for j, k in enumerate(STAGES):
        Wk = W[:k]
        K0 = Wk @ C @ Wk.T + f.noise_var * np.eye(k)
        K1 = Wk @ (C + Cd) @ Wk.T + f.noise_var * np.eye(k)
        for i in range(5):
            r = obs[i, :k].double().numpy() - m.mu * Wk.sum(1)
            want = 0.5 * (r @ np.linalg.solve(K0, r) - r @ np.linalg.solve(K1, r)) + \
                0.5 * (np.linalg.slogdet(K0)[1] - np.linalg.slogdet(K1)[1])
            assert got[i, j] == pytest.approx(want, rel=2e-3, abs=2e-2)


def test_sequential_is_zero_when_drawn_defects_add_nothing():
    m, t = model(), fx.tiles()
    m.C_defect = np.zeros_like(m.C_defect)
    f = spi(m)
    assert np.allclose(SequentialTest(m).scores(f, t.x[:10]), 0.0, atol=1e-9)


def test_sequential_last_stage_does_not_depend_on_pattern_order_but_the_first_does():
    m, t = model(), fx.tiles()
    perm = torch.randperm(32, generator=torch.Generator().manual_seed(1))
    f, g = spi(m), spi(m, perm=perm)
    obs = next(engine.observations(f, t.x[:6], 0, 256))[1]
    a, b = SequentialTest(m).llr(f, obs), SequentialTest(m).llr(g, obs[:, perm])     # same measurements, other order
    assert torch.allclose(a[:, -1], b[:, -1], rtol=1e-3, atol=1e-2)
    assert not torch.allclose(a[:, 0], b[:, 0], rtol=1e-3, atol=1e-2)


def test_sequential_scores_drawn_defects_above_normal_tiles_when_light_is_plentiful():
    m, t = model(), fx.tiles()
    f = spi(m, phi=1e5)
    s = SequentialTest(m).scores(f, t.x, seed=1)[:, -1]
    assert auroc(t.y, s) > 0.75


def test_sequential_refuses_a_camera():
    m = model()
    with pytest.raises(TypeError):
        SequentialTest(m).fit([camera(m)], fx.tiles())


# --- PatchCore ---------------------------------------------------------------------------------------------------

def test_coreset_picks_the_outlier():
    f = torch.tensor([[0.0], [0.1], [0.2], [10.0]])
    assert 3 in greedy_coreset(f, 2).tolist()
    assert greedy_coreset(f, 9).tolist() == [0, 1, 2, 3]


def test_patchcore_bank_has_the_requested_share_of_patches():
    m, t = model(), fx.tiles()
    cam = camera(m)
    pc = patchcore(bank_tiles=10, coreset=0.25).fit([cam], t)
    assert pc.banks[cam].shape == (int(np.ceil(0.25 * 10 * 8 * 8)), 6 + 8)          # 8 x 8 patches a tile, 14 channels


def test_patchcore_scores_a_remembered_tile_near_zero_and_a_stain_high():
    m, t = model(), fx.tiles()
    clean = engine.CleanFront(m.C, m.mu, np.linalg.eigh(m.C))
    pc = patchcore(bank_tiles=80, coreset=1.0).fit([clean], t)                      # all 80 normal tiles go in the bank
    seen = pc.scores(clean, t.x[t.y == 0])[:, 0]
    fresh = fx.draw(10, 77).reshape(-1, fx.SIDE, fx.SIDE)
    stained = fresh.copy()
    stained[:, 5:11, 5:11] = 1.0
    ok, bad = pc.scores(clean, fresh)[:, 0], pc.scores(clean, stained)[:, 0]
    assert seen.max() < 0.05 * bad.min()
    assert (bad > ok).all()


def test_patchcore_needs_a_bank_and_refuses_a_single_pixel():
    m, t = model(), fx.tiles()
    with pytest.raises(KeyError):
        patchcore().scores(camera(m), t.x[:2])
    with pytest.raises(TypeError):
        patchcore().fit([spi(m)], t)


# --- learned baselines -------------------------------------------------------------------------------------------

def test_walsh_index_is_recovered_and_other_rows_are_refused():
    H = torch.from_numpy(hadamard_matrix(256))
    assert hadamard_index(H[[3, 200, 17, 0]]).tolist() == [3, 200, 17, 0]
    with pytest.raises(ValueError):
        hadamard_index(H[[3, 200]].clone().neg_().roll(1, 1))
    with pytest.raises(ValueError):
        hadamard_index(torch.ones(2, 12))


def test_baselines_are_about_the_size_of_the_main_network():
    main = sum(p.numel() for p in StageNet().parameters())
    for net in (RawCountNet(32), PatternTokenNet(64)):
        assert 0.5 < sum(p.numel() for p in net.parameters()) / main < 2.0


def head_with_two_orders():
    m, t = model(), fx.tiles()
    perm = torch.cat([torch.randperm(16, generator=torch.Generator().manual_seed(2)) + 16, torch.arange(16)])
    f, g = spi(m), spi(m, perm=perm)
    return f, g, t, perm


def test_raw_counts_sees_another_input_when_the_pattern_order_changes():
    f, g, t, _ = head_with_two_orders()
    head = HEADS["raw_counts"]([f, g], t, 0)
    x = t.x[:6]
    z_f = head.inputs(f, next(engine.observations(f, x, 0, 256))[1], 1)[0]
    z_g = head.inputs(g, next(engine.observations(g, x, 0, 256))[1], 1)[0]
    assert not torch.allclose(z_f, z_g, atol=1e-3)


def test_pattern_tokens_knows_which_pattern_gave_which_value():
    """Shuffling the shown patterns together with their values changes nothing; relabelling them does."""
    f, _, t, _ = head_with_two_orders()
    net = HEADS["pattern_tokens"]([f], t, 0).net.eval()
    z = torch.randn(4, 16)
    idx = hadamard_index(f.post.rows[:16])
    cond = torch.tensor([[-1.0, 0.5]]).expand(4, 2)
    shuffle = torch.randperm(16, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        base = net(z, idx, cond)
        assert torch.allclose(base, net(z[:, shuffle], idx[shuffle], cond), atol=1e-5)
        assert not torch.allclose(base, net(z, idx[shuffle], cond), atol=1e-3)


def test_learned_baseline_trains_three_steps_on_random_tiles_and_is_deterministic():
    m, t = model(), fx.tiles()
    f = spi(m)
    for kind in HEADS:
        start = HEADS[kind]([f], t, 1).net.state_dict()
        a = Learned(kind, steps=3, batch=8, seed=1).fit([f], t)
        b = Learned(kind, steps=3, batch=8, seed=1).fit([f], t)
        end = a.head.net.state_dict()
        assert any(not torch.equal(start[k], end[k]) for k in start)                # it did learn something
        assert all(torch.equal(end[k], b.head.net.state_dict()[k]) for k in end)     # same seed, same weights
        assert np.array_equal(a.scores(f, t.x[:4], 3), b.scores(f, t.x[:4], 3))


def test_learned_baselines_refuse_a_camera():
    m = model()
    with pytest.raises(TypeError):
        HEADS["raw_counts"]([camera(m)], fx.tiles(), 0)


def test_matched_sampling_pairs_each_defect_with_a_normal_tile_of_its_fabric():
    """Fabrics are told apart here by level (0.2 or 0.8), far more than any defect changes a tile."""
    rng = np.random.default_rng(0)
    x, y, fab, img = [], [], [], []
    for j, (f, level) in enumerate((("dark", 0.2), ("light", 0.8))):
        base = fx.draw(30, j, level=level).reshape(-1, fx.SIDE, fx.SIDE)
        x += list(base) + [synth_defect(b, rng) for b in base[:6]]
        y += [0] * 30 + [1] * 6
        fab += [f] * 36
        img += list(range(36 * j, 36 * j + 36))
    tiles = Tiles(np.stack(x), np.array(y), np.array(fab), np.array(img))
    sampler, rng = engine.Sampler(tiles, 8), np.random.default_rng(1)
    for _ in range(20):
        b, labels = sampler.draw(rng)
        assert labels.tolist() == [0.0] * 4 + [1.0] * 4
        assert ((b[:4].mean((1, 2)) > 0.5) == (b[4:].mean((1, 2)) > 0.5)).all()
