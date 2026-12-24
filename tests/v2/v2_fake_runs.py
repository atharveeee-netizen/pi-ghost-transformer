"""Score files that the tests invent (never results of the project), in the layout of results/v2/runs."""
import json
import os

import numpy as np

G = "1000"


def tiles_of(hold):
    """The same 80 test tiles for every sensor and seed of one hold-out group."""
    y = np.r_[np.zeros(60), np.ones(20)].astype(int)
    image = np.r_[np.repeat(np.arange(10), 6), 100 + np.repeat(np.arange(10), 2)]
    return y, image, np.array([hold] * 80)


def write(root, group, dataset, hold, seed, sensor, effect, ablation=None, detector="counting", width=16, steps=10, lr=0.001, noise_as=None):
    """effect: how far the defect scores sit above the normal ones, in noise units. noise_as: reuse another sensor's noise."""
    y, image, fabric = tiles_of(hold)
    rng = np.random.default_rng(hash((group, hold, seed, noise_as or sensor, ablation, detector, width)) % 2 ** 32)
    sc = lambda e: y[:, None] * e + rng.normal(0, 1, (80, 2))
    cal_n, cal_s = rng.normal(0, 1, (60, 2)), rng.normal(0, 1, (30, 2)) + 3
    rid = f"{group}__{dataset}__{hold}__{sensor}__s{seed}__{ablation}__{detector}__{width}"
    folder = os.path.join(root, group, rid)
    os.makedirs(folder)
    np.savez(os.path.join(folder, "scores.npz"), y=y, image=image, fabric=fabric, **{f"test_{G}": sc(effect), f"chi2_{G}": sc(effect / 2),
             f"stages_{G}": np.array([8, 16]), f"calN_{G}": cal_n, f"calS_{G}": cal_s,
             "calN_image": np.repeat(np.arange(30), 2), "calS_image": np.arange(30)})
    json.dump(dict(run=dict(id=rid, group=group, dataset=dataset, hold=hold, seed=seed),
                   settings=dict(sensor=sensor, ablation=ablation, detector=detector, width=width, steps=steps, lr=lr)),
              open(os.path.join(folder, "meta.json"), "w"))
